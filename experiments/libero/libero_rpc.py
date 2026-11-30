"""Authenticated RPC transport for LIBERO workers sharing a model process."""

from __future__ import annotations

import os
import secrets
import socket
import subprocess
import sys
import time
from multiprocessing.connection import Client, Listener
from multiprocessing import AuthenticationError
from pathlib import Path
import threading
import traceback
from typing import Any


HOST = "127.0.0.1"


def server_authkey() -> bytes:
    """Use an explicit shared key for standalone servers, or a pool's random key."""
    key = os.environ.get("SAG_RPC_AUTHKEY")
    if key:
        return key.encode("utf-8")
    legacy = os.environ.get("LIBERO_MODEL_SERVER_AUTHKEY")
    if legacy:
        return bytes.fromhex(legacy)
    raise ValueError("Set SAG_RPC_AUTHKEY to the same private value on server and client.")


def _request(connection, operation: str, payload: dict | None = None):
    connection.send((operation, payload or {}))
    reply = connection.recv()
    if not reply["ok"]:
        raise RuntimeError(reply["error"])
    return reply["result"]


class RemoteLiberoPolicy:
    def __init__(self, *, torch_dtype):
        port = int(os.environ["LIBERO_MODEL_SERVER_PORT"])
        authkey = bytes.fromhex(os.environ["LIBERO_MODEL_SERVER_AUTHKEY"])
        host = os.environ.get("LIBERO_MODEL_SERVER_HOST", HOST)
        self._connection = Client((host, port), authkey=authkey)
        self.torch_dtype = torch_dtype
        _request(self._connection, "ping")

    def predict_action_chunk(self, **kwargs):
        fields = (
            "obs",
            "task_description",
            "sag_coupling_process_noise_seed",
            "sag_coupling_acceptance_seed",
        )
        return _request(self._connection, "predict", {key: kwargs.get(key) for key in fields})

    def close(self):
        self._connection.close()


def serve_model(predict, *, port: int, authkey: bytes, host: str = HOST,
                metadata: dict | None = None) -> None:
    lock = threading.Lock()
    with Listener((host, port), authkey=authkey, backlog=64) as listener:
        print(f"LIBERO_MODEL_SERVER_READY host={host} port={port}", flush=True)
        while True:
            try:
                connection = listener.accept()
            except (AuthenticationError, EOFError, ConnectionError):
                continue

            def handle_client(connection):
                with connection:
                    while True:
                        try:
                            operation, payload = connection.recv()
                        except EOFError:
                            return
                        try:
                            if operation == "ping":
                                result = "pong"
                            elif operation == "metadata":
                                if metadata is None:
                                    raise ValueError("This server does not expose evaluation settings.")
                                result = metadata
                            elif operation == "predict":
                                with lock:
                                    result = predict(payload)
                            else:
                                raise ValueError(f"Unknown RPC operation: {operation}")
                            connection.send({"ok": True, "result": result})
                        except Exception:
                            connection.send({"ok": False, "error": traceback.format_exc()})

            threading.Thread(target=handle_client, args=(connection,), daemon=True).start()


class ModelServerPool:
    def __init__(
        self,
        *,
        gpu_ids: list[str],
        config_name: str,
        task_choice: str,
        ckpt: str,
        num_trials: int,
        output_dir: Path,
        extra_overrides: list[str],
        project_root: Path,
        base_port: int = 8000,
        startup_timeout_seconds: int = 900,
        server_python: str | None = None,
    ):
        self._gpu_ids = gpu_ids
        self._config_name = config_name
        self._task_choice = task_choice
        self._ckpt = ckpt
        self._num_trials = num_trials
        self._output_dir = output_dir
        self._extra_overrides = extra_overrides
        self._project_root = project_root
        self._base_port = base_port
        self._startup_timeout_seconds = startup_timeout_seconds
        self._server_python = server_python or sys.executable
        self._external = os.environ.get("LIBERO_MODEL_SERVER_EXTERNAL") == "1"
        self._host = os.environ.get("LIBERO_MODEL_SERVER_HOST", HOST) if self._external else HOST
        self._authkey = server_authkey() if self._external else secrets.token_bytes(24)
        self._ports: dict[str, int] = {}
        self._servers: list[tuple[subprocess.Popen, Any, Path]] = []

    def start(self) -> None:
        if self._external:
            port = int(os.environ["LIBERO_MODEL_SERVER_PORT"])
            with Client((self._host, port), authkey=self._authkey) as connection:
                _request(connection, "ping")
            self._ports = {gpu_id: port for gpu_id in self._gpu_ids}
            return
        log_dir = self._output_dir / ".model_servers"
        log_dir.mkdir(parents=True, exist_ok=True)
        try:
            for index, gpu_id in enumerate(self._gpu_ids):
                port = self._base_port + index
                with socket.socket() as probe:
                    probe.bind((HOST, port))
                self._ports[gpu_id] = port
                log_path = log_dir / f"gpu{gpu_id}.log"
                log_handle = log_path.open("w", encoding="utf-8")
                env = os.environ.copy()
                env.update(
                    CUDA_VISIBLE_DEVICES=gpu_id,
                    LIBERO_MODEL_SERVER_HOST=HOST,
                    LIBERO_MODEL_SERVER_PORT=str(port),
                    LIBERO_MODEL_SERVER_AUTHKEY=self._authkey.hex(),
                )
                # A local pool owns its key, regardless of standalone-server settings.
                env.pop("SAG_RPC_AUTHKEY", None)
                command = [
                    self._server_python,
                    str(self._project_root / "experiments/libero/libero_model_server.py"),
                    "--config-name", self._config_name,
                    f"task={self._task_choice}",
                    f"ckpt={self._ckpt}",
                    f"gpu_id={gpu_id}",
                    f"EVALUATION.num_trials={self._num_trials}",
                    f"EVALUATION.output_dir={self._output_dir}",
                    *self._extra_overrides,
                ]
                try:
                    process = subprocess.Popen(
                        command,
                        cwd=self._project_root,
                        env=env,
                        stdout=log_handle,
                        stderr=subprocess.STDOUT,
                    )
                except BaseException:
                    log_handle.close()
                    raise
                self._servers.append((process, log_handle, log_path))

            deadline = time.monotonic() + self._startup_timeout_seconds
            ready: set[str] = set()
            while len(ready) < len(self._gpu_ids):
                for gpu_id in self._gpu_ids:
                    if gpu_id in ready:
                        continue
                    try:
                        with Client((HOST, self._ports[gpu_id]), authkey=self._authkey) as connection:
                            _request(connection, "ping")
                        ready.add(gpu_id)
                    except (ConnectionError, OSError, EOFError):
                        pass
                for process, _, log_path in self._servers:
                    if process.poll() is not None:
                        raise RuntimeError(f"LIBERO model server exited; inspect {log_path}")
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"LIBERO model servers did not become ready; inspect {log_dir}")
                if len(ready) < len(self._gpu_ids):
                    time.sleep(0.5)
        except BaseException:
            self.close()
            raise

    def client_env(self, gpu_id: str) -> dict[str, str]:
        return {
            "LIBERO_MODEL_SERVER_HOST": self._host,
            "LIBERO_MODEL_SERVER_PORT": str(self._ports[gpu_id]),
            "LIBERO_MODEL_SERVER_AUTHKEY": self._authkey.hex(),
            "CUDA_VISIBLE_DEVICES": "",
        }

    def check_health(self) -> None:
        for process, _, log_path in self._servers:
            if process.poll() is not None:
                raise RuntimeError(f"LIBERO model server exited; inspect {log_path}")

    def close(self) -> None:
        for process, _, _ in self._servers:
            if process.poll() is None:
                process.terminate()
        for process, handle, _ in self._servers:
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
            handle.close()
        self._servers.clear()
