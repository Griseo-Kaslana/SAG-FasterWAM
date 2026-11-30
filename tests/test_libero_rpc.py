"""Transport checks without model weights or a LIBERO simulator."""

import os
import socket
import sys
import tempfile
import time
import unittest
from multiprocessing import Process
from multiprocessing.connection import Client
from pathlib import Path
from unittest.mock import patch

from experiments.libero.libero_rpc import ModelServerPool, RemoteLiberoPolicy, serve_model


def _predict(payload):
    if payload["task_description"] == "fail":
        raise ValueError("expected failure")
    return (
        payload["obs"]["state"],
        payload["task_description"],
        payload["sag_coupling_process_noise_seed"],
        payload["sag_coupling_acceptance_seed"],
    )


class LiberoRpcTest(unittest.TestCase):
    def test_shared_server_for_multiple_clients(self):
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
        authkey = os.urandom(24)
        process = Process(target=serve_model, args=(_predict,), kwargs={"port": port, "authkey": authkey})
        process.start()
        try:
            deadline = time.monotonic() + 10
            while True:
                try:
                    with Client(("127.0.0.1", port), authkey=authkey) as connection:
                        connection.send(("ping", {}))
                        self.assertEqual(connection.recv()["result"], "pong")
                    break
                except ConnectionRefusedError:
                    if time.monotonic() >= deadline:
                        self.fail("model server did not start")
                    time.sleep(0.05)

            with patch.dict(os.environ, {
                "LIBERO_MODEL_SERVER_PORT": str(port),
                "LIBERO_MODEL_SERVER_AUTHKEY": authkey.hex(),
            }):
                first = RemoteLiberoPolicy(torch_dtype="bf16")
                second = RemoteLiberoPolicy(torch_dtype="bf16")
                try:
                    self.assertEqual(
                        first.predict_action_chunk(
                            obs={"state": [1, 2]},
                            task_description="pick",
                            sag_coupling_process_noise_seed=42,
                            sag_coupling_acceptance_seed=43,
                            model=object(),
                        ),
                        ([1, 2], "pick", 42, 43),
                    )
                    self.assertEqual(
                        second.predict_action_chunk(obs={"state": [3]}, task_description="place"),
                        ([3], "place", None, None),
                    )
                    with self.assertRaisesRegex(RuntimeError, "expected failure"):
                        first.predict_action_chunk(obs={"state": []}, task_description="fail")
                finally:
                    first.close()
                    second.close()
        finally:
            process.terminate()
            process.join(timeout=5)
            if process.is_alive():
                process.kill()
                process.join()

    def test_model_server_pool_starts_and_stops(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            script = root / "experiments/libero/libero_model_server.py"
            script.parent.mkdir(parents=True)
            script.write_text(
                "import os\n"
                "from multiprocessing.connection import Listener\n"
                "port = int(os.environ['LIBERO_MODEL_SERVER_PORT'])\n"
                "key = bytes.fromhex(os.environ['LIBERO_MODEL_SERVER_AUTHKEY'])\n"
                "with Listener(('127.0.0.1', port), authkey=key) as server:\n"
                "    while True:\n"
                "        connection = server.accept()\n"
                "        with connection:\n"
                "            while True:\n"
                "                try:\n"
                "                    operation, payload = connection.recv()\n"
                "                except EOFError:\n"
                "                    break\n"
                "                result = 'pong' if operation == 'ping' else payload['task_description']\n"
                "                connection.send({'ok': True, 'result': result})\n",
                encoding="utf-8",
            )
            with socket.socket() as probe:
                probe.bind(("127.0.0.1", 0))
                port = probe.getsockname()[1]
            pool = ModelServerPool(
                gpu_ids=["0"],
                config_name="sim_libero",
                task_choice="test",
                ckpt="unused",
                num_trials=1,
                output_dir=root / "outputs",
                extra_overrides=[],
                project_root=root,
                base_port=port,
                startup_timeout_seconds=10,
                server_python=sys.executable,
            )
            try:
                # The server must use its explicit interpreter even when the
                # manager's interpreter would be unusable for a model process.
                with patch("experiments.libero.libero_rpc.sys.executable", str(root / "missing-python")):
                    pool.start()
                with patch.dict(os.environ, pool.client_env("0")):
                    client = RemoteLiberoPolicy(torch_dtype="bf16")
                    try:
                        self.assertEqual(
                            client.predict_action_chunk(obs={}, task_description="pick"),
                            "pick",
                        )
                    finally:
                        client.close()
            finally:
                pool.close()
