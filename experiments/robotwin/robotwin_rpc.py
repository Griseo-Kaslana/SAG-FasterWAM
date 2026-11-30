"""Simulator-free server for RoboTwin's length-prefixed JSON RPC protocol.

Wire compatibility: RoboTwin script/policy_model_server.py at bf44be51.
Each connection is handled by one thread, preserving policy session isolation.
"""

from __future__ import annotations

import base64
import json
import socket
import threading
import traceback

import numpy as np


def _encode(value):
    if isinstance(value, np.ndarray):
        return {"__numpy_array__": True, "data": base64.b64encode(value.tobytes()).decode("ascii"),
                "dtype": str(value.dtype), "shape": value.shape}
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Unsupported RPC value: {type(value).__name__}")


def _decode(value):
    if value.get("__numpy_array__"):
        dtype = np.dtype(value["dtype"])
        if dtype.hasobject:
            raise ValueError("Object arrays are not supported by RPC")
        return np.frombuffer(base64.b64decode(value["data"]), dtype=dtype).reshape(value["shape"])
    return value


def _receive_exact(connection, size):
    parts = bytearray()
    while len(parts) < size:
        part = connection.recv(size - len(parts))
        if not part:
            raise EOFError("RPC connection closed")
        parts.extend(part)
    return parts


def receive(connection):
    length = int.from_bytes(_receive_exact(connection, 4), "big")
    return json.loads(_receive_exact(connection, length).decode("utf-8"), object_hook=_decode)


def send(connection, message):
    data = json.dumps(message, default=_encode).encode("utf-8")
    connection.sendall(len(data).to_bytes(4, "big") + data)


class ModelServer:
    def __init__(self, model, host="127.0.0.1", port=8000):
        self.model = model
        self.host, self.port = host, port

    def handle_client(self, connection):
        with connection:
            while True:
                try:
                    request = receive(connection)
                except (EOFError, ConnectionError):
                    return
                try:
                    command = request["cmd"]
                    if command not in {"reset_model", "infer_action_chunk", "metadata"}:
                        raise ValueError(f"Unknown RPC method: {command}")
                    method = getattr(self.model, command)
                    obs = request.get("obs")
                    result = method(obs) if obs is not None else method()
                    send(connection, {"res": result})
                except (ConnectionError, OSError):
                    return
                except Exception as error:
                    send(connection, {"error": f"Error handling request: {error}",
                                      "traceback": traceback.format_exc()})
                    return

    def start(self):
        with socket.socket() as listener:
            listener.bind((self.host, self.port))
            listener.listen(64)
            print(f"FASTERWAM_MODEL_SERVER_READY port={self.port}", flush=True)
            while True:
                connection, _ = listener.accept()
                threading.Thread(target=self.handle_client, args=(connection,), daemon=True).start()


def load_policy_config(arguments):
    """Read the same --config/--overrides arguments as RoboTwin's server."""
    import argparse
    import ast
    import yaml

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--overrides", nargs=argparse.REMAINDER, default=[])
    args = parser.parse_args(arguments)
    with open(args.config, encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    if len(args.overrides) % 2:
        parser.error("--overrides expects --key value pairs")
    for key, value in zip(args.overrides[::2], args.overrides[1::2]):
        try:
            value = ast.literal_eval(value)
        except (ValueError, SyntaxError):
            pass
        config[key.lstrip("-")] = value
    return config


def validate_metadata(metadata):
    from experiments.robotwin.evaluation_identity import fingerprint

    if (not isinstance(metadata, dict) or metadata.get("protocol") != "fasterwam-robotwin-v1"
            or type(metadata.get("replan_steps")) is not int or metadata["replan_steps"] <= 0
            or "policy" not in metadata
            or metadata.get("fingerprint") != fingerprint({key: value for key, value in metadata.items()
                                                          if key != "fingerprint"})):
        raise ValueError("Invalid model metadata. Restart the server with the current SAG-FasterWAM code")
    return metadata


def model_metadata(host, port, timeout=30):
    with socket.create_connection((host, port), timeout=timeout) as connection:
        send(connection, {"cmd": "metadata"})
        response = receive(connection)
    if "error" in response:
        raise RuntimeError(response["error"])
    return validate_metadata(response.get("res"))
