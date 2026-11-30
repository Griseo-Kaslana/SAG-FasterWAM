"""Exercise RoboTwin-compatible framing, array round trips and session isolation."""

import json
import socket
import threading
import unittest

import numpy as np

from experiments.robotwin.robotwin_model_server import FasterWAMSessionModel
from experiments.robotwin.robotwin_rpc import ModelServer, receive, send


class Policy:
    replan_steps = 8
    def reset(self):
        pass

    def _infer_action_chunk(self, obs, instruction):
        if instruction == "fail":
            raise ValueError("expected failure")
        return np.array([[self._fasterwam_trace_episode_idx, self._fasterwam_trace_replan_idx]], dtype=np.float32)


class RobotwinRpcTests(unittest.TestCase):
    def test_protocol_and_independent_replan_counters(self):
        session_model = FasterWAMSessionModel(Policy(), policy_identity={"method": "base"})
        server = ModelServer(session_model)
        clients = []
        threads = []
        try:
            for _ in range(2):
                worker, client = socket.socketpair()
                clients.append(client)
                thread = threading.Thread(target=server.handle_client, args=(worker,), daemon=True)
                threads.append(thread)
                thread.start()
            for client, episode in zip(clients, [3, 7]):
                # Deliberately split the 4-byte header across writes.
                body = json.dumps({"cmd": "reset_model", "obs": {"__episode_index__": episode}}).encode()
                frame = len(body).to_bytes(4, "big") + body
                client.sendall(frame[:1])
                client.sendall(frame[1:3])
                client.sendall(frame[3:])
                self.assertEqual(receive(client), {"res": {"ok": True}})
                send(client, {"cmd": "metadata"})
                self.assertEqual(receive(client)["res"], session_model.metadata())
            for client_index, expected_replan in [(0, 0), (0, 1), (1, 0), (0, 2)]:
                client = clients[client_index]
                episode = [3, 7][client_index]
                send(client, {"cmd": "infer_action_chunk", "obs": {
                    "__instruction__": "pick", "__episode_index__": episode,
                    "image": np.zeros((2, 3, 3), dtype=np.uint8),
                }})
                result = receive(client)["res"]
                self.assertEqual(result.dtype, np.float32)
                np.testing.assert_array_equal(result, [[episode, expected_replan]])
            send(clients[1], {"cmd": "infer_action_chunk", "obs": {"__instruction__": "fail"}})
            self.assertIn("expected failure", receive(clients[1])["error"])
        finally:
            for client in clients:
                client.close()
            for thread in threads:
                thread.join(timeout=5)
                self.assertFalse(thread.is_alive())
