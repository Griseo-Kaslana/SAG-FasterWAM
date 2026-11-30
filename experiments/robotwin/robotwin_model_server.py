#!/usr/bin/env python3
"""FasterWAM RoboTwin model server with per-client session isolation.

Serves one FasterWAM policy over the RoboTwin socket protocol
(script/policy_model_server.py) so that many CPU-only environment workers
can share a single GPU-resident model.

RPC surface (dispatched by the generic ModelServer):
- ``infer_action_chunk(obs)``: runs one full action-chunk inference and
  returns the denormalized ``[T, D]`` numpy chunk.  ``obs`` must carry two
  extra keys injected by the client: ``__instruction__`` (str) and
  ``__episode_index__`` (int, frozen-list position for trace attribution).
  The action queue / replan logic lives client-side, so the underlying
  inference is stateless per call.
- ``reset_model(obs)``: resets the calling connection's replan counter and
  the shared policy timing state.  ``obs`` carries ``__episode_index__``.

A single global inference lock serializes DiT calls; inference (~0.3 s) is
tiny next to environment stepping (10-30 s per replan window), so the lock
costs no throughput and guarantees trace rows get the right episode index.
"""

from __future__ import annotations

import argparse
import os
import sys
import threading
import time
from pathlib import Path


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument(
        "eval_args",
        nargs=argparse.REMAINDER,
        help="official eval_policy.py arguments, preceded by --",
    )
    parsed = parser.parse_args()
    if parsed.eval_args[:1] == ["--"]:
        parsed.eval_args = parsed.eval_args[1:]
    if not parsed.eval_args:
        parser.error("official evaluator arguments are required after --")
    return parsed


class FasterWAMSessionModel:
    """RPC-visible wrapper giving each client connection its own session."""

    def __init__(self, policy, trace_path: Path | None = None, *, policy_identity=None):
        self._policy = policy
        self._infer_lock = threading.Lock()
        self._sessions: dict[int, dict] = {}
        self._trace_path = trace_path
        self._policy_identity = policy_identity
        if trace_path is not None:
            trace_path.parent.mkdir(parents=True, exist_ok=True)

    def metadata(self):
        from experiments.robotwin.evaluation_identity import fingerprint

        if self._policy_identity is None:
            raise ValueError("Model identity is missing. Start the server through robotwin_model_server.py")
        metadata = {"protocol": "fasterwam-robotwin-v1", "policy": self._policy_identity,
                    "replan_steps": int(self._policy.replan_steps)}
        metadata["fingerprint"] = fingerprint(metadata)
        return metadata

    def _write_trace(self, record: dict) -> None:
        if self._trace_path is None:
            return
        import json as _json
        record["wall_time_unix_s"] = time.time()
        with self._trace_path.open("a", encoding="utf-8") as stream:
            _json.dump(record, stream, separators=(",", ":"))
            stream.write("\n")
            stream.flush()

    def _session(self) -> dict:
        ident = threading.get_ident()
        session = self._sessions.get(ident)
        if session is None:
            session = {"replan_idx": 0, "episode_index": -1}
            self._sessions[ident] = session
        return session

    def reset_model(self, obs=None):
        session = self._session()
        session["replan_idx"] = 0
        if isinstance(obs, dict) and "__episode_index__" in obs:
            session["episode_index"] = int(obs["__episode_index__"])
        with self._infer_lock:
            self._policy.reset()
        return {"ok": True}

    def infer_action_chunk(self, obs):
        if not isinstance(obs, dict):
            raise ValueError("obs must be a dict")
        obs = dict(obs)
        instruction = obs.pop("__instruction__", None)
        if instruction is None:
            raise ValueError("obs missing __instruction__")
        episode_index = int(obs.pop("__episode_index__", -1))
        session = self._session()
        with self._infer_lock:
            # Point the SAG-Residual trace capture at the true frozen episode.
            self._policy._fasterwam_trace_episode_idx = episode_index
            self._policy._fasterwam_trace_replan_idx = session["replan_idx"]
            chunk = self._policy._infer_action_chunk(obs, instruction)
            stats = getattr(self._policy, "_last_infer_stats", None)
            if stats is not None:
                self._write_trace({
                    "episode_idx": episode_index,
                    "replan_idx": session["replan_idx"],
                    "sag_coupling_stats": stats,
                })
            session["replan_idx"] += 1
        return chunk


def main() -> None:
    # See eval_robotwin_frozen.py: the script's own directory contains a
    # local fasterwam/ policy dir that would shadow the real package.
    script_parent = Path(__file__).resolve().parent
    sys.path = [
        entry for entry in sys.path
        if entry and Path(entry).resolve() != script_parent
    ]
    args = _parse_args()

    project_root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(project_root))
    from experiments.robotwin.robotwin_rpc import ModelServer, load_policy_config
    from experiments.robotwin.fasterwam_policy.deploy_policy import get_model

    user_config = load_policy_config(args.eval_args)
    from experiments.robotwin.evaluation_identity import policy_identity

    # Capture the files used at load time, not whatever is on disk at resume time.
    identity = policy_identity(user_config)
    policy = get_model(user_config)

    trace_env = os.environ.get("FASTERWAM_SAG_COUPLING_TRACE_PATH")
    session_model = FasterWAMSessionModel(
        policy, trace_path=Path(trace_env) if trace_env else None, policy_identity=identity,
    )
    server = ModelServer(
        session_model, host=args.host, port=args.port
    )
    server.start()


if __name__ == "__main__":
    main()
