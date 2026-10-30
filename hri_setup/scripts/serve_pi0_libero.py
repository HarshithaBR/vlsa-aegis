#!/usr/bin/env python3
"""Serve pi0-libero over a local socket. Run with the openpi virtualenv."""
from __future__ import annotations

import pickle
import socket
import struct

import numpy as np

from openpi.policies import policy_config as _policy_config
from openpi.training import config as _config

CHECKPOINT = "/home/rajaprak/.cache/openpi/openpi-assets/checkpoints/pi0_libero"
HOST = "127.0.0.1"
PORT = 8000


def _recv(conn, n: int) -> bytes:
    buf = b""
    while len(buf) < n:
        chunk = conn.recv(n - len(buf))
        if not chunk:
            raise EOFError
        buf += chunk
    return buf


def main() -> None:
    print("loading pi0_libero...", flush=True)
    policy = _policy_config.create_trained_policy(
        _config.get_config("pi0_libero"),
        CHECKPOINT,
    )
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind((HOST, PORT))
    server.listen(1)
    print(f"PI0_SERVER_READY {HOST}:{PORT}", flush=True)
    while True:
        conn, _ = server.accept()
        try:
            while True:
                n = struct.unpack(">I", _recv(conn, 4))[0]
                if n == 0:
                    break
                obs = pickle.loads(_recv(conn, n))
                out = policy.infer(obs)
                actions = np.asarray(out["actions"])
                payload = pickle.dumps({"actions": actions})
                conn.sendall(struct.pack(">I", len(payload)) + payload)
        except EOFError:
            pass
        finally:
            conn.close()


if __name__ == "__main__":
    main()
