"""Launch the loopback API and bind its lifetime to the parent's stdin pipe."""

import argparse
import json
import os
from pathlib import Path
import secrets
import socket
import sys
import threading
import time

import uvicorn

from ccx_sidecar.api import create_app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--parent-pipe", action="store_true", help="Exit when the parent closes stdin.")
    args = parser.parse_args()
    token = secrets.token_urlsafe(32)
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    server = uvicorn.Server(uvicorn.Config(
        create_app(args.data_dir / "workspaces.sqlite3", token),
        access_log=False, log_level="warning", timeout_graceful_shutdown=2,
    ))

    def watch_parent():
        sys.stdin.buffer.read(1)
        server.should_exit = True
        time.sleep(4)
        os._exit(0)

    if args.parent_pipe:
        threading.Thread(target=watch_parent, daemon=True).start()
    try:
        # The socket is already bound, so another process cannot claim the reported port.
        print(json.dumps({"port": listener.getsockname()[1], "token": token}), flush=True)
        server.run(sockets=[listener])
    finally:
        listener.close()


if __name__ == "__main__":
    main()
