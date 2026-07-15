"""``python -m bridge.app`` — bridge boot CLI.

Thin argparse wrapper around uvicorn so operators can flip the
``--demo-rules`` flag at boot. Equivalent to setting
``AEROS_DEMO_RULES=1`` in the systemd unit; this entrypoint exists so
``aeros bridge up --demo-rules`` reads naturally on the command line
(the systemd unit defaults the variable to unset so production /
investor-pitched bridges never accidentally load demo_only rules).

Other uvicorn knobs (host / port / reload) are passed through verbatim;
this wrapper is a convenience, not a replacement for direct uvicorn
invocation.
"""

from __future__ import annotations

import argparse
import os
import sys


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m bridge.app",
        description="Boot the AEROS bridge (uvicorn under the hood).",
    )
    parser.add_argument(
        "--demo-rules",
        action="store_true",
        help=(
            "Load demo_only governance rules from bridge/configs/governance/. "
            "Default off; production and "
            "investor-pitched bridges must NOT set this flag. Sets "
            "AEROS_DEMO_RULES=1 before importing the FastAPI app."
        ),
    )
    parser.add_argument("--host", default=os.environ.get("AEROS_BRIDGE_HOST", "127.0.0.1"))
    parser.add_argument(
        "--port", type=int, default=int(os.environ.get("AEROS_BRIDGE_PORT", "8000")),
    )
    parser.add_argument("--reload", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    if args.demo_rules:
        os.environ["AEROS_DEMO_RULES"] = "1"
    import uvicorn

    uvicorn.run(
        "bridge.app.main:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
