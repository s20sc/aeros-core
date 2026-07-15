"""CLI commands for the AEROS evolution engine.

Registers ``aeros registry`` and ``aeros deploy`` sub-command groups onto an
existing argparse subparser object. Intended to be called from the top-level
``aeros.cli.main`` entry point.
"""

from __future__ import annotations

from typing import Any


def register_evolution_commands(subparsers: Any) -> None:
    """Attach evolution sub-commands to *subparsers*.

    Adds the following command groups:
    - ``aeros registry list [--ecm-id ID] [--status STATUS]``
    - ``aeros registry publish <ecm-id> <version> <package-path>``
    - ``aeros deploy run <ecm-id> <new-version>``
    - ``aeros deploy rollback <ecm-id> [--target-version VER]``
    - ``aeros deploy status <deployment-id>``
    """
    ...
