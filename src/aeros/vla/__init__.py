"""VLA inference sidecar — out-of-process action-chunk inference for VLA-ECMs.

A VLA-ECM (e.g. ``ecm_library/vla_pick``) runs its control loop inside the
skill process; the *inference* runs here, in a separate sidecar process
reached over HTTP. Keeping inference out of the skill's process boundary is
deliberate: the heavy, less-trusted model weights never share the skill's
(seccomp-confined) address space, and the backend (deterministic ``stub`` vs
real ``smolvla``) can be swapped without touching the governed skill or the
agent's identity.
"""

from aeros.vla.backends import (
    StubVLABackend,
    VLABackend,
    make_backend,
)
from aeros.vla.client import VLASidecarClient

__all__ = [
    "StubVLABackend",
    "VLABackend",
    "VLASidecarClient",
    "make_backend",
]
