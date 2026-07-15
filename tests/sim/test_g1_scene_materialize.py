"""``load_g1_demo_scene`` must materialise outside the menagerie cache.

The cache that ``robot_descriptions`` resolves ``g1_with_hands.xml`` from is
read-only in CI and packaged installs. Writing the placeholder-substituted
scene beside it (the old behaviour) raised ``PermissionError`` there. These
tests pin the loader to a *read-only* fake cache and assert it still compiles
the fixed-base model end-to-end without touching that directory — no GL needed,
so they run on the GL-less runners where the bug actually bit.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

mujoco = pytest.importorskip("mujoco", reason="aeros[sim] extra not installed")
pytest.importorskip("robot_descriptions", reason="robot_descriptions not installed")

from aeros.sim import g1_scene  # noqa: E402
from aeros.sim.g1_scene import g1_with_hands_path, load_g1_demo_scene  # noqa: E402


def _read_only_cache(tmp_path: Path, request: pytest.FixtureRequest) -> Path:
    """Fake menagerie dir with g1_with_hands.xml + assets, then chmod read-only.

    Symlinks point at the real cached files (read-only reads are fine); the
    directory itself is made unwritable so any attempt to materialise into it
    fails loudly. A finalizer restores the mode so pytest can clean up.
    """
    real_g1 = g1_with_hands_path()
    cache = tmp_path / "menagerie_ro"
    cache.mkdir()
    (cache / real_g1.name).symlink_to(real_g1)
    (cache / "assets").symlink_to(real_g1.parent / "assets")
    os.chmod(cache, 0o555)
    request.addfinalizer(lambda: os.chmod(cache, 0o755))
    return cache


def test_load_succeeds_with_read_only_cache(
    tmp_path: Path, request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache = _read_only_cache(tmp_path, request)
    monkeypatch.setattr(g1_scene, "g1_with_hands_path", lambda: cache / g1_with_hands_path().name)

    # Old behaviour wrote .aeros_..._scene.xml into this dir → PermissionError.
    runtime = load_g1_demo_scene()

    model = runtime.model
    free = [j for j in range(model.njnt) if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE]
    assert not free, "fixed-base model should carry no free joint"
    for body in ("left_wrist_yaw_link", "right_wrist_yaw_link"):
        assert mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body) >= 0
    for obj in ("bottle", "cup", "plate", "bowl"):
        assert mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, obj) >= 0


def test_load_writes_nothing_into_cache(
    tmp_path: Path, request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache = _read_only_cache(tmp_path, request)
    real_name = g1_with_hands_path().name
    monkeypatch.setattr(g1_scene, "g1_with_hands_path", lambda: cache / real_name)

    load_g1_demo_scene()

    # Only the two fixtures we created remain; no materialised scene leaked in.
    assert sorted(p.name for p in cache.iterdir()) == sorted(["assets", real_name])
