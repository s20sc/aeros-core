"""ECM loader: loads ECM definitions from YAML and instantiates modules."""

import importlib.util
import logging
from pathlib import Path
from types import ModuleType
from typing import Any

import yaml

logger = logging.getLogger(__name__)


def _load_skill_module(skill_name: str, skill_path: Path, ecm_name: str) -> dict[str, Any] | None:
    """Dynamically load a single skill Python file. Returns skill dict or None on failure."""
    try:
        spec = importlib.util.spec_from_file_location(skill_name, skill_path)
        if spec is None or spec.loader is None:
            logger.warning("ECM %s: cannot create spec for skill %s", ecm_name, skill_name)
            return None
        module: ModuleType = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return {"module": module, "ecm_id": ecm_name}
    except Exception as exc:
        logger.warning("ECM %s: failed to load skill %s — %s", ecm_name, skill_name, exc)
        return None


class ECMLoader:
    """Loads ECM packages from a directory of YAML + Python skill files."""

    def __init__(self, ecm_root: str | Path):
        self.ecm_root = Path(ecm_root)
        self._registry: dict[str, dict[str, Any]] = {}

    def load(self, ecm_name: str) -> dict[str, Any]:
        """Load a single ECM by name. Returns dict with metadata + skills."""
        ecm_path = self.ecm_root / ecm_name
        meta_file = ecm_path / "ecm.yaml"
        if not meta_file.exists():
            raise FileNotFoundError(f"ECM {ecm_name}: ecm.yaml not found at {meta_file}")

        with open(meta_file) as f:
            meta = yaml.safe_load(f)

        skills: dict[str, dict[str, Any] | None] = {}
        skills_dir = ecm_path / "skills"
        if skills_dir.is_dir():
            for skill_file in skills_dir.glob("*.py"):
                if skill_file.name.startswith("_"):
                    continue
                skill_entry = _load_skill_module(skill_file.stem, skill_file, ecm_name)
                skills[skill_file.stem] = skill_entry

        result = {"name": ecm_name, "path": str(ecm_path), "metadata": meta, "skills": skills}
        self._registry[ecm_name] = result
        return result

    def list_ecms(self) -> list[str]:
        """List all available ECM names in the root directory."""
        return [d.name for d in self.ecm_root.iterdir() if d.is_dir() and (d / "ecm.yaml").exists()]
