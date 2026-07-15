"""ECM lifecycle management: install, activate, deactivate, uninstall."""

import logging
from pathlib import Path

logger = logging.getLogger(__name__)


class ECMValidator:
    """Validates ECM structure before lifecycle operations."""

    @staticmethod
    def validate(ecm_dir: Path) -> list[str]:
        """Validate an ECM directory. Returns list of errors (empty = valid)."""
        errors = []
        if not (ecm_dir / "ecm.yaml").exists():
            errors.append("Missing ecm.yaml")
        if not (ecm_dir / "permissions.yaml").exists():
            errors.append("Missing permissions.yaml")
        skills_dir = ecm_dir / "skills"
        if not skills_dir.is_dir():
            errors.append("Missing skills/ directory")
        return errors


def install_ecm(ecm_dir: Path) -> None:
    """Install an ECM: validate + run any setup hooks."""
    errors = ECMValidator.validate(ecm_dir)
    if errors:
        raise ValueError(f"ECM validation failed: {', '.join(errors)}")
    logger.info(f"ECM installed: {ecm_dir.name}")


def activate_ecm(ecm_id: str) -> None:
    """Activate an ECM."""
    logger.info(f"ECM activated: {ecm_id}")


def deactivate_ecm(ecm_id: str) -> None:
    """Deactivate an ECM."""
    logger.info(f"ECM deactivated: {ecm_id}")


def uninstall_ecm(ecm_id: str) -> None:
    """Uninstall an ECM: cleanup resources."""
    logger.info(f"ECM uninstalled: {ecm_id}")
