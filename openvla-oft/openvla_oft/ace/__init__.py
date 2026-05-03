"""Reusable ACE runtime for standalone policy inference."""

from .config import ace_is_enabled, sync_ace_config, validate_ace_settings

__all__ = [
    "ACEPolicyConfig",
    "ACEPolicyRunner",
    "ace_is_enabled",
    "sync_ace_config",
    "validate_ace_settings",
]


def __getattr__(name: str):
    if name in {"ACEPolicyConfig", "ACEPolicyRunner"}:
        from .runtime import ACEPolicyConfig, ACEPolicyRunner

        return {
            "ACEPolicyConfig": ACEPolicyConfig,
            "ACEPolicyRunner": ACEPolicyRunner,
        }[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
