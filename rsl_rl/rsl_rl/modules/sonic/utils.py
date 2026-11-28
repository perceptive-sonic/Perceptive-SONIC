"""Small utilities used by the SONIC network modules."""

from __future__ import annotations

import importlib
from collections.abc import Mapping


_TARGET_ALIASES = {
    "gear_sonic.trl.modules.base_module.BaseModule": "rsl_rl.modules.sonic.base_module.BaseModule",
    "gear_sonic.trl.modules.universal_token_modules.UniversalTokenModule": (
        "rsl_rl.modules.sonic.token_module.UniversalTokenModule"
    ),
    "groot.rl.agents.modules.modules.BaseModule": "rsl_rl.modules.sonic.base_module.BaseModule",
    "groot.rl.trl.modules.universal_token_modules.UniversalTokenModule": (
        "rsl_rl.modules.sonic.token_module.UniversalTokenModule"
    ),
}


class ConfigDict(dict):
    """Dictionary with attribute access for Hydra/OmegaConf-style configs."""

    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError as exc:
            raise AttributeError(name) from exc

    def copy(self):
        return ConfigDict((key, to_config(value)) for key, value in self.items())


def to_config(value):
    """Recursively convert mappings to :class:`ConfigDict`."""

    if isinstance(value, ConfigDict):
        return value
    if isinstance(value, Mapping):
        return ConfigDict((key, to_config(item)) for key, item in value.items())
    if isinstance(value, list):
        return [to_config(item) for item in value]
    if isinstance(value, tuple):
        return tuple(to_config(item) for item in value)
    return value


def import_type_from_str(path: str):
    """Import a type from a dotted path, applying local SONIC migration aliases."""

    path = _TARGET_ALIASES.get(path, path)
    module_name, type_name = path.rsplit(".", 1)
    module = importlib.import_module(module_name)
    return getattr(module, type_name)


def custom_instantiate(config, **kwargs):
    """Instantiate a Hydra-style config with a ``_target_`` field."""

    if config is None:
        return None
    config = to_config(config).copy()
    for key in ("_recursive_", "_convert_", "_partial_"):
        config.pop(key, None)
    config.pop("_resolve", None)
    target = config.pop("_target_")
    cls = import_type_from_str(target)
    config.update(kwargs)
    return cls(**config)


def freeze_module(module):
    """Freeze all parameters in a module and switch it to eval mode."""

    for param in module.parameters():
        param.requires_grad = False
    module.eval()
    return module


def filter_state_dict(state_dict, prefix: str):
    """Filter a state dict by prefix and strip that prefix from the keys."""

    prefix = prefix.rstrip(".")
    return {
        key[len(prefix) + 1 :]: value
        for key, value in state_dict.items()
        if key == prefix or key.startswith(prefix + ".")
    }
