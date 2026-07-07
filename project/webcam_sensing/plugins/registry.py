from __future__ import annotations

from collections import defaultdict
from typing import Any


class ModulePluginRegistry:
    """
    Lightweight runtime plugin registry.
    Supports creating or replacing module implementations by key/name.
    """

    def __init__(self):
        self._plugins: dict[str, dict[str, Any]] = defaultdict(dict)

    def register(self, module_key: str, plugin_name: str, factory: Any) -> None:
        self._plugins[module_key][plugin_name] = factory

    def create(
        self,
        module_key: str,
        plugin_name: str,
        bus: Any,
        cfg: Any,
        stats: Any,
    ) -> Any:
        factories = self._plugins.get(module_key, {})
        if plugin_name not in factories:
            known = ", ".join(sorted(factories.keys()))
            raise ValueError(
                f"Unknown plugin '{plugin_name}' for '{module_key}'. Known: {known or '-'}"
            )
        return factories[plugin_name](bus, cfg, stats)

    def available(self, module_key: str) -> list[str]:
        return sorted(self._plugins.get(module_key, {}).keys())
