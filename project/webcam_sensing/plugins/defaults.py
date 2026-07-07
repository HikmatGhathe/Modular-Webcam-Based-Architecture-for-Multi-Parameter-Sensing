from __future__ import annotations

from webcam_sensing.behavior.modules import BehaviorDummyModule, BehaviorModule
from webcam_sensing.plugins.registry import ModulePluginRegistry
from webcam_sensing.rppg.modules import RPPGDummyModule, RPPGPOSModule


def register_default_plugins(registry: ModulePluginRegistry) -> None:
    registry.register("rppg", "pos", lambda b, c, s: RPPGPOSModule(b, c, s))
    registry.register("rppg", "dummy", lambda b, c, s: RPPGDummyModule(b, c, s))
    registry.register("behavior", "default", lambda b, c, s: BehaviorModule(b, c, s))
    registry.register("behavior", "dummy", lambda b, c, s: BehaviorDummyModule(b, c, s))
