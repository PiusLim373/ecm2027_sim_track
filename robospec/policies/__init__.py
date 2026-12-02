"""Policy registry: short name -> "module:Class"."""
import importlib

REGISTRY = {
    "hero": "robospec.policies.hero:Hero",
    "dummy_move_test": "robospec.policies.dummy_move_test:DummyMoveTest",
}


def load(name: str):
    """Accept a registry name or a full "module:Class" path."""
    module, cls = REGISTRY.get(name, name).split(":")
    return getattr(importlib.import_module(module), cls)
