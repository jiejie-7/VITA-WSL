"""Pin the upstream namespace package, which otherwise loses to VITA's utils package."""
from pathlib import Path
import sys
from types import ModuleType


def pin_namespaces(root):
    expected = Path(root) / "external/pymarl2/src/utils"
    if "utils" in sys.modules:
        current = list(getattr(sys.modules["utils"], "__path__", []))
        if current != [str(expected)]:
            raise RuntimeError(f"utils already imported from {current}; use the isolated launcher")
    else:
        package = ModuleType("utils")
        package.__path__ = [str(expected)]
        package.__package__ = "utils"
        sys.modules["utils"] = package
