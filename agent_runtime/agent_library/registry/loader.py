"""Dynamic agent loading and auto-discovery.

The platform goal is: drop a folder into ``agent_library`` and have its agents
register themselves automatically. ``AgentLoader`` supports importing a package,
importing a filesystem directory, and scanning a parent directory whose
sub-folders are independent agent packages. After import, every concrete
``BaseAgent`` subclass found is registered.
"""

from __future__ import annotations

import importlib
import importlib.util
import inspect
import pkgutil
import sys
from pathlib import Path
from types import ModuleType

from agent_library.base.agent import BaseAgent
from agent_library.base.exceptions import RegistryException
from agent_library.base.metadata import AgentMetadata
from agent_library.registry.registry import AgentRegistry, default_registry
from agent_library.shared.logging import get_logger

_logger = get_logger("agent_library.loader")


class AgentLoader:
    """Imports modules and registers the agents they define."""

    def __init__(self, registry: AgentRegistry | None = None) -> None:
        # NB: an empty AgentRegistry is falsy (__len__ == 0), so `or` would
        # silently discard a caller-supplied empty registry. Compare to None.
        self.registry = registry if registry is not None else default_registry

    # ----- public API ------------------------------------------------------ #

    def load_package(self, package: str) -> list[str]:
        """Import a package and all submodules, registering discovered agents."""
        try:
            module = importlib.import_module(package)
        except ImportError as exc:
            raise RegistryException(f"Cannot import agent package '{package}': {exc}") from exc
        self._import_submodules(module)
        return self._register_discovered()

    def load_path(self, path: str | Path, *, package_name: str | None = None) -> list[str]:
        """Import a single directory (treated as a package) or a single .py file."""
        p = Path(path).resolve()
        if not p.exists():
            raise RegistryException(f"Agent path does not exist: {p}")
        if p.is_file():
            self._import_file(p)
        else:
            self._import_directory(p, package_name=package_name)
        return self._register_discovered()

    def discover(self, root: str | Path) -> list[str]:
        """Scan ``root``: each immediate sub-folder is an independent agent package.

        This is the "drop a folder in and it's discovered" entry point.
        """
        root_path = Path(root).resolve()
        if not root_path.is_dir():
            raise RegistryException(f"Discovery root is not a directory: {root_path}")
        loaded: list[str] = []
        for child in sorted(root_path.iterdir()):
            if child.name.startswith((".", "_")):
                continue
            if child.is_dir() and (child / "__init__.py").exists():
                self._import_directory(child)
            elif child.is_dir():
                for py in sorted(child.glob("*.py")):
                    if not py.name.startswith("_"):
                        self._import_file(py)
            elif child.suffix == ".py" and not child.name.startswith("_"):
                self._import_file(child)
        loaded.extend(self._register_discovered())
        return loaded

    # ----- internals -------------------------------------------------------- #

    def _import_submodules(self, package: ModuleType) -> None:
        if not hasattr(package, "__path__"):
            return  # plain module, already imported
        for info in pkgutil.walk_packages(package.__path__, prefix=f"{package.__name__}."):
            if info.name.rsplit(".", 1)[-1].startswith("_"):
                continue
            importlib.import_module(info.name)

    def _import_directory(self, directory: Path, *, package_name: str | None = None) -> None:
        parent = str(directory.parent)
        added = parent not in sys.path
        if added:
            sys.path.insert(0, parent)
        try:
            pkg = package_name or directory.name
            module = importlib.import_module(pkg)
            self._import_submodules(module)
        finally:
            if added:
                sys.path.remove(parent)

    def _import_file(self, file: Path) -> None:
        mod_name = f"_agentlib_dyn_{file.stem}_{abs(hash(str(file)))}"
        spec = importlib.util.spec_from_file_location(mod_name, file)
        if spec is None or spec.loader is None:
            raise RegistryException(f"Cannot build import spec for {file}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[mod_name] = module
        spec.loader.exec_module(module)

    def _register_discovered(self) -> list[str]:
        """Register every concrete BaseAgent subclass currently known."""
        registered: list[str] = []
        for cls in _all_concrete_agents():
            try:
                self.registry.register(cls)
                registered.append(cls.metadata.agent_name)
            except RegistryException as exc:
                # Already registered to the same class is fine; log conflicts.
                if "already registered" not in str(exc):
                    _logger.warning(
                        "agent.register.skip",
                        extra={"event": "agent.register.skip", "cls": cls.__name__,
                               "reason": str(exc)},
                    )
        return registered


def _all_concrete_agents() -> list[type[BaseAgent]]:
    seen: set[type[BaseAgent]] = set()

    def walk(cls: type[BaseAgent]) -> None:
        for sub in cls.__subclasses__():
            if sub not in seen:
                seen.add(sub)
                walk(sub)

    walk(BaseAgent)
    return [
        c
        for c in seen
        if not inspect.isabstract(c)
        and not c.__dict__.get("__abstract_agent__")
        and isinstance(getattr(c, "metadata", None), AgentMetadata)
    ]


__all__ = ["AgentLoader"]
