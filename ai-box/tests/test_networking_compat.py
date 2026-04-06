from __future__ import annotations

import importlib
import importlib.util
import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

NETWORKING_ROOT = PROJECT_ROOT / "networking"


def _load_package(module_name: str, module_path: Path, package_root: Path):
    spec = importlib.util.spec_from_file_location(
        module_name,
        module_path,
        submodule_search_locations=[str(package_root)],
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load module: {module_name}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


networking = _load_package("networking", NETWORKING_ROOT / "__init__.py", NETWORKING_ROOT)
gstreamer_client = importlib.import_module("networking.gstreamer_client")
gstreamer_server = importlib.import_module("networking.gstreamer_server")

GStreamerClient = networking.GStreamerClient
GStreamerServer = networking.GStreamerServer


class TestNetworkingCompatibility(unittest.TestCase):
    def test_client_exports_resolve_to_same_symbol(self) -> None:
        self.assertIs(gstreamer_client.GStreamerClient, GStreamerClient)

    def test_server_exports_resolve_to_same_symbol(self) -> None:
        self.assertIs(gstreamer_server.GStreamerServer, GStreamerServer)


if __name__ == "__main__":
    unittest.main()

