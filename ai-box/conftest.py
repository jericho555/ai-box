"""Root conftest.py — makes ai-box/ a source root for both pytest and PyCharm.

Adding the project root to sys.path here (instead of inside individual test
files) ensures that PyCharm's static analyser and the pytest runner both
resolve ``cloud.*``, ``cameras.*``, ``core.*`` etc. without any per-file
path hacks.  pytest 7+ also picks this up via ``pythonpath = .`` in pytest.ini.
"""
from __future__ import annotations

import sys
from pathlib import Path

# Ensure the ai-box/ directory is on sys.path so all first-party packages
# (cloud, cameras, core, edge, …) are importable without manual sys.path calls.
_root = Path(__file__).resolve().parent
if str(_root) not in sys.path:
    sys.path.insert(0, str(_root))

