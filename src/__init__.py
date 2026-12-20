"""Deepfake detector + NIST AI RMF governance layer.

If a local `.deps/` folder exists (pure-Python extras installed with `pip install --target .deps`,
used on the team laptop where Windows blocks some freshly installed compiled packages),
put it on the import path. On a normal setup this folder does not exist and nothing happens.
"""
import sys
from pathlib import Path

_deps = Path(__file__).resolve().parents[1] / ".deps"
if _deps.is_dir() and str(_deps) not in sys.path:
    sys.path.append(str(_deps))
