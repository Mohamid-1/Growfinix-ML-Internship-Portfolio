"""Test configuration: isolate all artifacts/DB in a temp directory.

The env vars must be set BEFORE any `app.*` module is imported, because
`settings` is instantiated at import time. conftest.py is imported by pytest
before test modules, so this happens first.
"""
import os
import tempfile

_TMP = tempfile.mkdtemp(prefix="fintrust_test_")
os.environ["FINTRUST_ARTIFACTS_DIR"] = _TMP
os.environ["FINTRUST_DATA_DIR"] = os.path.join(_TMP, "data")
for _sub in ("models", "reports", "plots", "optuna", "logs"):
    os.makedirs(os.path.join(_TMP, _sub), exist_ok=True)
