"""Compatibility alias. The implementation lives in ccx_engine.capacity.deterministic (Streamlit-free engine)."""
import importlib
import sys

sys.modules[__name__] = importlib.import_module("ccx_engine.capacity.deterministic")
