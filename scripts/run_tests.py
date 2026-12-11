"""Fallback test runner (works without pytest):  python scripts/run_tests.py"""
import importlib, pathlib, sys, traceback
root = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "src")); sys.path.insert(0, str(root / "tests"))
fails = n = 0
for f in sorted((root / "tests").glob("test_*.py")):
    mod = importlib.import_module(f.stem)
    for name in dir(mod):
        if name.startswith("test_") and callable(getattr(mod, name)):
            n += 1
            try:
                getattr(mod, name)(); print("PASS", f.stem, name)
            except Exception:
                fails += 1; print("FAIL", f.stem, name); traceback.print_exc()
print(f"\n{n - fails}/{n} passed"); sys.exit(1 if fails else 0)
