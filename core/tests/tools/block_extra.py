"""pytest plugin: the tests as they run without the voices extra, in a venv that has it: numpy, onnxruntime and
kaldi_native_fbank cannot be imported while it is loaded. From core/:

    PYTHONPATH=tests/tools python -m pytest -q -p no:cacheprovider -p block_extra -m "not engine"

Loaded with -p, it is in place before conftest.py imports voiceprint. At the end it prints each skipped test with its
reason, and the modules of the extra imported during the run: none, unless the blocker missed one."""
import sys

BLOCKED = ("numpy", "onnxruntime", "kaldi_native_fbank")
already = sorted(m for m in sys.modules if m.split(".")[0] in BLOCKED)


class Blocker:
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in BLOCKED:
            raise ModuleNotFoundError(f"No module named {name!r} (blocked)", name=name)


sys.meta_path.insert(0, Blocker())
skipped = []


def pytest_runtest_logreport(report):
    if report.skipped:
        reason = report.longrepr[2] if isinstance(report.longrepr, tuple) else str(report.longrepr)
        skipped.append((report.nodeid, reason))


def pytest_terminal_summary(terminalreporter):
    w = terminalreporter.write_line
    if already:
        w(f"block_extra: imported BEFORE the blocker: {already}")
    w(f"block_extra: skipped {len(skipped)}")
    for nodeid, reason in sorted(skipped):
        w(f"  SKIP {nodeid}  ({reason})")
    imported = sorted(m for m in sys.modules if m.split(".")[0] in BLOCKED)
    w(f"block_extra: modules of the extra imported during the run: {imported or 'none'}")
