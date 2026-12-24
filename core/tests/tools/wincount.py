"""pytest plugin: counts the default (not engine) items as Windows would run them, on NTFS with ffmpeg found, and
collects nothing. From core/:

    PYTHONPATH=tests/tools python -m pytest -q -p no:cacheprovider -p wincount --co

It prints `WINCOUNT {...}` (passed, skipped, not collected on Windows, deselected), then the count of each reason,
which run_windows_tests.ps1's ExpectUnit and WINDOWS_TEST.md section 7 must agree with. Every way the tests skip on
Windows is listed here: a new fixture or test that skips there must be added, and an unknown skipif reason stops the
count. A skip decided in a test's body is seen only when it is listed below by node id: the others count as passed,
which holds while WINDOWS_TEST.md installs the voices extra."""
import collections
import signal

# Fixtures whose body skips when sys.platform == "win32", by the file that defines them (None: any file)
SKIP_FIXTURES = {"run": None,  # test_pipeline's, also imported by other files
                 "fake": "tests/test_supervisor.py",
                 "engines": "tests/test_cli.py",
                 "speakers": "tests/test_diarize.py",
                 "project": "tests/test_nemo.py",
                 "prebuilt": None}  # test_name's, also behind made, and imported by test_open
WIN_SKIPIF = {"no SIGHUP", "POSIX signals, and the fake's shebang", "stand-in engines are shell scripts",
              "PR_SET_PDEATHSIG is Linux's", "the Linux archive's links", "a file name that is not UTF-8",
              "a backslash is a separator there", "a read-only folder that root writes into",
              "the stand-in is started through its shebang", "Linux's out-of-memory killer"}
NOT_ON_WINDOWS_X64 = {"the layout checked is the 64-bit one"}


def pytest_collection_modifyitems(session, config, items):
    out, why = collections.Counter(), collections.Counter()
    for item in items:
        if item.get_closest_marker("engine"):
            out["deselected (engine)"] += 1
            continue
        params = item.callspec.params.values() if hasattr(item, "callspec") else ()
        # By the parameter, not the node id: from Python 3.11 on, pytest names a signal by its number, [1]
        if any(isinstance(v, signal.Signals) and v.name == "SIGHUP" for v in params):
            out["not collected on Windows"] += 1
            continue
        path = item.nodeid.split("::")[0]
        reason = None
        for name, where in SKIP_FIXTURES.items():
            if name in item.fixturenames and (where is None or where == path):
                fixturedefs = item._fixtureinfo.name2fixturedefs.get(name, ())
                defined = fixturedefs[-1].baseid if fixturedefs else ""
                if name == "project" and defined != "tests/test_nemo.py":
                    continue
                reason = reason or f"fixture {name}"
        for m in item.iter_markers("skipif"):
            r = m.kwargs.get("reason")
            if r in WIN_SKIPIF:
                reason = reason or r
            elif r not in NOT_ON_WINDOWS_X64:
                raise SystemExit(f"unknown skipif {r!r} on {item.nodeid}")
        # Skips in its body when the disk ignores case, as NTFS does
        if item.nodeid.startswith("tests/test_steps.py::test_subtitles_named_in_another_case") and \
                "another file" in item.nodeid:
            reason = reason or "in body: the disk ignores case"
        out["skipped" if reason else "passed"] += 1
        why[reason or "runs"] += 1
    print("\nWINCOUNT", dict(out))
    for k, v in sorted(why.items(), key=lambda kv: -kv[1]):
        print(f"  {v:4d}  {k}")
    items[:] = []
