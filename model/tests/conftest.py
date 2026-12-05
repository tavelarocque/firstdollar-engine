"""Pytest setup: the "demo" marker for the demo safety net.

Demo tests compare the demo runs against saved snapshots (see test_demo.py).
They run only when selected with ``-m demo``, so a deliberate model change
does not fail the ordinary suite. The command is printed at the end of every
test run.
"""

from __future__ import annotations

DEMO_COMMAND = ".venv/bin/python -m pytest model/tests -m demo -q"
UPDATE_COMMAND = DEMO_COMMAND + " --update-demo"


def pytest_addoption(parser) -> None:
    parser.addoption(
        "--update-demo",
        action="store_true",
        default=False,
        help="Rewrite the demo snapshots from the current engine instead of comparing.",
    )


def pytest_configure(config) -> None:
    config.addinivalue_line("markers", "demo: demo safety net, run with -m demo")


def _demo_selected(config) -> bool:
    return "demo" in (config.option.markexpr or "") and "not demo" not in config.option.markexpr


def pytest_collection_modifyitems(config, items) -> None:
    if _demo_selected(config):
        return
    kept = [item for item in items if "demo" not in item.keywords]
    dropped = [item for item in items if "demo" in item.keywords]
    if dropped:
        config.hook.pytest_deselected(items=dropped)
        items[:] = kept


def pytest_terminal_summary(terminalreporter, exitstatus, config) -> None:
    terminalreporter.write_sep("-", "demo safety net")
    if _demo_selected(config):
        terminalreporter.write_line("Snapshots updated." if config.getoption("--update-demo") else "Demo runs checked.")
        terminalreporter.write_line("Rerun:           " + DEMO_COMMAND)
        terminalreporter.write_line("Accept changes:  " + UPDATE_COMMAND)
    else:
        terminalreporter.write_line("Check the demo runs against their snapshots: " + DEMO_COMMAND)
