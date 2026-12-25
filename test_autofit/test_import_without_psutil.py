"""
psutil has no build for Pyodide (Python in the browser), where the HowTo tutorials can otherwise
run. It is used only for diagnostics, so its absence must neither stop ``import autofit`` nor a fit.
"""

import logging
import subprocess
import sys

from autofit.non_linear.search.updater import log_process_state


def test__autofit_imports_without_psutil():
    code = (
        "import sys; sys.modules['psutil'] = None; "
        "import autofit as af; af.DynestyStatic(); print('imported')"
    )

    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)

    assert result.returncode == 0, result.stderr
    assert "imported" in result.stdout


def test__log_process_state__does_nothing_without_psutil(monkeypatch, caplog):
    monkeypatch.setitem(sys.modules, "psutil", None)

    with caplog.at_level(logging.DEBUG, logger="autofit.non_linear.search.updater"):
        log_process_state()

    assert caplog.records == []


def test__log_process_state__still_counts_open_files_with_psutil(monkeypatch, caplog, tmp_path):
    import psutil

    path = tmp_path / "open.txt"
    current = psutil.Process()
    monkeypatch.setattr(psutil, "process_iter", lambda attrs=None: [current])

    with open(path, "w"):
        with caplog.at_level(logging.DEBUG, logger="autofit.non_linear.search.updater"):
            log_process_state()

    assert any(str(path) in record.getMessage() for record in caplog.records)
