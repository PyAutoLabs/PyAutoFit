"""`import autofit` does not load the heavy modules that only some features use."""

import subprocess
import sys


def test_import_does_not_load_the_export_tools_or_the_graph_spec():
    # A fresh process, because this one may have imported all of them already.
    script = (
        "import sys, autofit as af; "
        "names = ('autofit.export', 'autofit.graph_spec'); "
        "print([name for name in names if name in sys.modules]); "
        "af.export.index_hash, af.graph_spec.GraphSpec, af.GraphSpec, af.graph_spec_from; "
        "print(all(name in sys.modules for name in names))"
    )
    result = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout.split("\n")[:2] == ["[]", "True"]
