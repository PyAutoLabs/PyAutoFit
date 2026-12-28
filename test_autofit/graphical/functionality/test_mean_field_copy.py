"""
A deep copy of a mean field holds its messages, and shares none of them.
"""
from copy import deepcopy

import numpy as np

from autofit import graphical as graph
from autofit.messages.normal import NormalMessage


def test_deepcopy():
    x, y = graph.variables("x, y")
    mean_field = graph.MeanField(
        {x: NormalMessage(1.0, 2.0), y: NormalMessage(np.zeros(3), np.ones(3))},
        log_norm=3.0,
    )

    copied = deepcopy(mean_field)

    assert set(copied) == {x, y}
    assert copied.log_norm == 3.0
    assert copied[x].mean == 1.0 and copied[x].sigma == 2.0
    assert copied[y] is not mean_field[y]
    values = {x: 0.5, y: np.full(3, 0.2)}
    assert copied(values) == mean_field(values)

    copied[x] = NormalMessage(5.0, 1.0)
    assert mean_field[x].mean == 1.0


def test_deepcopy_of_an_approximation():
    x = graph.Variable("x")
    factor = NormalMessage(0.0, 1.0).as_factor(x, name="prior")
    approx = graph.EPMeanField.from_approx_dists(
        graph.FactorGraph([factor]), {x: NormalMessage(1.0, 2.0)}
    )

    copied = deepcopy(approx)

    assert copied.mean_field[x].mean == approx.mean_field[x].mean
    assert copied.log_evidence == approx.log_evidence
