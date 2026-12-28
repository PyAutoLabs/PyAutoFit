"""
The hash of a factor is cached (PyAutoFit#1823): it is linear in the number of
variables, and every factor-keyed dictionary of an EP run asks for it.
"""
import copy
import os
import pickle
import random
import subprocess
import sys

import pytest

import autofit as af
from autofit import graphical as graph
from autofit.graphical.declarative.factor.prior import PriorFactor
from autofit.graphical.factor_graphs.factor import Factor
from autofit.messages.normal import NormalMessage


def total(x, y):
    return x + y


class CountingFactor(Factor):
    """Counts how often its unique representation is built."""

    n_representations = 0

    @property
    def _unique_representation(self):
        self.n_representations += 1
        return super()._unique_representation


class Analysis(af.Analysis):
    def log_likelihood_function(self, instance):
        return -((instance.centre - 1.0) ** 2)


def make_analysis_factor():
    return graph.AnalysisFactor(
        af.Model(af.ex.Gaussian, normalization=1.0, sigma=1.0), analysis=Analysis()
    )


@pytest.fixture(name="factor")
def make_factor():
    x, y = graph.variables("x, y")
    return CountingFactor(total, x, y)


def expected_hash(factor):
    return hash(factor._unique_representation)


def test_the_representation_is_hashed_once(factor):
    assert len({hash(factor) for _ in range(5)}) == 1
    assert factor.n_representations == 1
    assert hash(factor) == expected_hash(factor)


def test_kwargs_setter_invalidates(factor):
    before = hash(factor)
    z = graph.Variable("z")
    factor.kwargs = {"x": factor.args[0], "y": z}

    assert hash(factor) == expected_hash(factor) != before
    assert z in factor.variables


def test_set_factor_invalidates(factor):
    before = hash(factor)
    factor._set_factor(lambda x, y: x - y)
    assert hash(factor) == expected_hash(factor) != before


def test_factor_out_setter_invalidates(factor):
    before = hash(factor)
    z = graph.Variable("z")
    factor.factor_out = z

    assert hash(factor) == expected_hash(factor) != before
    assert factor.deterministic_variables == {z}


@pytest.mark.parametrize(
    "make",
    [
        lambda: Factor(total, *graph.variables("x, y")),
        lambda: NormalMessage(0.0, 1.0).as_factor(graph.Variable("x")),
        lambda: PriorFactor(af.GaussianPrior(mean=0.0, sigma=1.0)),
        make_analysis_factor,
        lambda: graph.MeanField({graph.Variable("x"): NormalMessage(0.0, 1.0)}),
        lambda: graph.FactorGraph([Factor(total, *graph.variables("x, y"))]),
    ],
)
def test_copies_do_not_carry_the_hash(make):
    """
    String hashes differ between processes and a deep copy may wrap another
    function, so neither a pickle nor a copy may carry the cached value.
    """
    factor = make()
    hash(factor)
    assert "_hash" in factor.__dict__
    assert "_hash" not in factor.__getstate__()

    copies = [copy.deepcopy(factor)]
    if not isinstance(factor, graph.MeanField):
        copies.append(pickle.loads(pickle.dumps(factor)))
    for copied in copies:
        assert "_hash" not in copied.__dict__
        assert hash(copied) == expected_hash(copied)


def test_pickle_is_found_in_a_dictionary_in_another_process(tmp_path):
    x, y = graph.variables("x, y")
    factor = Factor(max, x, y, arg_names=["a", "b"], name="max")
    path = tmp_path / "factor.pickle"
    path.write_bytes(pickle.dumps((hash(factor), {factor: 1}, factor)))

    script = (
        "import pickle, sys\n"
        "old, d, f = pickle.load(open(sys.argv[1], 'rb'))\n"
        "assert hash(f) == hash(f._unique_representation) != old\n"
        "assert d[f] == 1\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", script, str(path)],
        env={**os.environ, "PYTHONHASHSEED": "12345"},
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr


def test_rebuilt_prior_factors_still_match():
    """
    ``.graph`` builds new ``PriorFactor`` objects each time; they are equal and
    hash alike, which is how an optimiser finds the messages of its factors.
    """
    model = graph.FactorGraphModel(make_analysis_factor(), include_prior_factors=True)
    first, second = model.graph, model.graph

    for a, b in zip(first.factors, second.factors):
        assert a == b and hash(a) == hash(b)
    assert any(a is not b for a, b in zip(first.factors, second.factors))


@pytest.mark.parametrize("seed", range(20))
def test_argument_names_stay_unique_as_before(seed):
    """The names are those of the search through a list that the set replaced."""
    rng = random.Random(seed)
    names = [rng.choice("ab") + "_" * rng.randrange(4) for _ in range(12)]
    given = ["a", "b_"][: rng.randrange(3)]
    expected = list(given)
    for name in names[len(given) :]:
        while name in expected:
            name += "_"
        expected.append(name)

    factor = Factor(
        lambda *args: 0.0,
        *(graph.Variable(name) for name in names),
        name="f",
        arg_names=list(given),
    )
    assert list(factor.arg_names) == expected
