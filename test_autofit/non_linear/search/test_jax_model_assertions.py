"""
Every search finishes a fit of a JAX likelihood to a model with an assertion, and writes
its samples.

An assertion signals failure by raising, which is not possible on traced values.
``Fitness.call`` allows for that, but a search with traced code of its own has to as well:
``BlackJAXNUTS`` did not, and crashed after all of its sampling was done.
"""

import zipfile

import numpy as np
import pytest

import autofit as af
from autonerves import conf

from test_autofit.non_linear.search.conformance_roster import searches_under_test
from test_autofit.non_linear.search.test_conformance_backend import JaxMockAnalysis

pytestmark = pytest.mark.filterwarnings("ignore::FutureWarning")


class Analysis(JaxMockAnalysis):
    def log_likelihood_function(self, instance):
        log_likelihood = super().log_likelihood_function(instance.first)
        return log_likelihood - 0.5 * ((instance.second - 40.0) / 10.0) ** 2


@pytest.mark.parametrize(
    "entry", [pytest.param(entry, id=entry.name) for entry in searches_under_test()]
)
def test__fit_of_a_model_with_an_assertion_finishes(entry, monkeypatch):
    pytest.importorskip("jax")
    for module in entry.jax_modules:
        pytest.importorskip(module)

    monkeypatch.setenv("PYAUTO_TEST_MODE", "1")
    monkeypatch.setenv("PYAUTO_SKIP_VISUALIZATION", "1")
    monkeypatch.setitem(conf.instance["general"]["output"], "samples_to_csv", True)

    model = af.Collection(
        first=af.Model(af.ex.Gaussian),
        second=af.UniformPrior(lower_limit=0.0, upper_limit=100.0),
    )
    model.add_assertion(model.second > model.first.sigma)

    search = entry.resolve()(name="assertion")
    result = search.fit(model=model, analysis=Analysis())

    best = result.samples.max_log_likelihood()

    assert np.isfinite(result.log_likelihood)
    assert best.second > best.first.sigma

    with zipfile.ZipFile(search.paths._zip_path) as f:
        assert "files/samples.csv" in f.namelist()
