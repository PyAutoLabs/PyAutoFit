"""
The fits of sensitivity mapping and of expectation propagation (EP) are often the same but for
their data, and so is their identifier. Each must have a row of its own in a database.
"""

import shutil

import numpy as np
import pytest

from autonerves import conf

import autofit as af
from autofit import exc
from autofit.aggregator import Aggregator
from autofit.database.aggregator.scrape import _max_log_likelihood_of, _row_id_of
from autofit.non_linear.grid.sensitivity import Sensitivity

x = np.arange(20.0)


@pytest.fixture(autouse=True)
def write_everything(monkeypatch):
    monkeypatch.setenv("PYAUTO_SKIP_VISUALIZATION", "1")
    monkeypatch.setitem(conf.instance["general"]["output"], "samples_to_csv", True)
    monkeypatch.setitem(conf.instance["general"]["output"], "remove_files", False)


def _gaussian(normalization=3.0):
    """Not centred where the searches start, or all of their first samples can be alike."""
    return af.ex.Gaussian(centre=9.0, normalization=normalization, sigma=2.0)


def _model(centre=None):
    return af.Model(
        af.ex.Gaussian,
        centre=centre or af.UniformPrior(lower_limit=5.0, upper_limit=15.0),
        normalization=3.0,
        sigma=2.0,
    )


class Analysis(af.Analysis):
    def __init__(self, data):
        super().__init__(use_jax=False)
        self.data = data

    def log_likelihood_function(self, instance):
        model = instance.gaussian(x)
        if hasattr(instance, "perturb"):
            model = model + instance.perturb(x)
        return -0.5 * np.sum((self.data - model) ** 2)


class EPAnalysis(Analysis):
    def log_likelihood_function(self, instance):
        return -0.5 * np.sum((self.data - instance(x)) ** 2)


def _simulate(instance, simulate_path):
    return instance.gaussian(x) + instance.perturb(x)


def _fit(dataset, model, paths, instance=None):
    search = af.Drawer(paths=paths, total_draws=3)
    return search.fit(model=model, analysis=Analysis(dataset))


def _map(path_prefix, name="mapping", **kwargs):
    """Two cells, whose base fits only differ by their data."""
    instance = af.ModelInstance()
    instance.gaussian = _gaussian()
    Sensitivity(
        paths=af.DirectoryPaths(name=name, path_prefix=path_prefix, **kwargs),
        simulation_instance=instance,
        base_model=af.Collection(gaussian=_model()),
        perturb_model=af.Model(
            af.ex.Gaussian,
            centre=af.UniformPrior(lower_limit=0.0, upper_limit=20.0),
            normalization=1.0,
            sigma=1.0,
        ),
        simulate_cls=_simulate,
        base_fit_cls=_fit,
        perturb_fit_cls=_fit,
        number_of_steps=2,
        number_of_cores=1,
    ).run()


def _ep(path_prefix, name="ep", normalization=3.0, factor="factor_{}", **kwargs):
    """
    Two factors, whose fits only differ by their data and step. There are up to two steps,
    as it stops if it has converged.
    """
    centre = af.UniformPrior(lower_limit=5.0, upper_limit=15.0)
    factors = [
        af.AnalysisFactor(
            prior_model=_model(centre),
            analysis=EPAnalysis(_gaussian(i * normalization)(x)),
            name=factor.format(i),
        )
        for i in (1, 2)
    ]
    af.FactorGraphModel(*factors).optimise(
        af.DynestyStatic(name="ep", nlive=20, maxcall=60),
        paths=af.DirectoryPaths(name=name, path_prefix=path_prefix, **kwargs),
        max_steps=2,
    )


def _add(session, folder):
    af.Aggregator(session).add_directory(str(folder))


def _fits(session):
    return session.query(af.db.Fit).filter(af.db.Fit.is_grid_search.is_not(True)).all()


def _values(folder):
    """The best log likelihood of every output in a folder."""
    return sorted(item.max_log_likelihood for item in Aggregator.from_directory(folder))


def _assert_rows(session, folder):
    """There is a row for each output, and none has values of two."""
    rows = _fits(session)
    for row in rows:
        assert max(row.samples.log_likelihood_list) == row.max_log_likelihood
    assert sorted(row.max_log_likelihood for row in rows) == _values(folder)


def test__sensitivity_mapping(session, output_directory):
    _map("lens")
    outputs = list(Aggregator.from_directory(output_directory))
    assert len(outputs) == 4 and len({output.id for output in outputs}) < 4

    _add(session, output_directory)

    _assert_rows(session, output_directory)
    (mapping,) = session.query(af.db.Fit).filter(af.db.Fit.is_grid_search).all()
    assert len(set(mapping.children)) == 4


def test__expectation_propagation(session, output_directory):
    _ep("lens")
    outputs = list(Aggregator.from_directory(output_directory))
    assert len(outputs) > 2 and len({output.id for output in outputs}) == 1

    _add(session, output_directory)
    _assert_rows(session, output_directory)


def test__adding_the_same_run_again(session, output_directory, tmp_path, monkeypatch):
    """Also from inside of the run, and a copy or link with another name."""
    _ep("lens")
    _add(session, output_directory)

    (run,) = (output_directory / "lens" / "ep").iterdir()
    shutil.copytree(run, tmp_path / "copy" / "other")
    (tmp_path / "link").symlink_to(run)
    shutil.copytree(run / "factor_2", tmp_path / "part" / "factor_2")
    _add(session, output_directory)
    _add(session, run / "factor_1")
    for folder in ("copy", "link", "part"):
        _add(session, tmp_path / folder)
    monkeypatch.chdir(run)
    _add(session, ".")

    _assert_rows(session, output_directory)


@pytest.mark.parametrize("together", [True, False])
def test__runs_with_the_same_identifier_are_refused(
    session, output_directory, together
):
    _ep("lens_0")
    if not together:
        _add(session, output_directory)
    before = len(_fits(session))
    _ep("lens_1", normalization=1.5)

    with pytest.raises(exc.AggregatorException, match="unique_tag") as error:
        _add(session, output_directory if together else output_directory / "lens_1")

    assert "lens_1" in str(error.value)
    assert ("lens_0" if together else "in the database") in str(error.value)
    assert not (session.new or session.dirty)
    assert len(_fits(session)) == before


def test__names_of_factors_with_the_same_last_folder(session, output_directory):
    _ep("lens", factor="lens_{}/factor")
    _add(session, output_directory)
    _assert_rows(session, output_directory)


def test__copy_of_a_run_in_a_folder_with_its_name(session, output_directory, tmp_path):
    _ep("run", identifier="run")
    _add(session, output_directory)
    shutil.copytree(output_directory / "run" / "ep" / "run", tmp_path / "run")
    _add(session, tmp_path)
    _assert_rows(session, output_directory)


def test__copy_of_a_cell(session, output_directory, tmp_path):
    """Without the folder of the mapping, which is that of a grid search."""
    _map("lens")
    _add(session, output_directory)
    before = {row.id for row in _fits(session)}

    (base, *_) = output_directory.rglob("centre_5.0/[[]base]")
    shutil.copytree(base.parent, tmp_path / base.parent.name)
    _add(session, tmp_path)
    assert {row.id for row in _fits(session)} == before


def test__runs_with_unique_tags(session, output_directory):
    for i, normalization in enumerate((3.0, 1.5)):
        _ep(f"lens_{i}", normalization=normalization, unique_tag=f"lens_{i}")

    _add(session, output_directory)
    _assert_rows(session, output_directory)


def test__runs_without_a_samples_file(session, output_directory, monkeypatch):
    """The maximum log likelihood is that of the summary."""
    monkeypatch.setitem(conf.instance["output"], "samples", False)
    _ep("lens_0")
    assert not list(output_directory.rglob("samples.csv"))
    _add(session, output_directory)
    assert None not in [row.max_log_likelihood for row in _fits(session)]
    _add(session, output_directory)

    _ep("lens_1", normalization=1.5)
    with pytest.raises(exc.AggregatorException, match="unique_tag"):
        _add(session, output_directory)


@pytest.mark.parametrize("fit_first", [True, False])
def test__ordinary_fit_without_a_name(session, output_directory, fit_first):
    """It also records an empty name, but is not a fit of an earlier version."""
    _map("lens")
    if not fit_first:
        _add(session, output_directory / "lens")
    search = af.Drawer(name=None, path_prefix="main", total_draws=3)
    search.fit(
        model=af.Collection(gaussian=_model()), analysis=Analysis(_gaussian()(x))
    )
    _add(session, output_directory / "main")
    if fit_first:
        _add(session, output_directory / "lens")

    _assert_rows(session, output_directory)


def test__mappings_with_unique_tags(session, output_directory):
    for i in range(2):
        _map(f"lens_{i}", unique_tag=f"lens_{i}")

    _add(session, output_directory)
    _assert_rows(session, output_directory)


@pytest.mark.parametrize("samples", [True, False])
def test__run_which_was_not_finished(session, output_directory, monkeypatch, samples):
    """Its rows get the values of the finished fits, and none of the old ones."""
    monkeypatch.setitem(conf.instance["output"], "samples", samples)
    _ep("lens", normalization=1.5)
    _add(session, output_directory)
    before = {row.id: row.max_log_likelihood for row in _fits(session)}
    for row in _fits(session):
        row.is_complete = False
    session.commit()

    shutil.rmtree(output_directory / "lens")
    _ep("lens")
    _add(session, output_directory)
    session.expire_all()

    outputs = list(Aggregator.from_directory(output_directory))
    values = {_row_id_of(item): _max_log_likelihood_of(item) for item in outputs}
    assert len(values) == len(outputs)
    for row_id, value in values.items():
        row = session.get(af.db.Fit, row_id)
        assert row.is_complete
        assert row.max_log_likelihood == value != before.get(row_id)
        if samples:
            assert max(row.samples.log_likelihood_list) == value


@pytest.mark.parametrize("is_complete", [True, False])
def test__ordinary_fit_which_was_added_before(session, output_directory, is_complete):
    """It was made again, or continued. The row gets all of its values."""

    def fit(normalization):
        shutil.rmtree(output_directory / "main", ignore_errors=True)
        af.Drawer(name="main", total_draws=3).fit(
            model=af.Collection(gaussian=_model()),
            analysis=Analysis(_gaussian(normalization)(x)),
        )
        _add(session, output_directory)
        session.expire_all()
        (row,) = _fits(session)
        return row

    fit(30.0).is_complete = is_complete
    session.commit()

    assert fit(3.0).is_complete
    _assert_rows(session, output_directory)


def test__ordinary_fit_with_the_model_of_a_base_fit(session, output_directory):
    """It was refused, as it had the identifier of the base fits."""
    _map("lens")
    search = af.Drawer(name="main", total_draws=3)
    search.fit(
        model=af.Collection(gaussian=_model()), analysis=Analysis(_gaussian()(x))
    )

    _add(session, output_directory)
    _assert_rows(session, output_directory)


def test__database_of_an_earlier_version(session, output_directory):
    """All fits were in one row, which is not to be left beside the new ones."""
    _ep("lens")
    output = next(iter(Aggregator.from_directory(output_directory)))
    session.add(af.db.Fit(id=output.id, name="", parent_id=output.parent_identifier))
    session.commit()

    with pytest.raises(exc.AggregatorException, match="build it again"):
        _add(session, output_directory)
    assert len(_fits(session)) == 1
