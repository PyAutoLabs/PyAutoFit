"""
The validity test a model class declares with `__model_valid__`, applied by `Fitness` on JAX.

On NumPy the constructor of such a class raises a `FitException` for the same parameters. The points that the
two backends reject must be the same.
"""

import pickle

import numpy as np
import pytest

import autofit as af
from autofit.mapper.prior_model.constraint import MODEL_VALIDITY
from autofit.non_linear.fitness import Fitness
from autofit.non_linear.search.preflight import ExecutionSettings

jax = pytest.importorskip("jax")
jnp = pytest.importorskip("jax.numpy")

RESAMPLE = -1.0e99


class Disk:
    """
    Two parameters inside the unit disk, which raises for concrete values only.
    """

    def __init__(self, x=0.0, y=0.0):
        if isinstance(x, (float, int)) and not x * x + y * y < 1.0:
            raise af.exc.FitException("outside the disk")
        self.x = x
        self.y = y

    def __model_valid__(self, xp=np):
        return xp.minimum(self.x * self.x, 1.0) + xp.minimum(self.y * self.y, 1.0) < 1.0


class Plain:
    def __init__(self, x=0.0, y=0.0):
        self.x = x
        self.y = y


class Analysis(af.Analysis):
    def log_likelihood_function(self, instance):
        # The best points are outside the disk.
        return 10.0 * (instance.one.x + instance.one.y + instance.two.x)


def _component(cls):
    return af.Model(
        cls,
        x=af.UniformPrior(lower_limit=-1.0, upper_limit=1.0),
        y=af.UniformPrior(lower_limit=-1.0, upper_limit=1.0),
    )


def _model(cls=Disk):
    return af.Collection(one=_component(cls), two=_component(cls))


def _fitness(model, use_jax=True, **kwargs):
    kwargs.setdefault("resample_figure_of_merit", RESAMPLE)
    return Fitness(model=model, analysis=Analysis(use_jax=use_jax), **kwargs)


def _vectors(total=500):
    return np.random.default_rng(1).uniform(-1.0, 1.0, (total, 4))


@pytest.mark.parametrize("convert_to_chi_squared", [False, True])
@pytest.mark.parametrize("fom_is_log_likelihood", [False, True])
def test__jax_rejects_the_points_that_numpy_rejects(
    fom_is_log_likelihood, convert_to_chi_squared
):
    model = _model()
    kwargs = dict(
        fom_is_log_likelihood=fom_is_log_likelihood,
        convert_to_chi_squared=convert_to_chi_squared,
    )

    vectors = _vectors()
    vectors[0] = [np.nan, 0.0, 0.0, 0.0]
    vectors[1] = [0.6, 0.8, 0.0, 0.0]
    vectors[2] = [0.0, 0.0, 0.0, 1.0]

    numpy = _fitness(model, use_jax=False, **kwargs)
    expected = np.array([float(numpy.call(list(vector))) for vector in vectors])

    is_rejected = expected == RESAMPLE
    assert 100 < is_rejected.sum() < 400
    assert is_rejected[:3].all()

    batched = _fitness(model, batched=True, **kwargs)._call(vectors)
    np.testing.assert_array_equal(np.asarray(batched) == RESAMPLE, is_rejected)
    np.testing.assert_allclose(batched, expected, rtol=1e-5)

    scalar = _fitness(model, **kwargs)
    for vector, value in zip(vectors[:20], expected):
        assert float(scalar._call(vector)) == pytest.approx(value, rel=1e-5)


def test__validity_and_assertion_both_reject():
    model = _model()
    model.add_assertion(model.one.x > model.two.x)

    fitness = _fitness(model, batched=True)

    values = fitness._call(
        np.array(
            [
                [0.5, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.5, 0.0],
                [0.9, 0.9, 0.0, 0.0],
                [0.9, 0.0, 0.0, 0.0],
            ]
        )
    )

    assert (np.asarray(values) == RESAMPLE).tolist() == [False, True, True, False]


def test__model_that_declares_nothing__same_computation():
    model = _model(Plain)
    vector = np.zeros(4)

    fitness = _fitness(model)
    assert fitness._traced_validity_models == []

    def jaxpr_of(**kwargs):
        return str(jax.make_jaxpr(_fitness(model, **kwargs).call)(vector))

    assert jaxpr_of() == jaxpr_of(reject_invalid_models=False)

    # and the test is in the computation of a model that has one
    model = _model(Disk)
    assert jaxpr_of() != jaxpr_of(reject_invalid_models=False)


def test__component_in_the_model_twice_is_tested_once():
    disk = _component(Disk)
    model = af.Collection(one=disk, two=disk, three=_component(Plain))

    assert model.models_with_validity() == [disk]
    assert disk.models_with_validity() == [disk]


def test__nested_component():
    class Outer:
        def __init__(self, disk):
            self.disk = disk

    model = af.Collection(outer=af.Model(Outer, disk=_component(Disk)))

    assert bool(model.is_valid_from_vector([0.5, 0.5], xp=jnp))
    assert not bool(model.is_valid_from_vector(jnp.array([0.9, 0.9]), xp=jnp))


def test__declaration_must_be_callable():
    class Malformed:
        def __init__(self, x=0.0):
            self.x = x

    setattr(Malformed, MODEL_VALIDITY, True)

    with pytest.raises(AssertionError):
        af.Model(Malformed)


def test__pickled_fitness_still_rejects():
    fitness = pickle.loads(pickle.dumps(_fitness(_model())))

    assert float(fitness([0.9, 0.9, 0.0, 0.0])) == RESAMPLE


@pytest.mark.parametrize(
    "search_cls, rejects",
    [
        (af.Nautilus, True),
        (af.DynestyStatic, True),
        (af.Emcee, True),
        (af.Zeus, True),
        (af.NSS, True),
        (af.BFGS, False),
        (af.LBFGS, False),
        (af.MultiStartAdam, False),
        (af.BlackJAXNUTS, True),
        (af.SMC, True),
    ],
)
def test__minimizers_that_follow_the_gradient_do_not_apply_it(search_cls, rejects):
    # They keep their points valid themselves (`search/test_valid_models.py`).
    search = search_cls()
    fitness = search.make_fitness(analysis=Analysis(use_jax=True), model=_model())

    assert fitness.reject_invalid_models is rejects
    assert fitness._apply_validity_traced is rejects


def test__nautilus_samples_no_invalid_point():
    pytest.importorskip("nautilus")

    # One network for each bound, as training them takes nearly all of the time.
    search = af.Nautilus(n_live=50, n_batch=20, n_like_max=400, n_networks=1, seed=1)
    result = search.fit(model=_model(), analysis=Analysis(use_jax=True))

    x, y, z, w = np.array(result.samples.parameter_lists).T
    is_valid = (x**2 + y**2 < 1.0) & (z**2 + w**2 < 1.0)

    weights = np.array([sample.weight for sample in result.samples.sample_list])
    assert weights[~is_valid].sum() == 0.0
    assert weights[is_valid].sum() > 0.0

    # The best point can be made into an instance.
    assert isinstance(result.instance.one, Disk)


@pytest.mark.parametrize("use_jax", [True, False])
def test_resume_of_a_fit_whose_best_model_is_invalid_says_so(
    tmp_path, monkeypatch, use_jax
):
    """
    Results which were made before invalid models were rejected cannot be resumed, and the error says why.
    """
    from autonerves import conf
    from autofit.non_linear.samples.sample import Sample
    from autofit.non_linear.samples.summary import SamplesSummary

    monkeypatch.setitem(
        conf.instance["general"]["test"], "check_likelihood_function", True
    )

    model = _model()

    def resume(name, vector, log_likelihood):
        paths = af.DirectoryPaths(name=name, path_prefix=str(tmp_path))
        paths.model = model
        sample = Sample.from_lists(
            model=model,
            parameter_lists=[vector],
            log_likelihood_list=[log_likelihood],
            log_prior_list=[0.0],
            weight_list=[1.0],
        )[0]
        paths.save_samples_summary(
            samples_summary=SamplesSummary(
                max_log_likelihood_sample=sample, model=model
            )
        )
        return _fitness(model, use_jax=use_jax, paths=paths)

    with pytest.raises(af.exc.SearchException, match="unique_tag"):
        resume("invalid", [0.9, 0.9, 0.1, 0.1], 19.0)

    # A valid model whose likelihood changed keeps the ordinary message.
    with pytest.raises(af.exc.SearchException, match="different") as error:
        resume("changed", [0.1, 0.1, 0.1, 0.1], 19.0)
    assert "unique_tag" not in str(error.value)

    resume("valid", [0.1, 0.1, 0.1, 0.1], 3.0)
