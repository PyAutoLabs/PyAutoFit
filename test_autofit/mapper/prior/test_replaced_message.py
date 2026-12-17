"""
A prior whose message has been replaced (``Prior.with_message``), as EP does when it
passes a cavity to a factor search, is distributed as that message on every path: the
unit-value transform and the log density, NumPy and JAX (PyAutoFit#1861).
"""

import numpy as np
import pytest
from scipy.integrate import cumulative_trapezoid

import autofit as af
from autofit.messages.normal import NormalMessage

jax = pytest.importorskip("jax")
jnp = pytest.importorskip("jax.numpy")

PRIORS = {
    af.UniformPrior: (0.5, 2.5),
    af.LogUniformPrior: (1e-2, 1e2),
    af.GaussianPrior: (1.0, 0.5),
    af.TruncatedGaussianPrior: (1.0, 0.5, 0.0, 2.0),
    af.LogGaussianPrior: (1.0, 0.5),
}
BOUNDED = [af.UniformPrior, af.LogUniformPrior]
TRANSFORMED = BOUNDED + [af.LogGaussianPrior]

UNITS = np.array([0.001, 0.16, 0.5, 0.84, 0.999])


@pytest.fixture(autouse=True)
def x64():
    previous = jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", True)
    yield
    jax.config.update("jax_enable_x64", previous)


def _prior(cls):
    return cls(*PRIORS[cls])


def _cavity(prior):
    """
    In the prior's own family, narrower than it and displaced from it.
    """
    displaced = prior.project(
        samples=np.array([prior.value_for(unit) for unit in (0.5, 0.6, 0.7)]),
        log_weight_list=np.zeros(3),
    )
    return prior.with_message(prior.message * displaced.message)


def _numpy_values(prior):
    return np.array([prior.value_for(unit) for unit in UNITS])


@pytest.mark.parametrize("cls", PRIORS)
def test_jax_value_for_follows_the_message(cls):
    prior = _prior(cls)
    cavity = _cavity(prior)
    assert not np.allclose(_numpy_values(cavity), _numpy_values(prior))

    def value_for(unit):
        return cavity.value_for(unit, xp=jnp)

    assert np.array(jax.vmap(jax.jit(value_for))(UNITS)) == pytest.approx(
        _numpy_values(cavity), rel=1e-8
    )


@pytest.mark.parametrize("cls", BOUNDED)
def test_jax_value_for_of_an_unmodified_prior_is_bitwise_unchanged(cls):
    lower, upper = PRIORS[cls]
    units = jnp.array(UNITS)
    expected = (
        lower + (upper - lower) * units
        if cls is af.UniformPrior
        else lower * (upper / lower) ** units
    )
    assert np.array_equal(_prior(cls).value_for(units, xp=jnp), expected)


def test_model_vector_from_unit_vector_agrees_between_backends():
    model = af.Collection(
        **{cls.__name__: _cavity(_prior(cls)) for cls in PRIORS},
        unmodified=af.UniformPrior(0.0, 3.0),
    )
    unit_vector = np.random.default_rng(1).uniform(size=model.prior_count)

    assert np.array(
        model.vector_from_unit_vector(jnp.array(unit_vector), xp=jnp), dtype=float
    ) == pytest.approx(model.vector_from_unit_vector(unit_vector), rel=1e-8)


@pytest.mark.parametrize("cls", PRIORS)
def test_density_matches_the_transform(cls):
    """
    The normalised density integrates to the cumulative probability that ``value_for``
    inverts, so the two describe one distribution, dropped constant included.
    """
    cavity = _cavity(_prior(cls))
    x = np.linspace(cavity.value_for(1e-7), cavity.value_for(1.0 - 1e-7), 40001)
    density = np.exp(
        np.array([cavity.log_prior_from_value(value) for value in x])
        + cavity.log_normalisation()
    )
    cumulative = cumulative_trapezoid(density, x, initial=0.0)

    assert np.interp(_numpy_values(cavity), x, cumulative) == pytest.approx(
        UNITS, abs=1e-5
    )


@pytest.mark.parametrize("cls", PRIORS)
def test_density_agrees_between_backends(cls):
    cavity = _cavity(_prior(cls))
    values = _numpy_values(cavity)

    def log_prior(value):
        return cavity.log_prior_from_value(value, xp=jnp)

    assert np.array(jax.vmap(jax.jit(log_prior))(values)) == pytest.approx(
        np.array([cavity.log_prior_from_value(value) for value in values]), abs=1e-7
    )
    assert float(cavity.log_normalisation(xp=jnp)) == pytest.approx(
        float(cavity.log_normalisation())
    )


@pytest.mark.parametrize("cls", BOUNDED)
def test_density_at_and_beyond_the_limits(cls):
    lower, upper = PRIORS[cls]
    cavity = _cavity(_prior(cls))
    outside = np.array([lower - 1.0, np.nextafter(lower, -np.inf), upper + 1.0])

    for value in outside:
        assert cavity.log_prior_from_value(value) == -np.inf
    assert np.all(
        np.array(cavity.log_prior_from_value(jnp.array(outside), xp=jnp)) == -np.inf
    )

    gradient = jax.grad(lambda value: cavity.log_prior_from_value(value, xp=jnp))
    for value in (lower, upper):
        assert np.isfinite(cavity.log_prior_from_value(value))
        assert np.isfinite(float(cavity.log_prior_from_value(value, xp=jnp)))
    for value in (lower, upper, *outside):
        assert np.isfinite(float(gradient(value)))


@pytest.mark.parametrize("cls", BOUNDED)
def test_density_of_an_unmodified_prior_is_unchanged(cls):
    prior = _prior(cls)
    values = _numpy_values(prior)
    expected = np.zeros(len(values)) if cls is af.UniformPrior else -np.log(values)

    assert np.array_equal(prior.log_prior_from_value(values), expected)
    assert np.array(
        prior.log_prior_from_value(jnp.array(values), xp=jnp)
    ) == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("cls", BOUNDED)
def test_untransformed_replacement_keeps_its_own_meaning(cls):
    """
    A bare Gaussian message is a Gaussian in the physical value, not in base space.
    """
    prior = _prior(cls).with_message(NormalMessage(1.5, 0.1))

    assert float(prior.value_for(0.84, xp=jnp)) == pytest.approx(prior.value_for(0.84))
    assert prior.log_prior_from_value(1.6) == pytest.approx(-0.5)
    assert float(prior.log_prior_from_value(1.6, xp=jnp)) == pytest.approx(-0.5)


@pytest.mark.parametrize("cls", TRANSFORMED)
def test_flattening_keeps_a_replaced_message(cls):
    prior = _prior(cls)
    cavity = _cavity(prior)

    children, aux_data = cavity.tree_flatten()
    rebuilt = cls.tree_unflatten(aux_data, children)

    assert rebuilt.id == cavity.id
    assert _numpy_values(rebuilt) == pytest.approx(_numpy_values(cavity))
    assert prior.tree_flatten()[1] == ()


def test_transform_without_a_jax_implementation_raises():
    from autofit.messages.composed_transform import TransformedMessage
    from autofit.messages.transform import logistic_transform

    message = TransformedMessage(NormalMessage(0.0, 1.0), logistic_transform)

    assert 0.0 < message.value_for(0.3) < 1.0
    with pytest.raises(NotImplementedError, match="JAX"):
        message.value_for(0.3, xp=jnp)
