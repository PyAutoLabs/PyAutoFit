"""
``register_model`` keeps one classification per class for the life of the
process, so models of the same class registered one after another (as in
chained searches) share it. These tests pin that the order in which they are
registered does not decide whether a sub-model is traced.

Every test builds a fresh ``Host`` class, because the registry is global.
"""
import pytest

import autofit as af

jax = pytest.importorskip("jax")

import jax.numpy as jnp
import numpy as np

from autofit.jax import register_model


class Component:
    def __init__(self, value=0.0):
        self.value = value


class Unregistered:
    """A constant whose class is never the ``cls`` of a registered model."""


@pytest.fixture(name="host_cls")
def make_host_cls():
    class Host:
        def __init__(self, scale=0.0, optional=None, redshift=0.5):
            self.scale = scale
            self.optional = optional
            self.redshift = redshift

    return Host


def _prior():
    return af.UniformPrior(lower_limit=0.0, upper_limit=1.0)


def _component():
    return af.Model(Component, value=_prior())


def _host(cls, optional=None, redshift=0.5):
    return af.Model(cls, scale=_prior(), optional=optional, redshift=redshift)


def _jitted_instance(model, value=0.3):
    return jax.jit(lambda vector: model.instance_from_vector(vector, xp=jnp))(
        jnp.full(model.prior_count, value)
    )


CONSTANTS = {
    "none": lambda: None,
    "fixed_component": lambda: Component(value=0.7),
    "unregistered": Unregistered,
}


@pytest.mark.parametrize("constant", CONSTANTS)
@pytest.mark.parametrize("constant_first", [True, False])
def test_sub_model_returned_from_jit_in_either_order(
    host_cls, constant, constant_first
):
    constant_model = _host(host_cls, optional=CONSTANTS[constant]())
    free_model = _host(host_cls, optional=_component())

    models = [constant_model, free_model]
    for model in models if constant_first else reversed(models):
        register_model(model)

    value = _jitted_instance(free_model).optional.value

    assert not isinstance(value, jax.core.Tracer)
    assert float(value) == pytest.approx(0.3)

    returned = _jitted_instance(constant_model).optional

    if constant == "none":
        assert returned is None
    elif constant == "fixed_component":
        assert float(returned.value) == pytest.approx(0.7)
    else:
        assert returned is constant_model.optional


@pytest.mark.parametrize("constant_first", [True, False])
def test_collection_sub_model_returned_from_jit_in_either_order(
    host_cls, constant_first
):
    free_model = _host(host_cls, optional=af.Collection(component=_component()))

    models = [_host(host_cls), free_model]
    for model in models if constant_first else reversed(models):
        register_model(model)

    value = _jitted_instance(free_model).optional.component.value

    assert not isinstance(value, jax.core.Tracer)
    assert float(value) == pytest.approx(0.3)


@pytest.mark.parametrize("constant_first", [True, False])
def test_optional_prior_after_none_is_returned_and_differentiated(
    host_cls, constant_first
):
    free_model = _host(host_cls, optional=_prior())

    models = [_host(host_cls), free_model]
    for model in models if constant_first else reversed(models):
        register_model(model)

    value = _jitted_instance(free_model).optional

    assert not isinstance(value, jax.core.Tracer)
    assert float(value) == pytest.approx(0.3)

    gradient = jax.grad(lambda instance: instance.optional**2)(
        free_model.instance_from_vector([0.3, 0.3])
    )

    assert float(gradient.optional) == pytest.approx(0.6)


@pytest.mark.parametrize("constant_first", [True, False])
def test_gradient_with_respect_to_instance_reaches_sub_model(host_cls, constant_first):
    free_model = _host(host_cls, optional=_component())

    models = [_host(host_cls), free_model]
    for model in models if constant_first else reversed(models):
        register_model(model)

    gradient = jax.grad(lambda instance: instance.optional.value**2)(
        free_model.instance_from_vector([0.3, 0.3])
    )

    assert float(gradient.optional.value) == pytest.approx(0.6)


def test_fixed_redshift_stays_static_after_a_model_frees_it(host_cls):
    """
    Plane bookkeeping sorts galaxies by redshift inside a trace, so a fixed
    redshift must stay a Python float when a later model has it free.
    """
    fixed_model = _host(host_cls, optional=_component())

    register_model(fixed_model)
    register_model(_host(host_cls, redshift=_prior()))

    instance = fixed_model.instance_from_vector([0.3, 0.3])

    @jax.jit
    def lowest_redshift_scale(instances):
        return min(instances, key=lambda host: host.redshift).scale

    assert float(lowest_redshift_scale([instance, instance])) == pytest.approx(0.3)
    assert type(_jitted_instance(fixed_model).redshift) is float


def test_later_registration_does_not_retrace_existing_function(host_cls):
    fixed_model = _host(host_cls)
    register_model(fixed_model)

    traces = []

    @jax.jit
    def scale(instance):
        traces.append(None)
        return instance.scale

    instance = fixed_model.instance_from_vector([0.3])
    scale(instance)

    register_model(_host(host_cls, optional=_component()))

    assert float(scale(instance)) == pytest.approx(0.3)
    assert len(traces) == 1


def _array():
    array = af.Array(shape=(2,))
    array[0] = _prior()
    array[1] = _prior()
    return array


@pytest.mark.parametrize(
    "make_sub_model, value",
    [
        (lambda: af.Model(int), 2),
        (_array, np.ones(2)),
        (lambda: _prior() + _prior(), 0.4),
    ],
    ids=["int", "array", "compound_prior"],
)
def test_sub_model_resolving_to_number_or_array_is_a_leaf(
    host_cls, make_sub_model, value
):
    register_model(_host(host_cls, optional=make_sub_model()))

    leaves = jax.tree_util.tree_leaves(host_cls(scale=0.3, optional=value))

    assert len(leaves) == 2
    assert leaves[0] == 0.3
    assert leaves[1] is value
