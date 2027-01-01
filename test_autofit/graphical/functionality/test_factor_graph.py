import numpy as np
import pytest
from scipy.optimize import approx_fprime

from autofit import graphical as graph
from autofit.mapper.variable import Variable, Plate
from autofit.messages.normal import NormalMessage


def log_sigmoid(x):
    return -np.log1p(np.exp(-x))


def log_phi(x):
    return -(x**2) / 2 - 0.5 * np.log(2 * np.pi)


def plus_two(x):
    return x + 2


@pytest.fixture(name="x")
def make_x():
    return Variable("x")


@pytest.fixture(name="y")
def make_y():
    return Variable("y")


@pytest.fixture(name="sigmoid")
def make_sigmoid(x):
    return graph.Factor(log_sigmoid, x)


@pytest.fixture(name="vectorised_sigmoid")
def make_vectorised_sigmoid(x):
    return graph.Factor(log_sigmoid, x)


@pytest.fixture(name="phi")
def make_phi(x):
    return graph.Factor(log_phi, x)


@pytest.fixture(name="compound")
def make_compound(sigmoid, phi):
    return sigmoid * phi


@pytest.fixture(name="plus")
def make_plus(x, y):
    return graph.Factor(plus_two, x, factor_out=y)


@pytest.fixture(name="flat_compound")
def make_flat_compound(plus, y, sigmoid):
    phi = graph.Factor(log_phi, y)
    return phi * plus * sigmoid


def test_factor_jacobian():
    shape = 4, 3
    z_ = Variable("z", *(Plate() for _ in shape))
    likelihood = NormalMessage(
        np.random.randn(*shape), np.random.exponential(size=shape)
    )
    likelihood_factor = likelihood.as_factor(z_)

    values = {z_: likelihood.sample()}
    fval, jval = likelihood_factor.func_jacobian(values)
    grad = jval.grad()
    ngrad = approx_fprime(
        values[z_].ravel(), lambda x: likelihood.logpdf(x.reshape(*shape)).sum(), 1e-8
    ).reshape(*shape)
    assert np.allclose(ngrad, grad[z_])


def test_nested_factor():
    def func(a, b):
        a0 = a[0]
        c = a[1]["c"]
        return a0 * c * b

    a, b, c = graph.variables("a, b, c")

    f = func((1, {"c": 2}), 3)
    values = {a: 1.0, b: 3.0, c: 2.0}

    factor = graph.Factor(func, [a, {"c": c}], b)

    assert factor(values) == pytest.approx(f)

    fval, grad = factor.func_gradient(values)

    assert fval == pytest.approx(f)
    assert grad[a] == pytest.approx(6)
    assert grad[b] == pytest.approx(2)
    assert grad[c] == pytest.approx(3)


def test_nested_factor_jax():
    pytest.importorskip("jax")

    def func(a, b):
        a0 = a[0]
        c = a[1]["c"]
        return a0 * c * b

    a, b, c = graph.variables("a, b, c")

    f = func((1, {"c": 2}), 3)
    values = {a: 1.0, b: 3.0, c: 2.0}

    factor = graph.Factor(func, (a, {"c": c}), b, vjp=True)

    assert factor(values) == pytest.approx(f)

    fval, grad = factor.func_gradient(values)

    assert fval == pytest.approx(f)
    assert grad[a] == pytest.approx(6)
    assert grad[b] == pytest.approx(2)
    assert grad[c] == pytest.approx(3)


def test_vjp_gradient_is_that_of_the_numerical_default(x):
    pytest.importorskip("jax")

    def func(x):
        return (x**2).sum()

    values = {x: np.array([1.0, 2.0, 3.0])}

    fval, grad = graph.Factor(func, x, vjp=True).func_gradient(values)
    numerical_fval, numerical_grad = graph.Factor(func, x).func_gradient(values)

    assert fval == pytest.approx(numerical_fval)
    assert np.allclose(grad[x], numerical_grad[x], rtol=0, atol=1e-6)


def test_a_given_factor_vjp_is_used(x):
    def func(x):
        return (x**2).sum()

    def factor_vjp(x):
        return func(x), lambda cotangent: (2 * x * cotangent,)

    factor = graph.Factor(func, x, vjp=True, factor_vjp=factor_vjp)

    assert factor._factor_vjp is factor_vjp

    _, grad = factor.func_gradient({x: np.array([1.0, 2.0, 3.0])})

    assert np.allclose(grad[x], [2.0, 4.0, 6.0])


class TestFactorGraph:
    def test_names(self, sigmoid, phi, compound):
        assert sigmoid.name == "log_sigmoid"
        assert phi.name == "log_phi"
        # TODO: the below test was (log_sigmoid*log_phi).
        assert compound.name == "FactorGraph(Variable(x),)"

    def test_argument(self, x, sigmoid, phi, compound):
        values = {x: 5}
        assert sigmoid(values).log_value == -0.006715348489118068
        assert phi(values).log_value == -13.418938533204672
        assert compound(values).log_value == -13.42565388169379

    def test_deterministic_variable_value(self, flat_compound, x, y):
        value = flat_compound({x: 3})

        assert value.log_value == -13.467525884778414
        assert value.deterministic_values == {y: 5}

    @pytest.mark.parametrize("coefficient", [1, 2, 3, 4, 5])
    def test_jacobian(self, x, coefficient):
        factor = graph.Factor(lambda p: coefficient * p, x)

        assert factor.jacobian({x: 2}).grad()[x] == pytest.approx(coefficient)
