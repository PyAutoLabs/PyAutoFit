"""Each deprecated name still works, warns, and agrees with what its warning suggests."""
from types import SimpleNamespace

import numpy as np
import pytest

import autofit as af
from autofit.graphical.utils import FlattenArrays
from autofit.mapper.operator import (
    CholeskyOperator,
    DiagonalMatrix,
    MatrixOperator,
    QROperator,
)
from autofit.mapper.variable import Plate, Variable, broadcast_plates
from autofit.mapper.variable_operator import (
    RectVariableOperator,
    VariableFullOperator,
    VariableOperator,
)

M = np.array([[2.0, 0.5], [0.5, 1.0]])
v = Variable("v")


def warns(name):
    return pytest.warns(FutureWarning, match=rf"^{name} is deprecated")


def dense(operator):
    out = operator.to_full().operator.to_dense()
    return np.asarray(out)


@pytest.fixture(name="model")
def make_model():
    return af.Collection(gaussian=af.Model(af.ex.Gaussian))


@pytest.mark.parametrize(
    "name, value",
    [
        ("paths_formatted", lambda model: model.paths),
        ("component_number", lambda model: model.id),
        (
            "prior_prior_model_dict",
            lambda model: {prior: model for prior in model.priors},
        ),
    ],
)
def test_model_properties(model, name, value):
    with warns(name) as record:
        found = getattr(model, name)
    assert found == value(model)
    assert record[0].filename == __file__


def test_model_mapper_prior_dict():
    model = af.ModelMapper(gaussian=af.Model(af.ex.Gaussian))
    with warns("prior_prior_model_dict"):
        assert set(model.prior_prior_model_dict) == set(model.priors)


def test_model_paths(model):
    with warns("path_for_object"):
        assert model.path_for_object(model.gaussian) == ("gaussian",)
    prior = af.UniformPrior()
    with warns("set_item_at_path"):
        model.set_item_at_path(("gaussian", "centre"), prior)
    assert model.gaussian.centre is prior


def test_model_values(model):
    with warns("random_unit_vector_within_limits"):
        vector = model.random_unit_vector_within_limits(0.2, 0.3)
    assert len(vector) == model.prior_count and all(0.2 <= x <= 0.3 for x in vector)

    instance = model.instance_from_unit_vector([0.5] * model.prior_count)
    with warns("copy_with_fixed_priors"):
        assert model.copy_with_fixed_priors(instance).prior_count == 0


def test_matrix_operators():
    operator = MatrixOperator.from_dense(M)
    with warns("MatrixOperator.from_operator"):
        assert (MatrixOperator.from_operator(operator).to_dense() == M).all()
    with warns("MatrixOperator.to_diagonal"):
        diagonal = operator.to_diagonal()
    assert (diagonal.to_dense() == DiagonalMatrix(operator.diagonal()).to_dense()).all()
    with warns("QROperator"):
        assert QROperator.from_dense(M).to_dense() == pytest.approx(M)
    with warns("LinearOperator.transform_bounds"):
        bounds = DiagonalMatrix(np.array([3, 2])).transform_bounds([(1, 2), (1, 2)])
    assert bounds == [(3, 6), (2, 4)]


@pytest.mark.parametrize(
    "name, argument, instead",
    [
        ("from_scales", M[0], lambda: VariableOperator.from_diagonal({v: M[0]})),
        (
            "from_covariances",
            M,
            lambda: VariableOperator({v: CholeskyOperator.from_dense(M).inv()}),
        ),
        (
            "from_pos_definite",
            M,
            lambda: VariableOperator({v: CholeskyOperator.from_dense(M)}),
        ),
    ],
)
def test_variable_operator_builders(name, argument, instead):
    x = {v: np.array([1.0, 2.0])}
    with warns(f"VariableOperator.{name}"):
        operator = getattr(VariableOperator, name)({v: argument})
    assert (operator * x)[v] == pytest.approx((instead() * x)[v])


def test_variable_full_operators():
    blocks = VariableOperator.from_dense({v: M})
    with warns("VariableFullOperator.from_blocks"):
        full = VariableFullOperator.from_blocks({v: M})
    assert dense(full) == pytest.approx(dense(blocks))

    for operator in (blocks, full):
        with warns(f"{type(operator).__name__}.to_diagonal"):
            diagonal = operator.to_diagonal()
        instead = type(operator).from_diagonal(operator.diagonal())
        assert dense(diagonal) == pytest.approx(dense(instead))

    result = SimpleNamespace(
        param_shapes=FlattenArrays({v: (2,)}), result=SimpleNamespace(hess_inv=M)
    )
    with warns("VariableFullOperator.from_optresult"):
        assert dense(VariableFullOperator.from_optresult(result)) == pytest.approx(M)


def test_broadcast_plates():
    a, b = Plate("a"), Plate("b")
    with warns("broadcast_plates"):
        value = broadcast_plates(np.ones((2, 3)), (a, b), (a,))
    assert value.tolist() == [3.0, 3.0]


def test_a_rectangular_operator_refuses_an_update():
    operator = RectVariableOperator.from_dense({v: {v: M}})
    with pytest.raises(NotImplementedError):
        operator.update(({v: M[0]}, {v: M[0]}))
