import os
from random import random

import numpy as np
import pytest

import autofit as af
from autonerves import conf
from autofit.non_linear.initializer import AssertionCheck


class MockFitness:
    def __init__(self, figure_of_merit=0.0, change_figure_of_merit=True):
        self.figure_of_merit = figure_of_merit
        self.change_figure_of_merit = change_figure_of_merit

    def __call__(self, parameters):
        if self.change_figure_of_merit:
            return -random() * 10
        return self.figure_of_merit


@pytest.fixture
def model_and_samples():
    model = af.Model(af.m.MockClassx4)
    model.one = af.UniformPrior(lower_limit=0.099, upper_limit=0.101)
    model.two = af.UniformPrior(lower_limit=0.199, upper_limit=0.201)
    model.three = af.UniformPrior(lower_limit=0.299, upper_limit=0.301)
    model.four = af.UniformPrior(lower_limit=0.399, upper_limit=0.401)

    initializer = af.InitializerPrior()

    unit_parameter_lists, parameter_lists, _ = initializer.samples_from_model(
        total_points=2,
        model=model,
        fitness=MockFitness(),
        paths=af.DirectoryPaths(),
    )

    return unit_parameter_lists, parameter_lists

@pytest.mark.parametrize("index, param_index, lower, upper", [
    (0, 0, 0.0, 1.0),
    (1, 0, 0.0, 1.0),
    (0, 1, 0.0, 1.0),
    (1, 1, 0.0, 1.0),
    (0, 2, 0.0, 1.0),
    (1, 2, 0.0, 1.0),
    (0, 3, 0.0, 1.0),
    (1, 3, 0.0, 1.0),
])
def test_unit_parameter_lists(model_and_samples, index, param_index, lower, upper):
    unit_parameter_lists, _ = model_and_samples
    assert lower < unit_parameter_lists[index][param_index] < upper

@pytest.mark.parametrize("index, param_index, lower, upper", [
    (0, 0, 0.099, 0.101),
    (1, 0, 0.099, 0.101),
    (0, 1, 0.199, 0.201),
    (1, 1, 0.199, 0.201),
    (0, 2, 0.299, 0.301),
    (1, 2, 0.299, 0.301),
    (0, 3, 0.399, 0.401),
    (1, 3, 0.399, 0.401),
])
def test_parameter_lists(model_and_samples, index, param_index, lower, upper):
    _, parameter_lists = model_and_samples
    assert lower < parameter_lists[index][param_index] < upper


def test__priors__samples_from_model__raise_exception_if_all_likelihoods_identical():
    model = af.Model(af.m.MockClassx4)

    initializer = af.InitializerPrior()

    with pytest.raises(af.exc.InitializerException):
        initializer.samples_from_model(
            total_points=2,
            model=model,
            fitness=MockFitness(change_figure_of_merit=False),
            paths=af.DirectoryPaths(),
        )


def test__priors__samples_in_test_mode():
    os.environ["PYAUTO_TEST_MODE"] = "1"

    model = af.Model(af.m.MockClassx4)
    model.one = af.UniformPrior(lower_limit=0.099, upper_limit=0.101)
    model.two = af.UniformPrior(lower_limit=0.199, upper_limit=0.201)
    model.three = af.UniformPrior(lower_limit=0.299, upper_limit=0.301)
    model.four = af.UniformPrior(lower_limit=0.399, upper_limit=0.401)

    initializer = af.InitializerPrior()

    (
        unit_parameter_lists,
        parameter_lists,
        figure_of_merit_list,
    ) = initializer.samples_from_model(
        total_points=2,
        model=model,
        fitness=None,
        paths=af.DirectoryPaths(),
    )

    assert 0.0 < unit_parameter_lists[0][0] < 1.0
    assert 0.0 < unit_parameter_lists[1][0] < 1.0
    assert 0.0 < unit_parameter_lists[0][1] < 1.0
    assert 0.0 < unit_parameter_lists[1][1] < 1.0
    assert 0.0 < unit_parameter_lists[0][2] < 1.0
    assert 0.0 < unit_parameter_lists[1][2] < 1.0
    assert 0.0 < unit_parameter_lists[0][3] < 1.0
    assert 0.0 < unit_parameter_lists[1][3] < 1.0

    assert 0.099 < parameter_lists[0][0] < 0.101
    assert 0.099 < parameter_lists[1][0] < 0.101
    assert 0.199 < parameter_lists[0][1] < 0.201
    assert 0.199 < parameter_lists[1][1] < 0.201
    assert 0.299 < parameter_lists[0][2] < 0.301
    assert 0.299 < parameter_lists[1][2] < 0.301
    assert 0.399 < parameter_lists[0][3] < 0.401
    assert 0.399 < parameter_lists[1][3] < 0.401

    assert figure_of_merit_list == [-1.0e99, -1.0e100]

    os.environ["PYAUTO_TEST_MODE"] = "0"


def test__ball__samples_sample_centre_of_priors():
    model = af.Model(af.m.MockClassx4)
    model.one = af.UniformPrior(lower_limit=0.0, upper_limit=1.0)
    model.two = af.UniformPrior(lower_limit=0.0, upper_limit=2.0)
    model.three = af.UniformPrior(lower_limit=0.0, upper_limit=3.0)
    model.four = af.UniformPrior(lower_limit=0.0, upper_limit=4.0)

    initializer = af.InitializerBall(lower_limit=0.4999, upper_limit=0.5001)

    (
        unit_parameter_lists,
        parameter_lists,
        figure_of_merit_list,
    ) = initializer.samples_from_model(
        total_points=2,
        model=model,
        fitness=MockFitness(),
        paths=af.DirectoryPaths(),
    )

    assert 0.4999 < unit_parameter_lists[0][0] < 0.5001
    assert 0.4999 < unit_parameter_lists[1][0] < 0.5001
    assert 0.4999 < unit_parameter_lists[0][1] < 0.5001
    assert 0.4999 < unit_parameter_lists[1][1] < 0.5001
    assert 0.4999 < unit_parameter_lists[0][2] < 0.5001
    assert 0.4999 < unit_parameter_lists[1][2] < 0.5001
    assert 0.4999 < unit_parameter_lists[0][3] < 0.5001
    assert 0.4999 < unit_parameter_lists[1][3] < 0.5001

    assert 0.499 < parameter_lists[0][0] < 0.501
    assert 0.499 < parameter_lists[1][0] < 0.501
    assert 0.999 < parameter_lists[0][1] < 1.001
    assert 0.999 < parameter_lists[1][1] < 1.001
    assert 1.499 < parameter_lists[0][2] < 1.501
    assert 1.499 < parameter_lists[1][2] < 1.501
    assert 1.999 < parameter_lists[0][3] < 2.001
    assert 1.999 < parameter_lists[1][3] < 2.001

    initializer = af.InitializerBall(lower_limit=0.7999, upper_limit=0.8001)

    (
        unit_parameter_lists,
        parameter_lists,
        figure_of_merit_list,
    ) = initializer.samples_from_model(
        total_points=2,
        model=model,
        fitness=MockFitness(),
        paths=af.DirectoryPaths(),
    )

    assert 0.799 < parameter_lists[0][0] < 0.801
    assert 0.799 < parameter_lists[1][0] < 0.801
    assert 1.599 < parameter_lists[0][1] < 1.601
    assert 1.599 < parameter_lists[1][1] < 1.601
    assert 2.399 < parameter_lists[0][2] < 2.401
    assert 2.399 < parameter_lists[1][2] < 2.401
    assert 3.199 < parameter_lists[0][3] < 3.201
    assert 3.199 < parameter_lists[1][3] < 3.201


@pytest.mark.parametrize(
    "unit_value, physical_value",
    [
        (0.0, 0.0),
        (0.5, 0.5),
        (1.0, 1.0),
    ],
)
def test_invert_physical(unit_value, physical_value):
    prior = af.UniformPrior(
        lower_limit=0.0,
        upper_limit=1.0,
    )
    assert prior.unit_value_for(unit_value) == pytest.approx(physical_value)


@pytest.mark.parametrize(
    "unit_value, physical_value",
    [
        (1.0, 0.0),
        (2.0, 0.5),
        (3.0, 1.0),
    ],
)
def test_invert_physical_offset(unit_value, physical_value):
    prior = af.UniformPrior(
        lower_limit=1.0,
        upper_limit=3.0,
    )
    assert prior.unit_value_for(unit_value) == pytest.approx(physical_value)


@pytest.mark.parametrize(
    "unit_value, physical_value",
    [
        (-float("inf"), 0.0),
        (0.0, 0.5),
        (float("inf"), 1.0),
    ],
)
def test_invert_gaussian(unit_value, physical_value):
    prior = af.GaussianPrior(
        mean=0.0,
        sigma=3.0,
    )
    assert prior.unit_value_for(unit_value) == physical_value


@pytest.fixture(name="model")
def make_model():
    return af.Model(
        af.ex.Gaussian,
        centre=af.UniformPrior(1.0, 2.0),
        normalization=af.UniformPrior(2.0, 3.0),
        sigma=af.UniformPrior(-2.0, -1.0),
    )


def test_initializer_bounds(model):
    initializer = af.InitializerParamBounds(
        {
            model.centre: (1.0, 2.0),
            model.normalization: (2.0, 3.0),
            model.sigma: (-2.0, -1.0),
        }
    )

    parameter_list = initializer._generate_unit_parameter_list(model)
    assert len(parameter_list) == 3
    for parameter in parameter_list:
        assert 0.0 <= parameter <= 1.0


def test__initializer_bounds__info_from_model(model):

    initializer =  af.InitializerParamBounds(
        {
            model.centre: (1.0, 2.0),
            model.normalization: (2.0, 3.0),
            model.sigma: (-2.0, -1.0),
        }
    )

    info = initializer.info_from_model(model)

    assert "Total Free Parameters = 3" in info
    assert "centre: Start[(1.0, 2.0)]" in info


def test__initializer_start_point(model):
    initializer = af.InitializerParamStartPoints(
        {
            model.centre: 1.5,
            model.normalization: 2.5,
            model.sigma: -1.5,
        }
    )

    parameter_list = initializer._generate_unit_parameter_list(model)
    assert len(parameter_list) == 3
    for parameter in parameter_list:
        assert 0.0 <= parameter <= 1.0


def test__initializer_start_point__info_from_model(model):
    initializer = af.InitializerParamStartPoints(
        {
            model.centre: 1.5,
            model.normalization: 2.5,
            model.sigma: -1.5,
        }
    )
    info = initializer.info_from_model(model)

    assert "Total Free Parameters = 3" in info
    assert "centre: Start[1.5]" in info


def test_offset(model):
    initializer = af.InitializerParamBounds(
        {
            model.centre: (1.5, 2.0),
            model.normalization: (2.5, 3.0),
            model.sigma: (-1.5, -1.0),
        }
    )

    parameter_list = initializer._generate_unit_parameter_list(model)
    assert len(parameter_list) == 3
    for parameter in parameter_list:
        assert 0.5 <= parameter <= 1.0


def test_missing_parameter(model):
    initializer = af.InitializerParamBounds(
        {
            model.centre: (1.5, 2.0),
            model.normalization: (2.5, 3.0),
        },
        lower_limit=0.5,
        upper_limit=0.5,
    )
    parameter_list = initializer._generate_unit_parameter_list(model)

    assert len(parameter_list) == 3
    for parameter in parameter_list:
        assert 0.5 <= parameter <= 1.0

    assert 0.5 in parameter_list


class MockFitnessNonFloat:
    def __call__(self, parameters):
        import numpy as _np
        return _np.array(-1.5 - 0.01 * _np.random.rand())


def test__figure_of_metric__coerces_non_float_scalar_to_python_float():
    import json
    import numpy as _np

    model = af.Model(af.m.MockClassx4)
    model.one = af.UniformPrior(lower_limit=0.099, upper_limit=0.101)
    model.two = af.UniformPrior(lower_limit=0.199, upper_limit=0.201)
    model.three = af.UniformPrior(lower_limit=0.299, upper_limit=0.301)
    model.four = af.UniformPrior(lower_limit=0.399, upper_limit=0.401)

    initializer = af.InitializerPrior()

    _, _, figures_of_merit_list = initializer.samples_from_model(
        total_points=3,
        model=model,
        fitness=MockFitnessNonFloat(),
        paths=af.DirectoryPaths(),
        test_mode_samples=False,
    )

    for fom in figures_of_merit_list:
        assert type(fom) is float
        assert not isinstance(fom, _np.ndarray)

    json.dumps(figures_of_merit_list)


class TestRejectedDraws:
    """
    A search does not wait for ever, without a message, for a point that it can start at.
    """

    @staticmethod
    def draw(initializer, model, fitness, **kwargs):
        return initializer.samples_from_model(
            total_points=1,
            model=model,
            fitness=fitness,
            paths=af.DirectoryPaths(),
            **kwargs,
        )

    @pytest.mark.parametrize("figure_of_merit", [float("nan"), -1.0e99, None])
    def test__fixed_start_points_raise(self, figure_of_merit):
        model = af.Model(af.m.MockClassx2)
        calls = []

        def fitness(parameters):
            calls.append(parameters)
            if figure_of_merit is None:
                raise af.exc.FitException("rejected")
            return figure_of_merit

        initializer = af.InitializerParamStartPoints({model.one: 0.5, model.two: 0.5})

        with pytest.raises(af.exc.InvalidStartException, match="rejected"):
            self.draw(initializer, model, fitness)
        assert len(calls) == 100

        # Also what the old code raised, and what EP handles.
        assert issubclass(af.exc.InvalidStartException, af.exc.FitException)
        assert issubclass(af.exc.InvalidStartException, af.exc.InitializerException)

    def test__random_draws_go_on_with_a_warning(self, caplog):
        model = af.Model(af.m.MockClassx2)
        calls = []

        def fitness(parameters):
            calls.append(parameters)
            return 1.0 if len(calls) > 2500 else -1.0e99

        with caplog.at_level("WARNING"):
            _, parameter_lists, _ = self.draw(af.InitializerPrior(), model, fitness)

        assert len(calls) == 2501 and len(parameter_lists) == 1
        assert len([r for r in caplog.records if "all rejected" in r.message]) == 2


class TestUnmetAssertion:
    """
    A ball around the centres of the priors which an assertion excludes has no start point, so to
    draw from it would never end.
    """

    @staticmethod
    def make_model(upper_limit=10.0):
        model = af.Model(af.ex.Gaussian)
        model.centre = af.UniformPrior(lower_limit=0.0, upper_limit=100.0)
        model.normalization = af.UniformPrior(lower_limit=0.0, upper_limit=50.0)
        model.sigma = af.UniformPrior(lower_limit=0.0, upper_limit=upper_limit)
        return model

    @classmethod
    def draw(cls, initializer, model, total_points=4, max_draws=50_000):
        """
        Draw points, with the fitness of a fit on NumPy. To draw more than ``max_draws`` fails,
        as the code without a check never ended.
        """
        generate = initializer._generate_unit_parameter_list
        n_drawn = 0

        def count_and_generate(model):
            nonlocal n_drawn
            n_drawn += 1
            assert n_drawn <= max_draws, "the draws do not end"
            return generate(model)

        initializer._generate_unit_parameter_list = count_and_generate

        def fitness(parameters):
            model.instance_from_vector(vector=parameters)
            return -float(np.sum(parameters))

        _, parameter_lists, _ = initializer.samples_from_model(
            total_points=total_points,
            model=model,
            fitness=fitness,
            paths=af.DirectoryPaths(),
            rng=np.random.default_rng(1),
        )
        return parameter_lists, n_drawn

    @pytest.mark.parametrize(
        "make_initializer",
        [
            lambda model: af.Emcee().initializer,
            lambda model: af.InitializerParamBounds({model.sigma: (5.0, 6.0)}),
        ],
    )
    def test__raises_and_names_the_assertion(self, make_initializer):
        model = self.make_model()
        # Met by half of the points, so it is not the one to name.
        model.add_assertion(model.centre > 2.0 * model.normalization)
        model.add_assertion(model.sigma < 4.5)

        with pytest.raises(
            af.exc.InvalidStartException,
            match="the assertion on sigma is not met anywhere",
        ):
            self.draw(make_initializer(model), model)

    def test__raises_for_part_of_a_chained_assertion(self):
        model = self.make_model()
        model.add_assertion((2.0 < model.sigma) < 4.5)

        with pytest.raises(af.exc.InvalidStartException, match="sigma"):
            self.draw(af.Emcee().initializer, model)

    def test__raises_in_test_mode(self, monkeypatch):
        monkeypatch.setenv("PYAUTO_TEST_MODE", "1")
        model = self.make_model()
        model.add_assertion(model.sigma < 4.5, name="narrow")

        with pytest.raises(af.exc.InvalidStartException, match="'narrow'"):
            self.draw(af.Emcee().initializer, model)

    def test__a_ball_which_meets_the_assertion_starts(self):
        model = self.make_model(upper_limit=9.0)
        model.add_assertion(model.sigma < 4.5)

        parameter_lists, _ = self.draw(af.Emcee().initializer, model)

        assert len(parameter_lists) == 4
        assert all(parameters[2] < 4.5 for parameters in parameter_lists)

    def test__draws_from_the_whole_of_the_priors_start(self):
        model = self.make_model()
        model.add_assertion(model.sigma < 4.5)

        parameter_lists, _ = self.draw(af.InitializerPrior(), model)

        assert all(parameters[2] < 4.5 for parameters in parameter_lists)

    @staticmethod
    def is_impossible(initializer, model):
        check = initializer._rejected_draws(model=model).assertion_check
        return check.impossible_assertion() is not None

    def test__an_assertion_met_by_one_point_in_10_000_starts(self):
        model = self.make_model()
        model.add_assertion(model.sigma < 4.90002)

        parameter_lists, n_drawn = self.draw(
            af.Emcee().initializer, model, total_points=1, max_draws=200_000
        )

        assert n_drawn > 1_000
        assert parameter_lists[0][2] < 4.90002

    def test__an_assertion_met_by_few_points_is_not_impossible(self):
        """
        However few they are: each of these fits starts, after enough draws.
        """
        model = self.make_model()
        model.add_assertion(model.sigma < 4.9 + 1.0e-8)
        assert not self.is_impossible(af.Emcee().initializer, model)

        model = self.make_model()
        model.add_assertion(model.centre < 0.0002 * model.normalization)
        bounds = af.InitializerParamBounds({model.sigma: (1.0, 2.0)})
        assert not self.is_impossible(bounds, model)

        model = self.make_model()
        model.add_assertion(model.centre < 0.005)
        ball = af.InitializerBall(lower_limit=0.0, upper_limit=1.0)
        assert not self.is_impossible(ball, model)

        # Met in the middle of the ball, by one point in 100,000, and not at its ends.
        model = self.make_model()
        model.add_assertion(abs(model.sigma - 5.0) < 1.0e-6)
        assert not self.is_impossible(af.Emcee().initializer, model)

    def test__an_assertion_at_the_end_of_the_ball_is_impossible(self):
        model = self.make_model()
        model.add_assertion(model.sigma < 4.9)
        assert self.is_impossible(af.Emcee().initializer, model)

    @pytest.mark.parametrize(
        "prior",
        [
            af.UniformPrior(lower_limit=0.1, upper_limit=100.0),
            af.LogUniformPrior(lower_limit=0.1, upper_limit=100.0),
            af.GaussianPrior(mean=1.0, sigma=1.0),
            af.TruncatedGaussianPrior(
                mean=1.0, sigma=1.0, lower_limit=0.0, upper_limit=5.0
            ),
            af.LogGaussianPrior(mean=0.0, sigma=1.0),
        ],
        ids=lambda prior: type(prior).__name__,
    )
    @pytest.mark.parametrize("bounds", [(1.1, 1.15), (0.7, 2.3)])
    def test__an_assertion_which_touches_the_bounds_is_impossible(
        self, prior, bounds, monkeypatch
    ):
        """
        The rounding of a prior must not put a corner on the other side of the bound. An
        assertion which is met by one point in 10,000 or so is possible.
        """
        monkeypatch.setattr(AssertionCheck, "n_draws", 100_000)
        lower, upper = bounds
        initial = {prior: bounds}
        step = 1.0e-4 * (upper - lower)

        for assertion, is_impossible in (
            (prior < lower, True),
            (prior <= lower, True),
            (prior > upper, True),
            (prior >= upper, True),
            (prior < lower + step, False),
            (prior > upper - step, False),
        ):
            model = self.make_model()
            model.sigma = prior
            model.add_assertion(assertion)
            initializer = af.InitializerParamBounds(initial)
            assert self.is_impossible(initializer, model) is is_impossible, assertion

    def test__assertions_which_exclude_each_other_are_not_found(self):
        """
        Each is met by a part of the ball, so the draws go on with a warning.
        """
        model = self.make_model()
        model.add_assertion(model.sigma > 5.05)
        model.add_assertion(model.sigma < 4.95)
        assert not self.is_impossible(af.Emcee().initializer, model)

    def test__an_assertion_is_checked_for_every_prior(self):
        """
        Each has its centre at 1.0, and the edge of the ball is close to it.
        """
        for prior in (
            af.UniformPrior(lower_limit=0.0, upper_limit=2.0),
            af.LogUniformPrior(lower_limit=0.1, upper_limit=10.0),
            af.GaussianPrior(mean=1.0, sigma=1.0),
            af.TruncatedGaussianPrior(
                mean=1.0, sigma=1.0, lower_limit=0.0, upper_limit=2.0
            ),
            af.LogGaussianPrior(mean=0.0, sigma=1.0),
        ):
            for limit, is_impossible in ((0.5, True), (0.999, False)):
                model = self.make_model()
                model.sigma = prior
                model.add_assertion(model.sigma < limit)
                assert (
                    self.is_impossible(af.Emcee().initializer, model) is is_impossible
                ), (prior, limit)

    def test__exception_override_turns_the_check_off(self, monkeypatch):
        model = self.make_model()
        model.add_assertion(model.sigma < 4.5)

        monkeypatch.setitem(conf.instance["general"]["test"], "exception_override", True)

        assert not self.is_impossible(af.Emcee().initializer, model)

    def test__assertions_which_are_only_rarely_met_together_go_on(self):
        """
        Seven parameters in a given order: each assertion is met by half of the points of the
        ball, and all of them by one in 5,040.
        """
        model = af.Collection(
            [af.UniformPrior(lower_limit=0.0, upper_limit=1.0) for _ in range(7)]
        )
        priors = model.priors_ordered_by_id
        for lower, upper in zip(priors, priors[1:]):
            model.add_assertion(lower < upper)

        parameter_lists, n_drawn = self.draw(af.Emcee().initializer, model)

        assert n_drawn > 10_000
        assert all(list(p) == sorted(p) for p in parameter_lists)
