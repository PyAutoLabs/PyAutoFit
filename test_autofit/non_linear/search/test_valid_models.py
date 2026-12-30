"""
The searches which use a gradient do not finish at a model that its class declares invalid.

The likelihood of the toy model rises towards the edge of a disk and is flat beyond it, as that of an elliptical
profile is in its `ell_comps`, so nothing in the likelihood brings a search back.
"""

import copy
import pickle
from typing import Tuple

import numpy as np
import pytest

import autofit as af
from autofit.mapper.identifier import Identifier
from autofit.mapper.prior.tuple_prior import TuplePrior
from autofit.non_linear.search.mle.bfgs.penalty import BallPenalty

RADIUS = 0.999


class Disk:
    """
    A pair of parameters inside the unit disk, which raises for concrete values only.
    """

    __model_ball_constraints__ = ((("pair",), RADIUS),)

    def __init__(self, pair: Tuple[float, float] = (0.0, 0.0), other: float = 0.0):
        if isinstance(pair[0], (float, int)) and not np.hypot(*pair) < 1.0:
            raise af.exc.FitException("outside the disk")
        self.pair = pair
        self.other = other

    def __model_valid__(self, xp=np):
        x, y = self.pair
        return xp.minimum(x * x, 1.0) + xp.minimum(y * y, 1.0) < 1.0


class Plain:
    def __init__(self, pair: Tuple[float, float] = (0.0, 0.0), other: float = 0.0):
        self.pair = pair
        self.other = other


def make_model(cls=Disk, limit=1.0):
    model = af.Model(cls)
    model.pair = TuplePrior()
    model.pair.pair_0 = af.UniformPrior(lower_limit=-limit, upper_limit=limit)
    model.pair.pair_1 = af.UniformPrior(lower_limit=-limit, upper_limit=limit)
    model.other = af.UniformPrior(lower_limit=-1.0, upper_limit=1.0)
    return model


class Analysis(af.Analysis):
    """
    The likelihood has its maximum at the edge of the disk, in the direction (1, 1), or at `centre` if it is given.
    """

    def __init__(self, centre=None, use_jax=False):
        super().__init__(use_jax=use_jax)
        self.centre = centre

    def log_likelihood_function(self, instance):
        xp = self._xp
        x, y = instance.pair
        width = -0.5 * (instance.other / 0.1) ** 2
        if self.centre is not None:
            distance = (x - self.centre[0]) ** 2 + (y - self.centre[1]) ** 2
            return width - 0.5 * distance / 0.1**2
        magnitude = xp.minimum(xp.sqrt(x * x + y * y + 1e-12), RADIUS)
        return width + 30.0 * magnitude - 0.5 * ((x - y) / 0.3) ** 2


def magnitudes(parameter_lists):
    parameters = np.asarray(parameter_lists)
    return np.hypot(parameters[:, 0], parameters[:, 1])


def identifier_from(search, model):
    paths = af.DirectoryPaths(name="valid_models")
    paths.search = search
    paths.model = model
    return paths.identifier


def multi_start(**kwargs):
    return af.MultiStartAdam(n_starts=4, n_steps=150, learning_rate=0.03, **kwargs)


class TestMultiStart:
    def test__finishes_at_a_valid_model(self):
        pytest.importorskip("optax")

        result = multi_start().fit(model=make_model(), analysis=Analysis(use_jax=True))
        samples = result.samples

        # Every start, not only the best one.
        assert (magnitudes(samples.parameter_lists) < 1.0).all()
        assert magnitudes(samples.parameter_lists)[0] == pytest.approx(RADIUS, abs=1e-4)
        assert isinstance(result.instance, Disk)
        assert samples.samples_info["clipper"] == "ClipperPriorBoxJoint"
        assert samples.samples_info["n_clipped_lane_steps"] > 0

    def test__start_which_is_drawn_outside_the_disk(self):
        """
        The starts of wide priors can be invalid, so they are moved before the first step.
        """
        pytest.importorskip("optax")

        result = af.MultiStartAdam(n_starts=8, n_steps=1).fit(
            model=make_model(limit=3.0), analysis=Analysis(use_jax=True)
        )
        assert (magnitudes(result.samples.parameter_lists) < 1.0).all()
        assert (
            magnitudes(result.search_internal["lane_best_params"]) < 1.0
        ).all()

    def test__best_fit_inside_the_disk_is_unchanged(self):
        pytest.importorskip("optax")

        def best_of(**kwargs):
            result = multi_start(**kwargs).fit(
                model=make_model(), analysis=Analysis(centre=(0.2, -0.1), use_jax=True)
            )
            return result.samples.parameter_lists[0]

        assert best_of() == best_of(clipper=af.ClipperNone())

    def test__default_depends_on_the_model(self):
        search = af.MultiStartAdam()

        assert isinstance(
            search.clipper_for_model(make_model()), af.ClipperPriorBoxJoint
        )
        assert search.clipper_for_model(make_model(Plain)) is search.clipper
        assert isinstance(search.clipper, af.ClipperNone)

        # A clipper which is given is always used, also if it is set later.
        for clipper in (af.ClipperNone(), af.ClipperPriorBox()):
            search = af.MultiStartAdam(clipper=clipper)
            assert search.clipper_for_model(make_model()) is clipper

            search = af.MultiStartAdam()
            search.clipper = clipper
            assert search.clipper_for_model(make_model()) is clipper

        # A copy of a default search still has the default.
        for search in (
            copy.deepcopy(af.MultiStartAdam()),
            pickle.loads(pickle.dumps(af.MultiStartAdam())),
        ):
            assert isinstance(
                search.clipper_for_model(make_model()), af.ClipperPriorBoxJoint
            )

    def test__identifier(self):
        """
        It changes for a model with a ball only, to that of the clipper which is used.
        """
        joint = af.MultiStartAdam(clipper=af.ClipperPriorBoxJoint())
        none = af.MultiStartAdam(clipper=af.ClipperNone())
        default = af.MultiStartAdam()

        model = make_model()
        assert identifier_from(default, model) == identifier_from(joint, model)
        assert identifier_from(default, model) != identifier_from(none, model)

        plain = make_model(Plain)
        assert identifier_from(default, plain) == identifier_from(none, plain)
        assert identifier_from(default, plain) == str(Identifier([none, plain]))

        def grid(search):
            return af.SearchGridSearch(search, number_of_cores=1)

        assert identifier_from(grid(default), model) == identifier_from(
            grid(joint), model
        )
        assert identifier_from(grid(default), plain) == identifier_from(
            grid(none), plain
        )

    def test__ball_which_the_scaler_changes_into_an_ellipse(self):
        """
        It cannot be projected onto, so the fit is refused unless it has no clipper.
        """
        pytest.importorskip("optax")

        model = make_model()
        model.pair.pair_0 = af.UniformPrior(lower_limit=-0.5, upper_limit=0.5)
        search = af.MultiStartAdam(
            n_starts=2, n_steps=1, scaler=af.ScalerPriorWidth()
        )

        assert search.clipper_for_model(model) is search.clipper
        assert identifier_from(search, model) == identifier_from(
            af.MultiStartAdam(clipper=af.ClipperNone()), model
        )

        with pytest.raises(af.exc.SearchException, match="ClipperNone"):
            search.fit(model=model, analysis=Analysis(use_jax=True))

        af.MultiStartAdam(
            n_starts=2,
            n_steps=1,
            scaler=af.ScalerPriorWidth(),
            clipper=af.ClipperNone(),
        ).fit(model=model, analysis=Analysis(use_jax=True))

        # With one scale for both it is a ball still.
        assert isinstance(
            search.clipper_for_model(make_model()), af.ClipperPriorBoxJoint
        )


def make_scipy_search(cls, start, **kwargs):
    """
    A search which starts at `start` for the first parameter of the pair, in unit values.
    """
    return cls(initializer=af.InitializerBall(start - 0.01, start + 0.01), **kwargs)


@pytest.mark.parametrize("use_jax", [False, True])
@pytest.mark.parametrize("cls", [af.LBFGS, af.BFGS])
class TestScipy:
    def test__finishes_at_a_valid_model(self, cls, use_jax):
        if use_jax:
            pytest.importorskip("jax")

        result = make_scipy_search(cls, 0.6).fit(
            model=make_model(), analysis=Analysis(use_jax=use_jax)
        )
        samples = result.samples
        best = samples.max_log_likelihood(as_instance=False)

        assert (magnitudes(samples.parameter_lists) < 1.0).all()
        assert np.hypot(best[0], best[1]) == pytest.approx(RADIUS, abs=1e-3)
        assert best[0] == pytest.approx(best[1], abs=0.05)
        assert max(samples.log_likelihood_list) == pytest.approx(30.0 * RADIUS, abs=0.1)
        assert isinstance(result.instance, Disk)

    def test__best_fit_inside_the_disk_is_unchanged(self, cls, use_jax, monkeypatch):
        if use_jax:
            pytest.importorskip("jax")

        def best_of():
            result = make_scipy_search(cls, 0.6, seed=1).fit(
                model=make_model(),
                analysis=Analysis(centre=(0.6, -0.7), use_jax=use_jax),
            )
            return result.search_internal.x.tolist()

        with_penalty = best_of()
        monkeypatch.setattr(
            af.AbstractPriorModel, "ball_constraint_index_pairs", lambda self: ()
        )
        assert with_penalty == best_of()
        assert with_penalty[:2] == pytest.approx([0.6, -0.7], abs=1e-3)


@pytest.mark.parametrize("use_jax", [False, True])
@pytest.mark.parametrize("cls", [af.LBFGS, af.BFGS])
class TestScipyUpdates:
    """
    The updates during a fit do not change where it ends, also at the limit.
    """

    @staticmethod
    def fit(cls, use_jax, every, monkeypatch, stop_at=None, name=None):
        if use_jax:
            pytest.importorskip("jax")

        updates = []
        perform_update = cls.perform_update

        def counted(self, *args, **kwargs):
            if kwargs.get("during_analysis"):
                updates.append(kwargs["search_internal"].x)
                if len(updates) == stop_at:
                    raise KeyboardInterrupt
                return None
            return perform_update(self, *args, **kwargs)

        with monkeypatch.context() as context:
            context.setattr(cls, "perform_update", counted)
            search = cls(
                name=name,
                initializer=af.InitializerBall(0.55, 0.65),
                seed=1,
                maxiter=400,
                iterations_per_full_update=every,
            )
            try:
                result = search.fit(
                    model=make_model(), analysis=Analysis(use_jax=use_jax)
                )
            except KeyboardInterrupt:
                result = None
        return result, updates

    def test__same_end_for_any_number_of_updates(self, cls, use_jax, monkeypatch):
        expected, updates = self.fit(cls, use_jax, 400, monkeypatch)
        expected = expected.search_internal
        assert updates == []
        assert expected.total_iterations < 100

        for every in (1, 2, 5):
            result, updates = self.fit(cls, use_jax, every, monkeypatch)
            result = result.search_internal

            assert result.total_iterations == expected.total_iterations
            assert result.x.tolist() == expected.x.tolist()
            assert len(updates) in (
                expected.total_iterations // every,
                expected.total_iterations // every - 1,
            )
            assert (magnitudes(updates) < 1.0).all()

    def test__resumed_fit_ends(self, cls, use_jax, monkeypatch):
        name = f"resume_at_the_limit_{cls.__name__}_{use_jax}"

        stopped, updates = self.fit(cls, use_jax, 2, monkeypatch, stop_at=6, name=name)
        assert stopped is None and len(updates) == 6

        result, _ = self.fit(cls, use_jax, 2, monkeypatch, name=name)

        assert 12 <= result.search_internal.total_iterations < 200
        assert max(result.samples.log_likelihood_list) == pytest.approx(
            30.0 * RADIUS, abs=0.1
        )


class TestBallPenalty:
    # Two balls which share a parameter, and one of another radius.
    pairs = ((0, 1, RADIUS), (0, 2, RADIUS), (3, 4, 0.5))

    @staticmethod
    def quadratic(vector):
        centre = np.array([2.0, -1.0, 0.5, 0.1, 3.0])
        return float(((vector - centre) ** 2).sum()), 2.0 * (vector - centre)

    def make_vectors(self):
        vectors = np.random.default_rng(1).uniform(-1.5, 1.5, (50, 5))
        vectors[0] = 0.0
        vectors[1] = [RADIUS, 0.0, 0.0, 0.5, 0.0]
        vectors[2] = [1.0, 0.0, 0.0, 0.0, 0.0]
        vectors[3] = 1.0e6
        return vectors

    def test__gradient(self):
        optimize = pytest.importorskip("scipy.optimize")
        penalty = BallPenalty(self.pairs)

        objective = penalty.objective(lambda vector: self.quadratic(vector)[0])
        both = penalty.objective_and_gradient(self.quadratic)

        for vector in self.make_vectors():
            value, gradient = both(vector)
            assert np.isfinite(value) and np.isfinite(gradient).all()
            assert value == objective(vector)

        for vector in self.make_vectors()[4:]:
            numerical = optimize.approx_fprime(vector, objective, 1e-7)
            np.testing.assert_allclose(both(vector)[1], numerical, rtol=1e-3, atol=0.05)

    def test__point_inside_is_unchanged(self):
        penalty = BallPenalty(self.pairs)
        vector = np.array([0.7, 0.7, -0.7, 0.3, 0.3])

        assert penalty.project(vector).tolist() == vector.tolist()
        value, gradient = penalty.objective_and_gradient(self.quadratic)(vector)
        assert value == self.quadratic(vector)[0]
        assert gradient.tolist() == self.quadratic(vector)[1].tolist()

    def test__projected_point_is_valid_and_not_worse(self):
        penalty = BallPenalty(self.pairs)
        objective = penalty.objective(lambda vector: self.quadratic(vector)[0])

        for vector in self.make_vectors():
            projected = penalty.project(vector)
            for index_0, index_1, radius in self.pairs:
                magnitude = np.hypot(projected[index_0], projected[index_1])
                assert magnitude <= radius * (1.0 + 1e-12)
            assert objective(projected) <= objective(vector) + 1e-9

    @pytest.mark.parametrize("goes_beyond", [True, False])
    def test__search_which_stops_at_the_limit_starts_again(
        self, goes_beyond, monkeypatch
    ):
        """
        A trial step beyond the limit can end the search there although the minimum is inside.
        """
        from scipy import optimize

        centre = np.array([0.6, 0.0])
        # The first start stops just beyond the limit, the second at the minimum and the third gains nothing.
        stops = [np.array([1.0005, 0.0]), centre, centre]
        calls = []

        def minimize(fun, x0, options, **kwargs):
            calls.append((np.hypot(*x0), options["maxiter"]))
            x = stops[len(calls) - 1]
            if goes_beyond:
                fun(np.array([1.2, 0.0]))
            else:
                x = 0.9 * x
            return optimize.OptimizeResult(x=x, fun=fun(x), nit=3)

        monkeypatch.setattr(optimize, "minimize", minimize)

        result = BallPenalty(((0, 1, RADIUS),)).minimize(
            lambda vector: float(((vector - centre) ** 2).sum()),
            x0=[0.1, 0.1],
            options={"maxiter": 100},
        )

        if goes_beyond:
            assert [maxiter for _, maxiter in calls] == [100, 97, 94]
            assert 0.98 * RADIUS < calls[1][0] < RADIUS
            assert result.x.tolist() == centre.tolist()
            assert (result.fun, result.nit) == (0.0, 9)
        else:
            assert len(calls) == 1


@pytest.mark.parametrize(
    "make_search",
    [
        lambda: af.BlackJAXNUTS(num_warmup=200, num_samples=300, seed=1),
        lambda: af.SMC(num_particles=200, num_mcmc_steps=10, seed=1),
    ],
    ids=["nuts", "smc"],
)
class TestSamplers:
    def test__store_no_sample_beyond_the_limit(self, make_search):
        pytest.importorskip("blackjax")

        result = make_search().fit(
            model=make_model(), analysis=Analysis(use_jax=True)
        )
        samples = result.samples
        values = magnitudes(samples.parameter_lists)
        weights = np.asarray(samples.weight_list)

        assert weights[values >= 1.0].sum() == 0.0
        # The posterior is near the limit, so that the chains reach it.
        assert values[weights > 0.0].max() > 0.95
        assert isinstance(result.instance, Disk)

    def test__model_that_declares_nothing_has_the_same_computation(self, make_search):
        jax = pytest.importorskip("jax")
        pytest.importorskip("blackjax")

        def computation(rejects=None):
            fitness = make_search().make_fitness(
                analysis=Analysis(use_jax=True), model=make_model(Plain)
            )
            if rejects is not None:
                assert fitness.reject_invalid_models is not rejects
                fitness.reject_invalid_models = rejects
            return str(jax.make_jaxpr(jax.value_and_grad(fitness.call))(np.zeros(3)))

        assert computation() == computation(rejects=False)

    def test__invalid_start_raises(self, make_search):
        """
        The start is fixed, so to draw it again for ever does not help.
        """
        pytest.importorskip("blackjax")

        model = make_model()
        search = make_search()
        search.initializer = af.InitializerParamStartPoints(
            {
                model.pair.pair_0: 0.75,
                model.pair.pair_1: 0.735,
                model.other: 0.0,
            }
        )
        if isinstance(search, af.SMC):
            # With a covariance it starts at one point.
            search._inverse_mass_matrix_spec = np.full(3, 0.01)

        with pytest.raises(af.exc.FitException, match="outside the valid models"):
            search.fit(model=model, analysis=Analysis(use_jax=True))
