import configparser
import itertools
import logging
import os
from abc import ABC, abstractmethod
from typing import Callable, Dict, Tuple, List, Optional

import numpy as np

from autonerves import conf
from autofit import exc
from autofit.non_linear.test_mode import is_test_mode
from autofit.non_linear.paths.abstract import AbstractPaths
from autofit.mapper.prior.abstract import Prior
from autofit.mapper.prior_model.abstract import AbstractPriorModel
from autofit.non_linear.parallel import SneakyPool

logger = logging.getLogger(__name__)


IDENTICAL_FIGURES_OF_MERIT_MESSAGE = """
                The initial samples all have the same figure of merit (e.g. log likelihood values).

                The non-linear search will therefore not progress correctly.

                Possible causes for this behaviour are:

                - The `log_likelihood_function` of the analysis class is defined incorrectly.
                - The model parameterization creates numerically inaccurate log likelihoods.
                - The model is so tightly constrained that every drawn point is effectively the
                  same point. This is the usual cause when the search is a factor optimiser
                  inside an outer loop that updates its priors, e.g. expectation propagation.

                Note that this is a check for *identical* figures of merit, made with
                `np.allclose`, which is `False` for `nan`. `nan` draws are also discarded
                by `figure_of_metric` before they ever reach the check. An all-`nan`
                `log_likelihood_function` therefore cannot raise this exception and is not
                a possible cause of it.
                """


class AssertionCheck:
    # An assertion is taken as impossible if none of this many random points meets it.
    n_draws = 10_000_000
    batch = 100_000

    # How far inside the range the corners are: this fraction of it, and at least this unit
    # value. Without it the rounding of a prior can put a corner outside of the range, where an
    # assertion which touches it is met. A fit which needs a point nearer to the end than this
    # does not start in practice.
    corner_margin = 1.0e-9
    min_unit_margin = 1.0e-13

    # An assertion on more parameters than this has too many corners, and is not checked.
    max_priors = 12

    def __init__(
        self,
        model: AbstractPriorModel,
        unit_range: Callable[[Prior], Optional[Tuple[float, float]]],
    ):
        """
        Finds an assertion of a model which no point that an initializer can draw meets.

        Only the assertion is evaluated, and not the likelihood, on many points at once. One
        which is rarely met is not impossible, as a fit starts after enough draws, so it is
        looked for in two ways:

        - Just inside the corners of the range of its parameters. Comparisons of parameters, and
          of their sums and differences, have their extremes at the corners.
        - At ``n_draws`` random points, for an assertion with its extremes elsewhere.

        Each assertion, and each part of a chained one, is looked at alone. Many which are each
        easy to meet can together reject nearly every point: one point in 40,000 has eight
        parameters in a given order. Those which can each be met but never together (``a > 2``
        and ``a < 1``) are therefore not found.

        Parameters
        ----------
        model
            The model the points are drawn for.
        unit_range
            The lowest and highest unit value the initializer draws for a prior, or ``None`` if
            it is not known.
        """
        self.model = model
        self.unit_range = unit_range

    def impossible_assertion(self):
        """
        An assertion which no point meets, or ``None`` if there is none or it is not known.
        """
        for assertion in self._single_assertions():
            try:
                if not self._can_be_met(assertion):
                    return assertion
            except Exception as e:
                # E.g. an assertion which only takes scalars.
                logger.debug("an assertion was not checked: %s", e)
        return None

    def name_of(self, assertion) -> str:
        name = getattr(assertion, "name", "")
        if name:
            return f"the assertion '{name}'"
        paths = [
            ".".join(map(str, self.model.path_for_prior(prior) or ()))
            for prior in getattr(assertion, "priors_ordered_by_id", [])
        ]
        return f"the assertion on {' and '.join(filter(None, paths)) or 'the model'}"

    def _single_assertions(self) -> list:
        """
        The assertions of the model, with a chained one (``a < b < c``) as its parts.
        """
        if (
            not hasattr(self.model, "gathered_assertions")
            or conf.instance["general"]["test"]["exception_override"]
        ):
            return []

        single, assertions = [], list(self.model.gathered_assertions())
        while assertions:
            assertion = assertions.pop(0)
            if hasattr(assertion, "assertion_1"):
                assertions += [assertion.assertion_1, assertion.assertion_2]
            else:
                single.append(assertion)
        return single

    def _can_be_met(self, assertion) -> bool:
        priors = getattr(assertion, "priors_ordered_by_id", [])
        ranges = [self.unit_range(prior) for prior in priors]
        if None in ranges or len(priors) > self.max_priors:
            return True

        ends = [
            [prior.value_for(unit) for unit in self._inside(*unit_range)]
            for prior, unit_range in zip(priors, ranges)
        ]
        corners = np.array(list(itertools.product(*ends)))
        if self._is_any_met(assertion, dict(zip(priors, corners.T))):
            return True

        rng = np.random.default_rng(0)
        for _ in range(self.n_draws // self.batch):
            # `Prior.value_for` takes only a scalar for some priors.
            arguments = {
                prior: np.asarray(
                    prior.message.value_for(rng.uniform(*unit_range, size=self.batch))
                )
                for prior, unit_range in zip(priors, ranges)
            }
            if self._is_any_met(assertion, arguments):
                return True
        return False

    def _inside(self, lower: float, upper: float) -> Tuple[float, float]:
        """
        The ends of a range of unit values, moved into it by the margin.
        """
        width = upper - lower
        if width == 0.0:
            return lower, upper
        margin = max(self.corner_margin, self.min_unit_margin / abs(width))
        margin = min(margin, 0.5) * width
        return lower + margin, upper - margin

    def _is_any_met(self, assertion, arguments) -> bool:
        with np.errstate(all="ignore"):
            return bool(
                np.any(
                    self.model.assertions_satisfied_for_arguments(
                        arguments, assertions=[assertion]
                    )
                )
            )


class RejectedDraws:
    # A warning is logged each time this many points in a row are rejected.
    warning_interval = 1000

    def __init__(
        self,
        limit: Optional[int],
        fitness=None,
        assertion_check: Optional[AssertionCheck] = None,
    ):
        """
        Counts the points in a row which an initializer draws and cannot use, so that a
        fit does not wait for ever, or without a message, for a point that it can start at.

        Parameters
        ----------
        limit
            The number of points in a row after which an ``InvalidStartException`` is raised,
            or ``None`` for no limit.
        fitness
            The ``Fitness``, if there is one, which can say if a point is outside the valid models.
        assertion_check
            Used once, if the first ``warning_interval`` points are all rejected: an
            ``InvalidStartException`` is raised if an assertion of the model cannot be met.
        """
        self.limit = limit
        self.fitness = fitness
        self.assertion_check = assertion_check
        self.count = 0

    def accept(self):
        self.count = 0
        self.assertion_check = None

    def reject(self, parameter_list: List[float]):
        self.count += 1

        if self.assertion_check is not None and self.count == self.warning_interval:
            self._raise_if_an_assertion_is_impossible(parameter_list)

        if self.limit is not None and self.count >= self.limit:
            raise exc.InvalidStartException(
                f"The search cannot start: its last {self.count} start points were all "
                f"rejected. {self._reason_from(parameter_list)} The last one is "
                f"{[float(value) for value in parameter_list]}. The initializer has fixed "
                "start points, so to draw more does not help. Give a start point inside the "
                "valid models, for example with a smaller `jitter` or another `seed` in "
                "`result.start_point_from`, or use another initializer, such as "
                "`af.InitializerPrior()`."
            )

        if self.count % self.warning_interval == 0:
            logger.warning(
                f"The last {self.count} initial points were all rejected, and the search "
                f"draws more. {self._reason_from(parameter_list)} If this does not end, "
                "check the initializer, the priors and the assertions of the model."
            )

    def _raise_if_an_assertion_is_impossible(self, parameter_list: List[float]):
        assertion = self.assertion_check.impossible_assertion()
        if assertion is None:
            return
        raise exc.InvalidStartException(
            f"The search cannot start: {self.assertion_check.name_of(assertion)} is not met "
            "anywhere in the part of the priors that the initializer draws start points from. "
            f"The last point is {[float(value) for value in parameter_list]}. "
            "`af.InitializerBall`, the default of Emcee, Zeus, BlackJAXNUTS, BFGS, LBFGS and "
            "Drawer, draws them from near the centre of every prior. Change the priors so that "
            "their centres meet the assertion, or pass the search an initializer which starts "
            "where it is met: `af.InitializerParamBounds` with a range for each parameter, or "
            "`af.InitializerPrior()`, which draws from the whole of the priors."
        )

    def _reason_from(self, parameter_list: List[float]) -> str:
        is_valid = getattr(self.fitness, "_is_valid", None)
        if is_valid is not None and not is_valid(parameter_list):
            return "They are outside the valid models (a class of the model rejects them)."
        return (
            "The model or an assertion rejects them, or their likelihood is NaN or "
            "below -1e98."
        )


class AbstractInitializer(ABC):
    # The number of rejected points in a row at which an exception is raised. ``None`` is no
    # limit, for the initializers which draw a new random point every time.
    max_rejected_draws: Optional[int] = None

    def _unit_range(self, prior: Prior) -> Optional[Tuple[float, float]]:
        """
        The lowest and highest unit value drawn for a prior, by an initializer which draws from
        only a part of it. An assertion which is met elsewhere is then never met. ``None`` for
        the others, for which no assertion is checked.
        """
        return None

    def _rejected_draws(self, model: AbstractPriorModel, fitness=None) -> RejectedDraws:
        return RejectedDraws(
            limit=self.max_rejected_draws,
            fitness=fitness,
            assertion_check=AssertionCheck(model=model, unit_range=self._unit_range),
        )

    @abstractmethod
    def _generate_unit_parameter_list(self, model):
        pass

    @property
    def rng(self) -> np.random.Generator:
        """
        The generator every draw of this initializer uses: the search's stream-0
        generator during ``samples_from_model`` (``autofit.non_linear.search.seed``),
        otherwise a fresh unseeded one. The global ``random`` module is never used.
        """
        rng = self.__dict__.get("_rng")
        if rng is None:
            rng = np.random.default_rng()
            self._rng = rng
        return rng

    def _uniform(self, lower: float, upper: float) -> float:
        return float(self.rng.uniform(lower, upper))

    def info_from_model(self, model : AbstractPriorModel) -> str:
        raise NotImplementedError

    @staticmethod
    def figure_of_metric(args) -> Optional[float]:
        fitness, parameter_list = args
        try:
            figure_of_merit = fitness(parameters=parameter_list)

            if np.isnan(figure_of_merit) or figure_of_merit < -1e98:
                return None

            return float(figure_of_merit)
        except exc.FitException:
            return None

    def samples_from_model(
            self,
            total_points: int,
            model: AbstractPriorModel,
            fitness,
            paths: AbstractPaths,
            use_prior_medians: bool = False,
            test_mode_samples: bool = True,
            n_cores: int = 1,
            rng: Optional[np.random.Generator] = None,
    ):
        """
        Generate the initial points of the non-linear search, by randomly drawing unit values from a uniform
        distribution between the ball_lower_limit and ball_upper_limit values.

        Parameters
        ----------
        total_points
            The number of points in non-linear paramemter space which initial points are created for.
        model
            An object that represents possible instances of some model with a given dimensionality which is the number
            of free dimensions of the model.
        rng
            The generator the points are drawn from: the search passes stream 0 of its seed, so the same seed gives
            the same initial points. ``None`` draws from a fresh unseeded generator.
        """
        self._rng = rng if rng is not None else np.random.default_rng()

        if is_test_mode() and test_mode_samples:
            return self.samples_in_test_mode(total_points=total_points, model=model)

        if n_cores == 1:
            return self.samples_jax(
                total_points=total_points,
                model=model,
                fitness=fitness,
                use_prior_medians=use_prior_medians
            )

        unit_parameter_lists = []
        parameter_lists = []
        figures_of_merit_list = []
        rejected = self._rejected_draws(model=model, fitness=fitness)

        with SneakyPool(n_cores, fitness, paths) as sneaky_pool:
            logger.info(f"Generating initial samples of model using {n_cores} cores")

            while len(figures_of_merit_list) < total_points:
                remaining_points = total_points - len(figures_of_merit_list)
                batch_size = min(remaining_points, n_cores)
                parameter_lists_ = []
                unit_parameter_lists_ = []

                for _ in range(batch_size):
                    if not use_prior_medians:
                        unit_parameter_list = self._generate_unit_parameter_list(model)
                    else:
                        unit_parameter_list = [0.5] * model.prior_count

                    parameter_list = model.vector_from_unit_vector(
                        unit_vector=unit_parameter_list
                    )

                    parameter_lists_.append(parameter_list)
                    unit_parameter_lists_.append(unit_parameter_list)

                for figure_of_merit, unit_parameter_list, parameter_list in zip(
                        sneaky_pool.map(
                            function=self.figure_of_metric,
                            args_list=[(fitness, parameter_list) for parameter_list in parameter_lists_],
                            log_info=False
                        ),
                        unit_parameter_lists_,
                        parameter_lists_,
                ):
                    if figure_of_merit is not None:
                        rejected.accept()
                        unit_parameter_lists.append(unit_parameter_list)
                        parameter_lists.append(parameter_list)
                        figures_of_merit_list.append(figure_of_merit)
                    else:
                        rejected.reject(parameter_list)

        if total_points > 1 and np.allclose(
                a=figures_of_merit_list[0], b=figures_of_merit_list[1:]
        ):
            raise exc.InitializerException(IDENTICAL_FIGURES_OF_MERIT_MESSAGE)

        logger.info(f"Initial samples generated, starting non-linear search")

        return unit_parameter_lists, parameter_lists, figures_of_merit_list

    def samples_jax(
            self,
            total_points: int,
            model: AbstractPriorModel,
            fitness,
            use_prior_medians: bool = False,
    ):
        """
        Generate the initial points of the non-linear search, by randomly drawing unit values from a uniform
        distribution between the ball_lower_limit and ball_upper_limit values.

        Parameters
        ----------
        total_points
            The number of points in non-linear paramemter space which initial points are created for.
        model
            An object that represents possible instances of some model with a given dimensionality which is the number
            of free dimensions of the model.
        """

        unit_parameter_lists = []
        parameter_lists = []
        figures_of_merit_list = []
        rejected = self._rejected_draws(model=model, fitness=fitness)

        logger.info(f"Generating initial samples of model using JAX LH Function cores")

        while len(figures_of_merit_list) < total_points:

            if not use_prior_medians:
                unit_parameter_list = self._generate_unit_parameter_list(model)
            else:
                unit_parameter_list = [0.5] * model.prior_count

            parameter_list = model.vector_from_unit_vector(
                unit_vector=unit_parameter_list
            )

            figure_of_merit = self.figure_of_metric((fitness, parameter_list))

            if figure_of_merit is not None:
                rejected.accept()
                unit_parameter_lists.append(unit_parameter_list)
                parameter_lists.append(parameter_list)
                figures_of_merit_list.append(figure_of_merit)
            else:
                rejected.reject(parameter_list)

        if total_points > 1 and np.allclose(
                a=figures_of_merit_list[0], b=figures_of_merit_list[1:]
        ):
            raise exc.InitializerException(IDENTICAL_FIGURES_OF_MERIT_MESSAGE)

        logger.info(f"Initial samples generated, starting non-linear search")

        return unit_parameter_lists, parameter_lists, figures_of_merit_list

    def samples_in_test_mode(self, total_points: int, model: AbstractPriorModel):
        """
        Generate the initial points of the non-linear search in test mode. Like normal, test model draws points, by
        randomly drawing unit values from a uniform distribution between the ball_lower_limit and ball_upper_limit
        values.

        However, the log likelihood function is bypassed and all likelihoods are returned with a value -1.0e99. This
        is so that integration testing of large-scale model-fitting projects can be performed efficiently by bypassing
        sampling of points using the `log_likelihood_function`.

        Parameters
        ----------
        total_points
            The number of points in non-linear paramemter space which initial points are created for.
        model
            An object that represents possible instances of some model with a given dimensionality which is the number
            of free dimensions of the model.
        """

        logger.warning(
            "TEST MODE 1 (reduced iterations): Initial samples assigned "
            "arbitrary large likelihoods to accelerate sampler convergence."
        )

        unit_parameter_lists = []
        parameter_lists = []
        figure_of_merit_list = []
        rejected = self._rejected_draws(model=model)
        parameter_list = []

        point_index = 0

        figure_of_merit = -1.0e99

        while point_index < total_points:
            try:
                unit_parameter_list = self._generate_unit_parameter_list(model)
                parameter_list = model.vector_from_unit_vector(
                    unit_vector=unit_parameter_list
                )
                model.instance_from_vector(vector=parameter_list)
                unit_parameter_lists.append(unit_parameter_list)
                parameter_lists.append(parameter_list)
                figure_of_merit_list.append(figure_of_merit)
                figure_of_merit *= 10.0
                point_index += 1
                rejected.accept()
            except exc.FitException:
                rejected.reject(parameter_list)

        return unit_parameter_lists, parameter_lists, figure_of_merit_list


class InitializerParamBounds(AbstractInitializer):
    def __init__(
        self,
        parameter_dict: Dict[Prior, Tuple[float, float]],
        lower_limit=0.0,
        upper_limit=1.0,
    ):
        """
        Initializer which uses the bounds on input parameters as the starting point for the search (e.g. where
        an MLE optimization starts or MCMC walkers are initialized).

        Parameters
        ----------
        parameter_dict
            A dictionary mapping each parameter path to bounded ranges of physical values that
            are where the search begins.
        lower_limit
            A default, unit lower limit used when a prior is not specified
        upper_limit
            A default, unit upper limit used when a prior is not specified
        """
        
        self.parameter_dict = parameter_dict
        self.lower_limit = lower_limit
        self.upper_limit = upper_limit

        self._generated_warnings = set()

    def _unit_range(self, prior: Prior) -> Optional[Tuple[float, float]]:
        if prior in self.parameter_dict:
            lower, upper = map(prior.unit_value_for, self.parameter_dict[prior])
            return float(lower), float(upper)
        return self.lower_limit, self.upper_limit

    def _generate_unit_parameter_list(self, model: AbstractPriorModel) -> List[float]:
        """
        Generate a unit vector for the model. The default limits are used for any
        priors which the model has but are not found in the parameter dict.

        Parameters
        ----------
        model
            A model for which initial points are required

        Returns
        -------
        A unit vector
        """

        unit_parameter_list = []
        for prior in model.priors_ordered_by_id:

            try:
                lower, upper = map(prior.unit_value_for, self.parameter_dict[prior])
                value = self._uniform(lower, upper)
            except KeyError:
                key = ".".join(model.path_for_prior(prior))
                if key not in self._generated_warnings:
                    logger.warning(
                        f"Range for {key} not set in the InitializerParamBounds. "
                        f"Using defaults."
                    )
                    self._generated_warnings.add(key)

                lower = self.lower_limit
                upper = self.upper_limit

                value = prior.unit_value_for(
                    prior.value_for(self._uniform(lower, upper))
                )

            unit_parameter_list.append(value)

        return unit_parameter_list

    def info_from_model(self, model : AbstractPriorModel) -> str:
        """
        Returns a string showing the bounds of the parameters in the initializer.
        """
        info = "Total Free Parameters = " + str(model.prior_count) + "\n"
        info += "Total Starting Points = " + str(len(self.parameter_dict)) + "\n\n"
        for prior in model.priors_ordered_by_id:

            key = ".".join(model.path_for_prior(prior))

            try:

                value = self.info_value_from(self.parameter_dict[prior])

                info += f"{key}: Start[{value}]\n"

            except KeyError:

                info += f"{key}: {prior})\n"

        return info

    def info_value_from(self, value : Tuple[float, float]) -> Tuple[float, float]:
        """
        Returns the value that is used to display the bounds of the parameters in the initializer.

        This function simply returns the input value, but it can be overridden in subclasses for diffferent
        initializers.

        Parameters
        ----------
        value
            The value to be displayed in the initializer info which is a tuple of the lower and upper bounds of the
            parameter.
        """
        return value


class InitializerParamStartPoints(InitializerParamBounds):
    @property
    def max_rejected_draws(self) -> int:
        """
        A new draw is the same point again, moved by 1e-8 at most, unless a parameter has no
        value here. Each of the points is tried.
        """
        return max(100, len(self._point_dicts or ()))

    def __init__(
        self,
        parameter_dict: Dict[Prior, float],
    ):
        """
        Initializer which input values of the parameters as the starting point for the search (e.g. where
        an MLE optimization starts or MCMC walkers are initialized).

        Parameters
        ----------
        parameter_dict
            A dictionary mapping each parameter path to the starting point physical values that
            are where the search begins.
        lower_limit
            A default, unit lower limit used when a prior is not specified
        upper_limit
            A default, unit upper limit used when a prior is not specified
        """
        parameter_dict_new = {}

        for key, value in parameter_dict.items():
            parameter_dict_new[key] = (value - 1.0e-8, value + 1.0e-8)

        super().__init__(parameter_dict=parameter_dict_new)

        # Set only by `from_result` when `n_points > 1` (or `jitter != 0.0`).
        # `None` preserves the exact single-point behaviour above unchanged.
        self._point_dicts: Optional[List[Dict[Prior, float]]] = None
        self._point_index: int = 0

    def _unit_range(self, prior: Prior) -> Optional[Tuple[float, float]]:
        # The points are fixed, and `max_rejected_draws` is their limit.
        return None

    def info_value_from(self, value : Tuple[float, float]) -> float:
        """
        Returns the value that is used to display the starting point of the parameters in the initializer.

        This function returns the mean of the input value, as the starting point is a single value in the center of the
        bounds.

        Parameters
        ----------
        value
            The value to be displayed in the initializer info which is a tuple of the lower and upper bounds of the
            parameter.
        """
        return (value[1] + value[0]) / 2.0

    @classmethod
    def from_result(
        cls,
        result,
        model: Optional[AbstractPriorModel] = None,
        point: str = "max_log_likelihood",
        n_points: int = 1,
        jitter: float = 0.0,
        seed: int = 0,
    ) -> "InitializerParamStartPoints":
        """
        Build an initializer whose starting point(s) are taken from a previous `Result`, for example to
        warm-start a search (e.g. `BlackJAXNUTS`) from an earlier fit's best-fit point(s).

        This maps the previous result's inferred parameter values onto the (possibly different) target
        model **by prior path**, never by list index or by touching prior objects directly. This is
        deliberately distinct from `Result.model_centred*`, which *rewrite* priors (e.g. to `GaussianPrior`s
        centred on the previous best-fit); `from_result` only ever reads values off `result.samples` and
        writes a `{Prior: float}` starting-point dictionary, so the scientific priors of `model` (or, if not
        given, `result.model`) are left completely untouched.

        Parameters
        ----------
        result
            The previous `Result` (or any object exposing `.samples` and `.model`) start points are drawn
            from.
        model
            The model the start point(s) are mapped onto. If `None`, `result.model` is used (the common
            case: continuing to fit the same model with a different / warm-started search).
        point
            Which point of `result.samples` to draw the starting values from: `"max_log_likelihood"` (the
            default) or `"median_pdf"`.
        n_points
            The number of starting points to generate (e.g. one per NUTS chain). `n_points=1` (the default)
            reproduces the exact single-point `InitializerParamStartPoints` behaviour (a fixed +-1e-8
            unit-space jitter).
        jitter
            For `n_points > 1` (or when explicitly non-zero), each of the `n_points` starting values is
            offset in *physical* parameter space by `jitter * sigma * N(0, 1)`, where `sigma` is the
            corresponding diagonal entry of `result.samples.covariance_matrix` (its square root) when that
            covariance is available and finite; otherwise `jitter` is interpreted as an absolute physical
            offset (`jitter * N(0, 1)`). `jitter=0.0` (the default) still applies a fixed, tiny (1e-8)
            offset so that `n_points > 1` starting points are not bit-identical.
        seed
            Seed for the `numpy.random.RandomState` used to draw the (reproducible) jitter offsets.

        Returns
        -------
        InitializerParamStartPoints
            An initializer that draws its `n_points` starting vectors, in order, from the previous result.

        Raises
        ------
        InitializerException
            If `result.samples` is unavailable, if `point` is not a recognised option, or if the source
            and target models cannot be matched by path (dimension mismatch or an unmatched path).
        """
        samples = result.samples

        if samples is None:
            raise exc.InitializerException(
                "InitializerParamStartPoints.from_result: `result.samples` is None "
                "(no samples available in memory or on disk) -- cannot build start points."
            )

        if point == "max_log_likelihood":
            vector = samples.max_log_likelihood(as_instance=False)
        elif point == "median_pdf":
            vector = samples.median_pdf(as_instance=False)
        else:
            raise exc.InitializerException(
                "InitializerParamStartPoints.from_result: `point` must be "
                f"'max_log_likelihood' or 'median_pdf', got {point!r}."
            )

        # The source model is `samples.model` (not `result.model`, which for a `Result` is a *freshly
        # constructed* mapper via `mapper_via_defaults_from()` and therefore has priors with different
        # `id`s / ordering). `vector` above is ordered consistently with `samples.model.priors_ordered_by_id`
        # (both derive from the same `Samples` object), so path-matching must start from that same model.
        source_model = samples.model
        source_priors = source_model.priors_ordered_by_id

        if len(source_priors) != len(vector):
            raise exc.InitializerException(
                "InitializerParamStartPoints.from_result: the source result's samples vector has "
                f"{len(vector)} entries but its model has {len(source_priors)} priors -- cannot map by path."
            )

        value_by_source_path = {}
        for prior, value in zip(source_priors, vector):
            path = source_model.path_for_prior(prior)
            if path is None:
                raise exc.InitializerException(
                    "InitializerParamStartPoints.from_result: no path found for a prior in the source "
                    "result's model; cannot map its value by path."
                )
            value_by_source_path[path] = float(value)

        target_model = model if model is not None else result.model
        target_priors = target_model.priors_ordered_by_id

        base_dict = {}
        missing_paths = []
        for prior in target_priors:
            path = target_model.path_for_prior(prior)
            if path is None or path not in value_by_source_path:
                missing_paths.append(path)
                continue
            base_dict[prior] = value_by_source_path[path]

        if missing_paths:
            raise exc.InitializerException(
                "InitializerParamStartPoints.from_result: could not match the following target-model "
                f"prior paths to the source result's ({point}) values: {missing_paths}. The target "
                "model's free parameters must live at the same paths as the source result's model."
            )

        if n_points < 1:
            raise exc.InitializerException(
                f"InitializerParamStartPoints.from_result: n_points must be >= 1, got {n_points}."
            )

        if n_points == 1 and jitter == 0.0:
            return cls(parameter_dict=base_dict)

        # Multi-point and/or explicitly-jittered path: draw `n_points` starting vectors, each offset in
        # physical space, deterministically from `seed`. Priors are only ever read (`.id`, `path_for_prior`)
        # -- never mutated.
        sigma_by_source_path = {}
        covariance = None
        try:
            covariance = np.asarray(samples.covariance_matrix)
        except Exception:
            covariance = None

        if (
            covariance is not None
            and covariance.ndim == 2
            and covariance.shape[0] == covariance.shape[1] == len(source_priors)
        ):
            diagonal = np.diag(covariance)
            for index, prior in enumerate(source_priors):
                path = source_model.path_for_prior(prior)
                sigma_value = diagonal[index]
                sigma_by_source_path[path] = (
                    float(np.sqrt(sigma_value))
                    if np.isfinite(sigma_value) and sigma_value > 0
                    else None
                )

        # `jitter == 0.0` still uses a tiny fixed magnitude so `n_points > 1` points differ from one
        # another (matching the single-point class's own +-1e-8 default jitter).
        magnitude = jitter if jitter != 0.0 else 1.0e-8
        random_state = np.random.RandomState(seed)

        point_dicts: List[Dict[Prior, float]] = []
        for _ in range(n_points):
            point_dict = {}
            for prior in target_priors:
                path = target_model.path_for_prior(prior)
                value = base_dict[prior]
                sigma = sigma_by_source_path.get(path)
                if sigma is not None:
                    value = value + magnitude * sigma * random_state.normal()
                else:
                    value = value + magnitude * random_state.normal()
                point_dict[prior] = value
            point_dicts.append(point_dict)

        initializer = cls(parameter_dict=base_dict)
        initializer._point_dicts = point_dicts
        initializer._point_index = 0
        return initializer

    def _generate_unit_parameter_list(self, model: AbstractPriorModel) -> List[float]:
        """
        Generate a unit vector for the model.

        When this initializer was built via `from_result(..., n_points > 1)` (or a non-zero `jitter`),
        successive calls cycle through the `n_points` pre-computed starting vectors, one per call (i.e. one
        per requested starting point / chain), wrapping around if more points are requested than were
        generated. Otherwise this defers to the base `InitializerParamBounds` behaviour (a fixed +-1e-8
        unit-space jitter around the single stored `parameter_dict`).
        """
        if self._point_dicts is None:
            return super()._generate_unit_parameter_list(model)

        point_dict = self._point_dicts[self._point_index % len(self._point_dicts)]
        self._point_index += 1

        unit_parameter_list = []
        for prior in model.priors_ordered_by_id:
            try:
                value = point_dict[prior]
            except KeyError:
                key = ".".join(model.path_for_prior(prior))
                if key not in self._generated_warnings:
                    logger.warning(
                        f"Range for {key} not set in the InitializerParamStartPoints. "
                        f"Using defaults."
                    )
                    self._generated_warnings.add(key)
                value = prior.value_for(self._uniform(self.lower_limit, self.upper_limit))

            unit_parameter_list.append(prior.unit_value_for(value))

        return unit_parameter_list

    def samples_from_model(self, *args, **kwargs):
        """
        As `AbstractInitializer.samples_from_model`, but first resets the per-point cycling counter used by
        `_generate_unit_parameter_list` (when this initializer was built via `from_result(n_points > 1)`) so
        repeated fits/resumes start again from point 0.
        """
        if self._point_dicts is not None:
            self._point_index = 0

        return super().samples_from_model(*args, **kwargs)


class Initializer(AbstractInitializer):
    def __init__(self, lower_limit: float, upper_limit: float):
        """
        The Initializer creates the initial set of samples in non-linear parameter space that can be passed into a
        `NonLinearSearch` to define where to begin sampling.

        Although most non-linear searches have in-built functionality to do this, some do not cope well with parameter
        resamples that are raised as FitException's. Thus, PyAutoFit uses its own initializer to bypass these problems.
        """
        self.lower_limit = lower_limit
        self.upper_limit = upper_limit

    @classmethod
    def from_config(cls, config):
        """
        Load the Initializer from a non_linear config file.
        """

        try:
            initializer = config("initialize", "method")

        except configparser.NoSectionError:
            return None

        if initializer in "prior":
            return InitializerPrior()

        elif initializer in "ball":
            ball_lower_limit = config("initialize", "ball_lower_limit")
            ball_upper_limit = config("initialize", "ball_upper_limit")

            return InitializerBall(
                lower_limit=ball_lower_limit, upper_limit=ball_upper_limit
            )

    def _generate_unit_parameter_list(self, model):
        return [
            self._uniform(self.lower_limit, self.upper_limit)
            for _ in model.priors_ordered_by_id
        ]


class InitializerPrior(Initializer):
    def __init__(self):
        """
        The Initializer creates the initial set of samples in non-linear parameter space that can be passed into a
        `NonLinearSearch` to define where to begin sampling.

        Although most non-linear searches have in-built functionality to do this, some do not cope well with parameter
        resamples that are raised as FitException's. Thus, PyAutoFit uses its own initializer to bypass these problems.

        The InitializerPrior class generates from the priors, by drawing all values as unit values between 0.0 and 1.0
        and mapping them to physical values via the prior.
        """
        super().__init__(lower_limit=0.0, upper_limit=1.0)


class InitializerBall(Initializer):
    def __init__(self, lower_limit: float, upper_limit: float):
        """
        The Initializer creates the initial set of samples in non-linear parameter space that can be passed into a
        `NonLinearSearch` to define where to begin sampling.

        Although most non-linear searches have in-built functionality to do this, some do not cope well with parameter
        resamples that are raised as FitException's. Thus, PyAutoFit uses its own initializer to bypass these problems.

        The InitializerBall class generates the samples in a small compact volume or 'ball' in parameter space, which is
        the recommended initialization strategy for the MCMC `NonLinearSearch` Emcee.

        If no point of the ball meets an assertion of the model (e.g. `sigma < 4.5` where the prior of `sigma` is
        uniform between 0.0 and 10.0, so that the default ball is between 4.9 and 5.1), an `InvalidStartException`
        is raised. Assertions which can each be met in the ball, but not together, are not found: the draws go on,
        with a warning for every 1000 points.

        Parameters
        ----------
        lower_limit
            The lower limit of the uniform distribution unit values are drawn from when initializing walkers in a small
            compact ball.
        upper_limit
            The upper limit of the uniform distribution unit values are drawn from when initializing walkers in a small
            compact ball.
        """
        super().__init__(lower_limit=lower_limit, upper_limit=upper_limit)

    def _unit_range(self, prior: Prior) -> Optional[Tuple[float, float]]:
        return self.lower_limit, self.upper_limit
