"""
The searches which follow a gradient do not finish at a model that its class declares invalid.

The likelihood of the toy model rises towards the edge of a disk and is flat beyond it, as that of an elliptical
profile is in its `ell_comps`, so nothing in the likelihood brings a search back.
"""

from typing import Tuple

import numpy as np
import pytest

import autofit as af
from autofit.mapper.identifier import Identifier
from autofit.mapper.prior.tuple_prior import TuplePrior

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

        # A clipper which is given is always used.
        for clipper in (af.ClipperNone(), af.ClipperPriorBox()):
            search = af.MultiStartAdam(clipper=clipper)
            assert search.clipper_for_model(make_model()) is clipper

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

    def test__ball_which_the_scaler_changes_into_an_ellipse(self, caplog):
        """
        It cannot be projected onto, so the default is not used, the fit is as before and a warning says so.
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

        with caplog.at_level("WARNING"):
            search.fit(model=model, analysis=Analysis(use_jax=True))
        assert "not valid" in caplog.text

        # With one scale for both it is a ball still.
        assert isinstance(
            search.clipper_for_model(make_model()), af.ClipperPriorBoxJoint
        )
