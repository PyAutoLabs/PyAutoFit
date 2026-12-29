"""
Prior-exit coverage: which searches can put a point outside prior support, and what
stops them (PyAutoFit#1888).

The MAP / posterior objective carries ``sum(log_prior)``, and a ``UniformPrior`` is
``-inf`` outside its box, so any search that proposes points in PHYSICAL space can
land on a non-finite objective the moment one coordinate leaves the box. The
clipper campaign measured this on ``MultiStartProdigy`` only; this module is the
audit of every registered search. Each row of the table below is checked by a test
here or by the existing test it names, so "immune" is enforced, not assumed. The
registry-completeness test fails when a search is added without a row.

=====================  =========  ==============================================  ========
search                 exit       mitigated by                                    status
=====================  =========  ==============================================  ========
DynestyStatic          no         proposes in the unit cube; the prior            enforced
DynestyDynamic                    transform maps every proposal into the box
Nautilus
Emcee, Zeus            proposed   rejection: the log posterior is ``-inf``        enforced
                                  outside the box, so the move is never accepted
SMC                    proposed   rejection: ``log_prior_z`` is ``-inf`` outside  enforced
                                  the box (blackjax tempers prior + likelihood)
NSS                    proposed   rejection: ``logprior_fn`` is ``-inf`` outside  enforced
                                  the box, so the slice never accepts it
Drawer                 no         draws from the prior and never steps            enforced
LBFGS                  yes        opt-in ``ClipperPriorBox`` -> scipy ``Bounds``  enforced
                                  (``test_clipper.py::TestSearchWiring``);        (opt-in)
                                  default: the ``+inf`` objective wall (#1489)
BFGS                   yes        cannot take bounds: a clipper raises            refused
                                  (``test_clipper.py::TestSearchWiring``);
                                  default: the ``+inf`` objective wall only
MultiStartAdam         yes        default ``ClipperNone``: the lane goes          exposed
MultiStartADABelief               non-finite (a value-NaN lane-step) and is       by
MultiStartLion                    discarded; opt-in ``ClipperPriorBox``           default
MultiStartProdigy                 projects every step back (enforced), or
                                  ``BijectorLogit`` steps in logit space so the
                                  box is unreachable (enforced)
BlackJAXNUTS           yes        none: a ``-inf`` log posterior is a             out of
                                  divergence that the sampler rejects, not a      scope
                                  dead lane -- a different mechanism
=====================  =========  ==============================================  ========

A model with a class that declares a ball (``__model_ball_constraints__``) is a separate
matter: MultiStart then clips to the box and the ball by default, and BFGS and LBFGS have
a penalty beyond the ball (``test_valid_models.py``).

The defaults are not changed here (that is phase 3 of the prior-support work); the
tests below pin the mechanisms the table relies on.
"""

import importlib.util

import numpy as np
import pytest

import autofit as af
from autofit.non_linear.bijector import BijectorLogit
from autofit.non_linear.clipper import ClipperNone, ClipperPriorBox
from autofit.non_linear.search import capabilities as cap
from autofit.non_linear.search import registry

pytestmark = pytest.mark.filterwarnings("ignore::FutureWarning")

requires_jax = pytest.mark.skipif(
    importlib.util.find_spec("jax") is None
    or importlib.util.find_spec("optax") is None,
    reason="requires jax + optax (installed via the [optional] extras)",
)

UNIT_CUBE = ("DynestyStatic", "DynestyDynamic", "Nautilus")
REJECTION_BY_LOG_POSTERIOR = ("Emcee", "Zeus")
REJECTION_BY_LOG_PRIOR = ("SMC", "NSS")
NEVER_STEPS = ("Drawer",)
SCIPY = ("LBFGS", "BFGS")
MULTI_START = (
    "MultiStartAdam",
    "MultiStartADABelief",
    "MultiStartLion",
    "MultiStartProdigy",
)
OUT_OF_SCOPE = ("BlackJAXNUTS",)

COVERAGE = (
    UNIT_CUBE
    + REJECTION_BY_LOG_POSTERIOR
    + REJECTION_BY_LOG_PRIOR
    + NEVER_STEPS
    + SCIPY
    + MULTI_START
    + OUT_OF_SCOPE
)

LOWER, UPPER = -5.0, 5.0
#: The likelihood peaks here, outside the box, so a search that follows the
#: likelihood is driven into the wall.
PEAK = 20.0
OUTSIDE = np.array([PEAK, PEAK])


def _search_class(name):
    return registry.entry(name).resolve()


def _box_model():
    model = af.Model(af.m.MockClassx2)
    model.one = af.UniformPrior(lower_limit=LOWER, upper_limit=UPPER)
    model.two = af.UniformPrior(lower_limit=LOWER, upper_limit=UPPER)
    return model


class _PeakOutsideBoxAnalysis(af.Analysis):
    """A Gaussian log-likelihood peaked at (PEAK, PEAK), finite everywhere, written
    through ``self._xp`` so it is JAX-traceable under ``use_jax=True``."""

    def log_likelihood_function(self, instance):
        xp = self._xp
        values = xp.asarray([instance.one, instance.two])
        return -0.5 * xp.sum((values - PEAK) ** 2)


def test__every_registered_search_has_a_coverage_row():
    """
    A new search must take a position on prior exit: add it to the table and to
    one of the groups above, with a test for its mechanism.
    """
    registered = sorted(e.name for e in registry.entries())

    assert sorted(COVERAGE) == registered
    assert len(set(COVERAGE)) == len(COVERAGE)


@pytest.mark.parametrize("name", COVERAGE)
def test__coordinate_space_matches_the_row(name):
    """
    Only the unit-cube rows are immune by construction; every other search
    proposes PHYSICAL points and relies on the mechanism its row names.
    """
    space = _search_class(name).objective_target.space

    if name in UNIT_CUBE:
        assert space == cap.CoordinateSpace.UNIT_CUBE
    else:
        assert space == cap.CoordinateSpace.PHYSICAL


@pytest.mark.parametrize(
    "unit_vector", [[0.0, 0.0], [1.0, 1.0], [0.0, 1.0], [0.5, 0.999999]]
)
def test__unit_cube_rows__every_unit_vector_maps_inside_the_box(unit_vector):
    vector = np.asarray(_box_model().vector_from_unit_vector(unit_vector))

    assert np.all(vector >= LOWER)
    assert np.all(vector <= UPPER)


@pytest.mark.parametrize("name", REJECTION_BY_LOG_POSTERIOR)
def test__mcmc_rows__the_backend_sees_minus_inf_outside_the_box(name):
    """
    Emcee and Zeus accept a move with probability ``exp(new - old)``; a ``-inf``
    log posterior is never accepted, so the walker stays where it was. This pins
    that the figure of merit they are handed really is ``-inf`` outside the box
    even though the likelihood there is finite (and larger).
    """
    search = _search_class(name)()
    fitness = search.make_fitness(
        analysis=_PeakOutsideBoxAnalysis(use_jax=False), model=_box_model()
    )

    assert fitness.fom_is_log_likelihood is False
    assert fitness.call_wrap(OUTSIDE) == -np.inf
    assert np.isfinite(fitness.call_wrap(np.array([0.0, 0.0])))


@requires_jax
def test__blackjax_rejection_rows__the_log_prior_is_minus_inf_outside_the_box():
    """
    SMC (``log_prior_z``) and NSS (``logprior_fn``) both build their log prior from
    ``model.log_prior_list_from_vector(xp=jnp)``; ``-inf`` there is what rejects an
    out-of-box proposal.
    """
    import jax.numpy as jnp

    model = _box_model()

    outside = sum(model.log_prior_list_from_vector(vector=jnp.asarray(OUTSIDE), xp=jnp))
    inside = sum(model.log_prior_list_from_vector(vector=jnp.asarray([0.0, 0.0]), xp=jnp))

    assert float(outside) == -np.inf
    assert np.isfinite(float(inside))


def test__drawer_row__draws_only_from_the_prior():
    """Drawer has no step rule: every point is a prior draw, hence in the box."""
    model = _box_model()
    search = af.Drawer(total_draws=20)

    points, _, _ = search.initializer.samples_from_model(
        total_points=20,
        model=model,
        fitness=search.make_fitness(
            analysis=_PeakOutsideBoxAnalysis(use_jax=False), model=model
        ),
        paths=af.DirectoryPaths(),
        n_cores=1,
    )

    points = np.asarray(points)
    assert np.all(points >= LOWER) and np.all(points <= UPPER)


@pytest.mark.parametrize("name", SCIPY + MULTI_START)
def test__point_rows__prior_support_enforcement_is_opt_in(name):
    """The point-estimate searches default to ``ClipperNone``: no default is
    flipped by this audit."""
    assert isinstance(_search_class(name)().clipper, ClipperNone)


def _fit_multi_start(name, **kwargs):
    search_cls = _search_class(name)
    learning_rate = None if name == "MultiStartProdigy" else 0.5
    search = search_cls(
        n_starts=4,
        n_steps=40,
        seed=0,
        learning_rate=learning_rate,
        convergence=af.MultiStartGradientConvergence(check_for_convergence=False),
        **kwargs,
    )
    result = search.fit(
        model=_box_model(), analysis=_PeakOutsideBoxAnalysis(use_jax=True)
    )
    return result.search_internal


@requires_jax
def test__multi_start_row__default_clipper_none_lets_lanes_leave_the_box():
    """
    The exposure itself: with nothing holding the lanes in, the likelihood drives
    them out of the box and every out-of-box lane-step is a value-NaN (the
    ``-inf`` prior term), counted and discarded.
    """
    internal = _fit_multi_start("MultiStartAdam")

    assert internal["n_value_nan_lane_steps"] > 0
    assert internal["n_clipped_lane_steps"] == 0


@requires_jax
@pytest.mark.parametrize("name", MULTI_START)
def test__multi_start_row__clipper_prior_box_keeps_every_lane_inside(name):
    """
    With ``ClipperPriorBox`` no lane-step is lost to the prior, the clipper
    demonstrably fired (zero clips would mean the arm never exercised it), and
    every final position is in the box.
    """
    internal = _fit_multi_start(name, clipper=ClipperPriorBox())

    params = np.asarray(internal["params"])
    assert internal["n_clipped_lane_steps"] > 0
    assert internal["n_value_nan_lane_steps"] == 0
    assert np.all(params >= LOWER) and np.all(params <= UPPER)


@requires_jax
def test__multi_start_row__logit_bijector_makes_the_box_unreachable():
    """
    The third lever: stepping in ``logit`` space maps every step back into the
    open box, so no lane leaves and nothing needs clipping.
    """
    internal = _fit_multi_start("MultiStartAdam", bijector=BijectorLogit())

    params = np.asarray(internal["params"])
    assert internal["n_value_nan_lane_steps"] == 0
    assert internal["n_clipped_lane_steps"] == 0
    assert np.all(params >= LOWER) and np.all(params <= UPPER)
