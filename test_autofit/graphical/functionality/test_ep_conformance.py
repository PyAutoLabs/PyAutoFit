"""
EP conformance suite, fast tier: every prior family with every search (PyAutoFit#1868).

Two EP bugs survived for over a year because the tests paired Gaussian priors with
Dynesty (PyAutoFit#1861). This suite covers every pair, in two parts:

- **The search samples the cavity.** Each search is given one factor holding all five
  prior families, each with a cavity far from its prior. What the search hands its backend
  (the unit-cube transform, or the log density) is compared with that cavity, written
  independently with ``scipy``.
- **EP finds the answer.** A deterministic stand-in search and the Laplace optimiser solve
  a problem whose answer is known by quadrature, for every family.

Real searches run against the same problem in ``autofit_workspace_test``
(``scripts/graphical/ep_conformance``).

A combination EP cannot support must raise, never return a wrong answer. Known failures
are strict xfails naming their issue, so a fix has to remove the marker.

A new search or prior class fails ``test_every_search_is_covered`` or
``test_every_prior_is_covered`` until it has an entry here. On the CI leg without JAX only
a search that declares ``jax_use="required"`` is skipped.
"""

import importlib.util
import logging
from functools import lru_cache
from types import SimpleNamespace

import numpy as np
import pytest

import autofit as af
import autofit.graphical as g
from autofit.mapper.prior.abstract import Prior
from autofit.non_linear.search.registry import entries, entry

from .ep_conformance_problem import (
    OWN_MEAN,
    OWN_SIGMA,
    PRIORS,
    CubeSearch,
    Distribution,
    exact_from,
    factor_graph_from,
    run_ep,
)

PRIOR_PARAMS = [pytest.param(cls, id=cls.__name__) for cls in PRIORS]

# --- what each search hands its backend --------------------------------------------------


class _Seen(BaseException):
    """
    Carries what a search handed its backend, and stops the search there. A
    ``BaseException``, so that no ``except Exception`` on the way out swallows it.
    """

    def __init__(self, **kwargs):
        super().__init__()
        self.__dict__.update(kwargs)


def _unit_cube_transform(monkeypatch, name, cls):
    """
    The nested samplers that work in the unit cube: the transform given to the sampler.
    """

    def stop(*args, prior=None, prior_transform=None, ptform_args=(), **kwargs):
        if prior is not None:
            raise _Seen(transform=prior)
        raise _Seen(
            transform=lambda cube: np.array(
                [prior_transform(np.array(row), *ptform_args) for row in cube]
            )
        )

    def no_checkpoint(*args, **kwargs):
        raise FileNotFoundError

    stop.restore = no_checkpoint

    sampler = {
        "Nautilus": "nautilus.Sampler",
        "DynestyStatic": "dynesty.NestedSampler",
        "DynestyDynamic": "dynesty.dynesty.DynamicNestedSampler",
    }[name]
    monkeypatch.setattr(sampler, stop)


def _log_posterior(monkeypatch, name, cls):
    """
    The MCMC searches: the figure of merit, less the likelihood, and the start points.
    """

    def stop(self, ctx):
        points, _ = ctx.start_points(20)

        def log_prior(x):
            likelihood = ctx.fitness.analysis.log_likelihood(x)
            return float(ctx.fitness.call(x)) - float(likelihood)

        raise _Seen(log_prior=log_prior, points=points)

    monkeypatch.setattr(cls, "run", stop)


def _blackjax_prior(monkeypatch, name, cls):
    """
    NSS and SMC: the prior density and the initial points given to blackjax. SMC works in
    coordinates scaled by the prior, which are undone here.
    """
    import blackjax

    attribute = {"NSS": "nss", "SMC": "adaptive_tempered_smc"}[name]
    models = []
    original_run = cls.run

    def run(self, ctx):
        models.append(ctx.model)
        return original_run(self, ctx)

    def algorithm(*args, logprior_fn, **kwargs):
        shift, scales = 0.0, 1.0
        if name == "SMC":
            from autofit.non_linear.search.mcmc.blackjax.smc.search import (
                prior_scales_from,
            )

            model = models[-1]
            scales = prior_scales_from(model)
            shift = np.array(
                [Distribution(p).quantile(0.5) for p in model.priors_ordered_by_id]
            )

        def init(particles):
            raise _Seen(
                log_prior=lambda x: float(logprior_fn((x - shift) / scales)),
                points=shift + scales * np.asarray(particles),
            )

        return SimpleNamespace(init=init, step=None)

    monkeypatch.setattr(cls, "run", run)
    monkeypatch.setattr(blackjax, attribute, algorithm)


#: How to see the prior each supported search uses.
SUPPORTED = {
    "Emcee": _log_posterior,
    "Zeus": _log_posterior,
    "BlackJAXNUTS": _log_posterior,
    "SMC": _blackjax_prior,
    "DynestyStatic": _unit_cube_transform,
    "DynestyDynamic": _unit_cube_transform,
    "Nautilus": _unit_cube_transform,
    "NSS": _blackjax_prior,
}

#: Searches that return one point. A point has no width to give EP, so EP must refuse them.
UNSUPPORTED = (
    "Drawer",
    "BFGS",
    "LBFGS",
    "MultiStartAdam",
    "MultiStartADABelief",
    "MultiStartLion",
    "MultiStartProdigy",
)


def test_every_search_is_covered():
    registered = {search.name for search in entries()}

    assert registered == {*SUPPORTED, *UNSUPPORTED}


def test_every_prior_is_covered():
    def subclasses(cls):
        for subclass in cls.__subclasses__():
            yield subclass
            yield from subclasses(subclass)

    defined = {
        cls for cls in subclasses(Prior) if cls.__module__.startswith("autofit.")
    }

    assert defined == set(PRIORS)


def _skip_without_jax(name):
    search = entry(name)
    if search.capabilities["jax_use"] != "required":
        return
    missing = [m for m in search.requires if importlib.util.find_spec(m) is None]
    if missing:
        pytest.skip(
            f"{name} declares jax_use='required' and {missing} is not installed"
        )


class _WeakAnalysis(af.Analysis):
    """
    A likelihood that varies, as start points need it to, but slowly.
    """

    def log_likelihood(self, vector):
        return -1e-3 * sum(x**2 for x in vector)

    def log_likelihood_function(self, instance):
        return self.log_likelihood([getattr(instance, cls.__name__) for cls in PRIORS])


def _factor_approximation(use_jax):
    """
    One factor over all five families, each with a cavity about 0.8 prior widths from its
    prior's median and a few percent as wide, so that the prior cannot pass for it.
    """
    priors = [cls(*arguments) for cls, (arguments, _) in PRIORS.items()]
    model = af.Collection(**{type(prior).__name__: prior for prior in priors})
    factor = g.AnalysisFactor(model, analysis=_WeakAnalysis(use_jax=use_jax))
    approx = g.FactorGraphModel(factor).mean_field_approximation()
    factor_approx = approx.factor_approximation(factor)

    for prior in priors:
        displaced = prior.project(
            samples=np.array([prior.value_for(unit) for unit in (0.77, 0.79, 0.81)]),
            log_weight_list=np.zeros(3),
        )
        factor_approx.cavity_dist[prior] = displaced.message

    cavity = [prior.with_message(factor_approx.cavity_dist[prior]) for prior in priors]
    return factor_approx, [
        Distribution(prior) for prior in sorted(cavity, key=lambda prior: prior.id)
    ]


@pytest.mark.parametrize("name", SUPPORTED)
def test_search_samples_the_cavity(name, monkeypatch):
    _skip_without_jax(name)
    monkeypatch.setenv("PYAUTO_TEST_MODE", "1")

    cls = entry(name).resolve()
    use_jax = entry(name).capabilities["jax_use"] == "required"
    factor_approx, cavity = _factor_approximation(use_jax)
    SUPPORTED[name](monkeypatch, name, cls)

    with pytest.raises(_Seen) as info:
        cls().optimise(factor_approx)
    seen = info.value

    units = np.random.default_rng(1).uniform(0.02, 0.98, size=(20, len(cavity)))
    values = np.array([[d.quantile(u) for d, u in zip(cavity, row)] for row in units])

    if hasattr(seen, "transform"):
        assert np.array(seen.transform(units.copy())) == pytest.approx(values, rel=1e-5)
        return

    density = np.array(
        [sum(d.logpdf(x) for d, x in zip(cavity, row)) for row in values]
    )
    log_prior = np.array([seen.log_prior(row) for row in values])
    assert log_prior - log_prior[0] == pytest.approx(density - density[0], abs=1e-2)

    for distribution, points in zip(cavity, np.asarray(seen.points).T):
        assert len(points) > 1
        assert np.all(distribution.cdf(points) > 1e-6)
        assert np.all(distribution.cdf(points) < 1.0 - 1e-6)


# --- EP against the known answer -----------------------------------------------------------


@pytest.mark.parametrize("n_factors", [2, 3])
@pytest.mark.parametrize("prior_cls", PRIOR_PARAMS)
def test_ep_finds_the_exact_posterior(prior_cls, n_factors):
    """
    The unshared parameters keep their priors over the sweeps: losing one changes their
    posterior, and the evidence.
    """
    ep = run_ep(CubeSearch(), prior_cls, n_factors)
    exact = exact_from(prior_cls, n_factors)

    assert ep.mean == pytest.approx(exact.mean, abs=0.02 * exact.sigma)
    assert ep.sigma == pytest.approx(exact.sigma, rel=0.02)
    assert ep.log_evidence == pytest.approx(exact.log_evidence, abs=0.02)
    assert len(ep.own) == n_factors
    for mean, sigma in ep.own:
        assert mean == pytest.approx(OWN_MEAN, abs=0.02)
        assert sigma == pytest.approx(OWN_SIGMA, rel=0.05)


def _known_failure(*values, prompt):
    """
    A case that is wrong today: ``prompt`` is its bug prompt in PyAutoMind.
    """
    return pytest.param(
        *values,
        marks=pytest.mark.xfail(strict=True, reason=f"PyAutoFit#1868, {prompt}"),
    )


@lru_cache(maxsize=None)
def _laplace(prior_cls, projection):
    return run_ep(af.LaplaceOptimiser(projection=projection), prior_cls)


@pytest.mark.parametrize("projection", ["mode", "moments"])
@pytest.mark.parametrize("prior_cls", PRIOR_PARAMS)
def test_laplace_finds_the_posterior(prior_cls, projection):
    """
    Looser than above, because Laplace is an approximation. It is made in the prior's base
    space, where the curvature at the mode gives a uniform-prior width of 0.94, not 1. The
    mean of the log-space families is 0.17 widths high.
    """
    ep = _laplace(prior_cls, projection)
    exact = exact_from(prior_cls)

    assert ep.mean == pytest.approx(exact.mean, abs=0.2 * exact.sigma)
    assert ep.sigma == pytest.approx(exact.sigma, rel=0.05)
    for mean, sigma in ep.own:
        assert mean == pytest.approx(OWN_MEAN, abs=0.02)
        assert sigma == pytest.approx(OWN_SIGMA, rel=0.08)


@pytest.mark.parametrize(
    "prior_cls, projection",
    [(cls, "mode") for cls in PRIORS]
    + [(cls, "moments") for cls in PRIORS if cls is not af.TruncatedGaussianPrior]
    + [
        _known_failure(
            af.TruncatedGaussianPrior,
            "moments",
            prompt="ep_moments_inner_transform_jacobian",
        )
    ],
)
def test_laplace_evidence(prior_cls, projection):
    assert _laplace(prior_cls, projection).log_evidence == pytest.approx(
        exact_from(prior_cls).log_evidence, abs=0.15
    )


# --- combinations EP cannot support ----------------------------------------------------------


@pytest.mark.parametrize("name", UNSUPPORTED)
def test_maximum_likelihood_search_is_refused(name, monkeypatch):
    """
    The refusal has to leave ``EPOptimiser``. ``factor_step`` catches a ``ValueError`` or
    ``RuntimeError`` as one failed update and carries on, so neither would do.
    """
    _skip_without_jax(name)
    monkeypatch.setenv("PYAUTO_TEST_MODE", "1")
    use_jax = entry(name).capabilities["jax_use"] == "required"

    with pytest.raises(af.exc.SearchException):
        run_ep(entry(name).resolve()(), af.UniformPrior, use_jax=use_jax, max_steps=1)


def _two_factor_graph(*optimisers):
    return g.FactorGraphModel(
        *(
            g.AnalysisFactor(
                af.Model(af.ex.Gaussian),
                analysis=af.ex.Analysis(data=np.ones(10), noise_map=np.ones(10)),
                optimiser=optimiser,
            )
            for optimiser in optimisers
        )
    )


def test_maximum_likelihood_search_on_one_factor_is_refused(output_directory):
    """
    Refused before anything is written, so a corrected run starts from an empty folder.
    """
    graph = _two_factor_graph(None, af.LBFGS())

    with pytest.raises(af.exc.SearchException, match="LBFGS cannot fit the factor"):
        graph.optimise(af.DynestyStatic(), paths=af.DirectoryPaths(name="refused"))

    assert not list(output_directory.rglob("graph.info"))


def test_unused_maximum_likelihood_default_is_accepted():
    graph = _two_factor_graph(af.DynestyStatic(), af.DynestyStatic()).graph

    g.EPOptimiser(
        graph,
        default_optimiser=af.LBFGS(),
        factor_optimisers={
            factor: factor.optimiser
            for factor in graph.factors
            if getattr(factor, "optimiser", None)
        },
        paths=False,
    )


def test_no_total_evidence_from_mcmc(monkeypatch):
    """
    An MCMC factor search estimates no evidence, so EP must not report a number for it:
    ``None``, ``nan`` or an error will do.
    """
    monkeypatch.setenv("PYAUTO_TEST_MODE", "1")

    try:
        log_evidence = run_ep(af.Emcee(), af.UniformPrior, max_steps=1).log_evidence
    except af.exc.SearchException:
        return

    assert log_evidence is None or np.isnan(log_evidence)


def test_no_total_evidence_when_one_factor_search_gives_none(monkeypatch, caplog):
    """
    One factor without an evidence is enough to leave the total undefined, even where the
    other factor's search estimates one. The factor is named, and the user told once.
    """
    monkeypatch.setenv("PYAUTO_TEST_MODE", "1")

    factor_graph_model, _ = factor_graph_from(af.UniformPrior, 2, False)
    mcmc_factor = factor_graph_model.model_factors[1]

    with caplog.at_level(logging.WARNING):
        approx = g.EPOptimiser(
            factor_graph_model.graph,
            default_optimiser=CubeSearch(),
            factor_optimisers={mcmc_factor: af.Emcee()},
            ep_history=af.EPHistory(kl_tol=None, evidence_tol=None),
        ).run(factor_graph_model.mean_field_approximation(), max_steps=2)

    assert np.isnan(approx.log_evidence)
    assert approx.nonfinite_evidence_terms == {
        f"factor '{mcmc_factor.name}' log_norm": "nan"
    }
    warned = [r for r in caplog.records if "EP log evidence" in r.getMessage()]
    assert len(warned) == 1
    assert "estimates no evidence" in warned[0].getMessage()


def test_missing_evidence_is_warned_once_over_many_factors(monkeypatch, caplog):
    monkeypatch.setenv("PYAUTO_TEST_MODE", "1")

    with caplog.at_level(logging.WARNING):
        run_ep(af.Emcee(), af.UniformPrior, n_factors=3, max_steps=1)

    warned = [r for r in caplog.records if "EP log evidence" in r.getMessage()]
    assert len(warned) == 1
