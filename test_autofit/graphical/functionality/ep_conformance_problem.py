"""
The problem the EP conformance suite solves (``test_ep_conformance.py``), and its answer.

Each factor has a Gaussian likelihood of one parameter shared by every factor, and of one
parameter of its own. The shared posterior and the evidence are known by quadrature, from
prior densities written with ``scipy`` rather than with ``autofit``.
"""

from types import SimpleNamespace

import numpy as np
from scipy import stats
from scipy.stats import qmc

import autofit as af
import autofit.graphical as g
from autofit.graphical.expectation_propagation.factor_optimiser import (
    AbstractFactorOptimiser,
)
from autofit.graphical.mean_field import MeanField
from autofit.graphical.utils import Status
from autofit.messages.composed_transform import TransformedMessage

#: Constructor arguments and reference distribution of each prior family. A new prior
#: class must be added here: ``test_every_prior_is_covered`` fails until it is.
PRIORS = {
    af.UniformPrior: ((0.0, 2.5), stats.uniform(0.0, 2.5)),
    af.LogUniformPrior: ((1e-2, 1e2), stats.loguniform(1e-2, 1e2)),
    af.GaussianPrior: ((1.0, 0.5), stats.norm(1.0, 0.5)),
    af.TruncatedGaussianPrior: (
        (1.0, 0.5, 0.0, 2.0),
        stats.truncnorm(-2.0, 2.0, 1.0, 0.5),
    ),
    af.LogGaussianPrior: ((0.0, 0.5), stats.lognorm(0.5)),
}

#: (mean, sigma) of each factor's likelihood of the shared parameter. The second is wider
#: than the cavity the first gives it.
LIKELIHOODS = ((1.6, 0.2), (1.2, 0.4), (1.5, 0.6))

#: Posterior of each factor's own parameter, under its U(0, 10) prior.
OWN_MEAN, OWN_SIGMA = 5.0, 1.0


class SharedGaussian(af.Analysis):
    def __init__(self, mean, sigma, use_jax=False):
        super().__init__(use_jax=use_jax)
        self.mean = mean
        self.sigma = sigma

    def log_likelihood(self, centre, sigma):
        return (
            -0.5 * ((centre - self.mean) / self.sigma) ** 2
            - 0.5 * ((sigma - OWN_MEAN) / OWN_SIGMA) ** 2
        )

    def log_likelihood_function(self, instance):
        return self.log_likelihood(instance.centre, instance.sigma)


class CubeSearch(AbstractFactorOptimiser):
    """
    A deterministic stand-in for a nested sampler: a low-discrepancy unit cube, mapped as
    Nautilus maps it, weighted by the likelihood and projected.
    """

    def optimise(self, factor_approx, status=Status()):
        factor = factor_approx.factor
        model = factor.prior_model.mapper_from_prior_arguments(
            {
                prior: prior.with_message(message)
                for prior, message in factor_approx.cavity_dist.arguments.items()
            }
        )
        priors = model.priors_ordered_by_id
        cube = qmc.Sobol(len(priors), seed=1).random_base2(13)
        samples = dict(zip(priors, af.PriorVectorized(model=model)(cube).T))
        log_likelihoods = factor.analysis.log_likelihood(
            samples[model.centre], samples[model.sigma]
        )
        return (
            MeanField.from_priors(
                [prior.project(x, log_likelihoods) for prior, x in samples.items()],
                log_norm=np.log(np.mean(np.exp(log_likelihoods))),
            ),
            status,
        )


def factor_graph_from(prior_cls, n_factors=2, use_jax=False):
    """
    Returns
    -------
    The factor graph and the prior its factors share.
    """
    shared = prior_cls(*PRIORS[prior_cls][0])
    factors = []
    for mean, sigma in LIKELIHOODS[:n_factors]:
        model = af.Model(af.ex.Gaussian, centre=shared, normalization=1.0)
        model.sigma = af.UniformPrior(0.0, 10.0)
        factors.append(
            g.AnalysisFactor(model, analysis=SharedGaussian(mean, sigma, use_jax))
        )
    return g.FactorGraphModel(*factors), shared


def exact_from(prior_cls, n_factors=2):
    """
    Mean and width of the shared posterior and the log evidence, by quadrature.
    """
    reference = PRIORS[prior_cls][1]
    x = np.linspace(max(reference.ppf(0.0), -3.0), min(reference.ppf(1.0), 6.0), 200001)
    density = reference.pdf(x) * np.exp(
        sum(-0.5 * ((x - m) / s) ** 2 for m, s in LIKELIHOODS[:n_factors])
    )
    integral = np.trapezoid(density, x)
    mean = np.trapezoid(x * density, x) / integral
    variance = np.trapezoid((x - mean) ** 2 * density, x) / integral
    own_evidence = np.log(np.sqrt(2.0 * np.pi) * OWN_SIGMA / 10.0)
    return SimpleNamespace(
        mean=mean,
        sigma=np.sqrt(variance),
        log_evidence=np.log(integral) + n_factors * own_evidence,
    )


def run_ep(optimiser, prior_cls, n_factors=2, use_jax=False, max_steps=3):
    """
    Mean and width of the shared parameter, and of each factor's own, after EP.

    The shared moments are those of the message in the physical value, from its
    quantiles, because the moments of a transformed message are approximate.
    """
    factor_graph_model, shared = factor_graph_from(prior_cls, n_factors, use_jax)
    approx = g.EPOptimiser(
        factor_graph_model.graph,
        default_optimiser=optimiser,
        ep_history=af.EPHistory(kl_tol=None, evidence_tol=None),
    ).run(factor_graph_model.mean_field_approximation(), max_steps=max_steps)

    def moments(prior, message):
        posterior = prior.with_message(message)
        x = np.array([posterior.value_for(u) for u in (np.arange(2000) + 0.5) / 2000])
        return float(x.mean()), float(x.std())

    mean, sigma = moments(shared, approx.mean_field[shared])
    return SimpleNamespace(
        mean=mean,
        sigma=sigma,
        own=[moments(p, m) for p, m in approx.mean_field.items() if p != shared],
        log_evidence=approx.log_evidence,
    )


class Distribution:
    def __init__(self, prior):
        """
        The distribution a prior's message describes, written with ``scipy`` so that it
        shares no code with the transforms and densities it checks.
        """
        message = prior.message
        if isinstance(message, TransformedMessage):
            base = message.base_message
            self._base = stats.norm(float(base.mean), float(base.sigma))
        elif isinstance(prior, af.TruncatedGaussianPrior):
            mean, sigma = float(message.mean), float(message.sigma)
            lower, upper = prior.lower_limit, prior.upper_limit
            self._base = stats.truncnorm(
                (lower - mean) / sigma, (upper - mean) / sigma, mean, sigma
            )
        else:
            self._base = stats.norm(float(message.mean), float(message.sigma))

        # ``to_value`` takes the base variable to the parameter; ``to_base`` inverts it
        # and returns log |d base / d value| with it.
        if isinstance(prior, (af.UniformPrior, af.LogUniformPrior)):
            log = isinstance(prior, af.LogUniformPrior)
            lower, upper = prior.lower_limit, prior.upper_limit
            if log:
                lower, upper = np.log(lower), np.log(upper)
            width = upper - lower

            def to_value(z):
                y = lower + width * stats.norm.cdf(z)
                return np.exp(y) if log else y

            def to_base(x):
                y = np.log(x) if log else x
                z = stats.norm.ppf((y - lower) / width)
                jacobian = -np.log(width) - stats.norm.logpdf(z)
                return z, jacobian - np.log(x) if log else jacobian

        elif isinstance(prior, af.LogGaussianPrior):

            def to_value(z):
                return np.exp(z)

            def to_base(x):
                return np.log(x), -np.log(x)

        else:

            def to_value(z):
                return z

            def to_base(x):
                return x, 0.0

        self._to_value, self._to_base = to_value, to_base

    def quantile(self, unit):
        return self._to_value(self._base.ppf(unit))

    def logpdf(self, x):
        z, log_jacobian = self._to_base(x)
        return self._base.logpdf(z) + log_jacobian

    def cdf(self, x):
        return self._base.cdf(self._to_base(x)[0])
