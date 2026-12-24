"""
Property-based correctness sweep over every concrete ``Prior`` subclass (#1497).

Phase 3 of the priors/messages census (hub #1331): the nine confirmed bugs from
the audit are fixed and locked pointwise by ``test_priors_messages_fixes_1331.py``
and ``test_prior_width_safety.py``; the properties here are the *general* form of
those checks, parametrised over every prior family, so the next latent math bug
of the same shape fails CI instead of surviving for years:

- P1 ``value_for`` is the inverse CDF (would catch inverse-CDF errors).
- P2 the normalised log prior integrates to 1, locking the #1331 Option A
  contract: ``log_prior_from_value`` drops constants, ``log_normalisation()``
  recovers them (would catch the TruncatedNormal log-partition bug, #1331-04).
- P3 the ``log_prior_from_value`` gradient matches the message-density gradient
  (constants cancel — would catch the LogUniform sign-convention bug, #1266).
- P4 ``with_limits`` constructs for every family with its documented semantics
  (would catch the LogGaussian ``with_limits`` crash, #1331-01).
- P5 ``from_mode(mode, variance)`` reproduces mean and variance at variance != 1
  discriminating points (would catch the Gamma ``from_mode`` inversion, #1331-D3).
- P7 the message support survives ``**`` (would catch the truncation limits
  lost on natural-parameter operations, #1559).

House rule: library-level property tests stay NumPy-only; EP-level integration
coverage lives with the EP framework review and complements this file.
"""
import numpy as np
import pytest
from scipy.integrate import quad

import autofit as af
from autofit.messages.beta import BetaMessage
from autofit.messages.gamma import GammaMessage
from autofit.messages.normal import NormalMessage
from autofit.messages.truncated_normal import TruncatedNormalMessage


def all_priors():
    """
    Every concrete Prior family, two parameterisations each where the family
    has enough freedom to make that meaningful.

    Skipped deliberately: TuplePrior (container, not a density), Constant
    (point mass), DeferredArgument (not a density).
    """
    return [
        af.UniformPrior(lower_limit=0.0, upper_limit=1.0),
        af.UniformPrior(lower_limit=-3.0, upper_limit=7.5),
        af.GaussianPrior(mean=0.0, sigma=1.0),
        af.GaussianPrior(mean=2.5, sigma=0.3),
        af.LogUniformPrior(lower_limit=0.01, upper_limit=100.0),
        af.LogGaussianPrior(mean=0.0, sigma=1.0),
        af.LogGaussianPrior(mean=1.0, sigma=0.5),
        af.TruncatedGaussianPrior(
            mean=0.0, sigma=1.0, lower_limit=-2.0, upper_limit=2.0
        ),
        af.TruncatedGaussianPrior(
            mean=1.0, sigma=0.5, lower_limit=0.0, upper_limit=3.0
        ),
    ]


def prior_id(prior):
    # Message reprs may contain process-local addresses, which make xdist
    # workers collect different node IDs. Configuration is stable across workers.
    parameters = ",".join(
        f"{name}={value}"
        for name, value in sorted(prior.dict().items())
        if name not in {"id", "type"}
    )
    return f"{type(prior).__name__}({parameters})"


def support_window(prior, tail=1e-11):
    """
    A finite integration window covering all but ``tail`` of the prior mass,
    for families whose support is infinite.
    """
    lo, hi = prior.limits
    if not np.isfinite(lo):
        lo = prior.value_for(tail)
    if not np.isfinite(hi):
        hi = prior.value_for(1.0 - tail)
    return float(lo), float(hi)


# === P1: value_for is the inverse CDF ===


@pytest.mark.parametrize("prior", all_priors(), ids=prior_id)
@pytest.mark.parametrize("unit", [0.01, 0.1, 0.3, 0.5, 0.7, 0.9, 0.99])
def test__value_for_is_inverse_cdf(prior, unit):
    x = prior.value_for(unit)
    assert float(prior.cdf(x)) == pytest.approx(unit, abs=1e-6)


# === P2: the normalised prior density integrates to 1 ===


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("prior", all_priors(), ids=prior_id)
def test__normalised_log_prior_integrates_to_one(prior):
    """
    Locks the #1331 Option A contract: ``log_prior_from_value`` returns the
    log density up to an additive constant and ``log_normalisation()`` is
    exactly that constant, so together they are the normalised density.
    """
    lo, hi = support_window(prior)
    log_norm = float(prior.log_normalisation())

    def pdf(x):
        return float(np.exp(prior.log_prior_from_value(x) + log_norm))

    integral, err = quad(pdf, lo, hi, limit=200)
    assert integral == pytest.approx(1.0, abs=max(err, 1e-3))


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("prior", all_priors(), ids=prior_id)
def test__logpdf_and_pdf_integrate_to_one(prior):
    """
    ``Prior.logpdf`` and ``Prior.pdf`` are the normalised density of the physical
    variable — the general form of the #1331-04 regression (TruncatedNormalMessage
    pdf integrated to 2.27 through the generic path) and of #1498 (the transform
    Jacobian was missing for uniform, log uniform and log gaussian priors).
    """
    lo, hi = support_window(prior)
    # Break the range at quantiles so that ``quad`` resolves the wide log supports.
    points = [prior.value_for(unit) for unit in (0.001, 0.05, 0.3, 0.7, 0.95, 0.999)]
    edges = [lo, *points, hi]

    for pdf in (lambda x: np.exp(prior.logpdf(x)), prior.pdf):
        integral = sum(
            quad(pdf, a, b, epsabs=1e-10, epsrel=1e-10, limit=200)[0]
            for a, b in zip(edges, edges[1:])
        )
        assert integral == pytest.approx(1.0, abs=1e-6)


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("prior", all_priors(), ids=prior_id)
def test__logpdf_of_replaced_message_integrates_to_one(prior):
    """
    Expectation propagation replaces a prior's message: ``logpdf`` must then be the
    normalised density of that message, not of the constructor arguments.
    """
    prior = prior.with_message(prior.message**2)
    edges = [prior.value_for(unit) for unit in (1e-9, 0.05, 0.5, 0.95, 1.0 - 1e-9)]

    integral = sum(
        quad(lambda x: np.exp(prior.logpdf(x)), a, b, epsabs=1e-10, limit=200)[0]
        for a, b in zip(edges, edges[1:])
    )
    assert integral == pytest.approx(1.0, abs=1e-6)


@pytest.mark.parametrize("prior", all_priors(), ids=prior_id)
def test__logpdf_array_matches_scalar(prior):
    xs = np.array([prior.value_for(unit) for unit in (0.1, 0.5, 0.9)])
    expected = [prior.logpdf(float(x)) for x in xs]

    assert prior.logpdf(xs) == pytest.approx(expected, rel=1e-12, abs=1e-12)
    assert prior.pdf(xs) == pytest.approx(np.exp(expected), rel=1e-12)


@pytest.mark.parametrize(
    "prior, at_lower, at_upper",
    [
        (af.UniformPrior(0.0, 2.0), np.log(0.5), np.log(0.5)),
        # The limits are large enough that a fixed 1e-14 nudge is rounded away.
        (af.UniformPrior(1000.0, 1002.0), np.log(0.5), np.log(0.5)),
        (
            af.LogUniformPrior(0.01, 100.0),
            -np.log(0.01 * np.log(1e4)),
            -np.log(100.0 * np.log(1e4)),
        ),
        (af.LogGaussianPrior(0.0, 1.0), -np.inf, None),
    ],
    ids=["uniform", "uniform_large_limits", "log_uniform", "log_gaussian"],
)
def test__logpdf_at_and_beyond_the_limits(prior, at_lower, at_upper):
    lower, upper = prior.limits

    assert prior.logpdf(lower) == pytest.approx(at_lower)
    assert prior.logpdf(lower - 1.0) == -np.inf
    assert prior.pdf(lower - 1.0) == 0.0
    if at_upper is not None:
        assert prior.logpdf(upper) == pytest.approx(at_upper)
        assert prior.logpdf(upper + 1.0) == -np.inf

    xs = np.array([lower - 1.0, lower])
    assert prior.logpdf(xs) == pytest.approx([-np.inf, at_lower])


@pytest.mark.parametrize(
    "prior",
    [
        af.UniformPrior(0.0, 2.0),
        af.LogUniformPrior(0.01, 100.0),
        af.LogGaussianPrior(1.0, 0.5),
    ],
    ids=prior_id,
)
def test__message_logpdf_keeps_the_base_space_convention(prior):
    """
    The expectation propagation internals evaluate ``message.logpdf``, a density of
    the base variable. Changing that convention is a separate decision (#1500), so
    the fix to ``Prior.logpdf`` must not leak into it.
    """
    message = prior.message
    x = np.asarray(prior.value_for(0.3))
    base, log_det = message._transform_det(x)

    assert message.logpdf(x) == message.base_message.logpdf(base)
    assert prior.logpdf(x) == pytest.approx(message.logpdf(x) + log_det)
    assert prior.logpdf(x) == pytest.approx(prior.factor(x))


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize(
    "message",
    [
        NormalMessage(0.5, 1.3),
        TruncatedNormalMessage(0.3, 1.1, -1.0, 2.5),
        GammaMessage(2.0, 1.5),
        BetaMessage(2.5, 3.5),
    ],
    ids=lambda m: type(m).__name__,
)
def test__generic_interface_pdf_integrates_to_one(message):
    """
    The generic exponential-family ``logpdf`` path (natural parameters +
    log_partition) must produce a normalised pdf for every direct message.
    Extends the ``check_dist_norm`` sweep to ``TruncatedNormalMessage`` —
    the exact exclusion that let #1331-04 survive.
    """
    # Some direct messages (e.g. GammaMessage) implement no inverse CDF, so an
    # infinite support is truncated at mean +/- 40 sigma — far beyond any mass
    # the 1e-3 integral tolerance could feel.
    lo, hi = message._support[0]
    mean, sigma = float(message.mean), float(np.sqrt(message.variance))
    if not np.isfinite(lo):
        lo = mean - 40.0 * sigma
    if not np.isfinite(hi):
        hi = mean + 40.0 * sigma

    integral, err = quad(
        lambda x: float(message.pdf(np.asarray(float(x)))), lo, hi, limit=200
    )
    assert integral == pytest.approx(1.0, abs=max(err, 1e-3))


# === P3: log_prior gradient matches the density gradient ===


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("prior", all_priors(), ids=prior_id)
@pytest.mark.parametrize("unit", [0.3, 0.5, 0.7])
def test__log_prior_gradient_matches_density_gradient(prior, unit):
    """
    ``log_prior_from_value`` and the physical density differ by a constant,
    so their gradients must agree everywhere. A sign or Jacobian slip in
    either path breaks this — exactly the #1266 LogUniform failure mode.
    """
    x = prior.value_for(unit)
    eps = 1e-6 * max(1.0, abs(x))

    grad_log_prior = (
        prior.log_prior_from_value(x + eps) - prior.log_prior_from_value(x - eps)
    ) / (2 * eps)
    grad_density = (
        prior.logpdf(x + eps) - prior.logpdf(x - eps)
    ) / (2 * eps)

    assert np.isclose(grad_log_prior, grad_density, rtol=1e-2, atol=1e-3)


# === P4: with_limits constructs with its documented semantics ===


@pytest.mark.parametrize("prior", all_priors(), ids=prior_id)
def test__with_limits_constructs_for_every_family(prior):
    """
    The general form of the #1331-01 regression: ``with_limits`` is the
    standard prior-passing entry point and must never crash.
    """
    new = prior.with_limits(0.5, 2.0)
    assert new is not None
    assert type(new) is type(prior)


@pytest.mark.parametrize(
    "prior, limits",
    [
        (af.UniformPrior(0.0, 1.0), (0.2, 0.8)),
        (af.UniformPrior(-3.0, 7.5), (-1.0, 5.0)),
        (af.LogUniformPrior(0.01, 100.0), (0.1, 10.0)),
        (
            af.TruncatedGaussianPrior(
                mean=0.0, sigma=1.0, lower_limit=-2.0, upper_limit=2.0
            ),
            (-1.0, 1.0),
        ),
        (
            af.TruncatedGaussianPrior(
                mean=1.0, sigma=0.5, lower_limit=0.0, upper_limit=3.0
            ),
            (0.5, 2.0),
        ),
    ],
)
def test__with_limits_hard_limit_families_hit_the_limits(prior, limits):
    lower, upper = limits
    new = prior.with_limits(lower, upper)
    assert new.value_for(1e-6) == pytest.approx(lower, abs=1e-3)
    assert new.value_for(1.0 - 1e-6) == pytest.approx(upper, abs=1e-3)


@pytest.mark.parametrize(
    "cls", [af.GaussianPrior, af.LogGaussianPrior], ids=lambda c: c.__name__
)
def test__with_limits_gaussian_families_centre_between_limits(cls):
    """
    Gaussian-family ``with_limits`` documents soft limits: a new prior centred
    between the limits with sigma equal to their separation. For LogGaussian
    the shipped #1331-01 fix drops the (unsupported) hard-limit kwargs, so the
    support stays (0, inf).
    """
    new = cls.with_limits(0.5, 2.5)
    assert new.mean == pytest.approx(1.5)
    assert new.sigma == pytest.approx(2.0)
    if cls is af.LogGaussianPrior:
        assert new.value_for(1e-6) > 0.0


# === P5: from_mode reproduces mean and variance ===


@pytest.mark.parametrize("cls", [NormalMessage, GammaMessage], ids=lambda c: c.__name__)
@pytest.mark.parametrize("mean, variance", [(2.0, 0.25), (2.0, 4.0), (0.7, 0.1)])
def test__from_mode_matches_mean_and_variance(cls, mean, variance):
    """
    Locks the #1331-D3 invariant: ``from_mode(m, V)`` matches mean and
    variance, consistently across the Normal and Gamma families. The
    variance != 1 points discriminate the corrected Gamma formula
    (alpha = m^2/V, beta = m/V) from the historical inverted one
    (alpha = 1 + m^2*V), which these points expose immediately.
    """
    message = cls.from_mode(np.asarray(mean), np.asarray(variance))
    assert float(message.mean) == pytest.approx(mean, rel=1e-6)
    assert float(message.variance) == pytest.approx(variance, rel=1e-6)


# === P6: the reported support matches the actual support ===


def interior_probes(prior):
    """
    Points that lie strictly inside the prior's *reported* ``limits``.

    Every one of them must have finite log prior. If a prior reports a box wider
    than its true support, some point in here falls in the gap and the density
    there is -inf -- which is precisely the shape of PyAutoFit#1526, where
    ``LogGaussianPrior`` reported (-inf, inf) for a support of (0, inf).
    """
    lo, hi = prior.limits
    probes = []

    if np.isfinite(lo) and np.isfinite(hi):
        width = hi - lo
        probes += [lo + 0.25 * width, lo + 0.5 * width, lo + 0.75 * width]
        probes += [lo + 1e-9 * width, hi - 1e-9 * width]
    elif np.isfinite(lo):
        probes += [lo + 1e-9, lo + 1.0, lo + 1e3]
    elif np.isfinite(hi):
        probes += [hi - 1e-9, hi - 1.0, hi - 1e3]
    else:
        probes += [-1e6, -1.0, 0.0, 1.0, 1e3]

    return probes


@pytest.mark.parametrize("prior", all_priors(), ids=prior_id)
def test__log_prior_is_finite_everywhere_inside_the_reported_limits(prior):
    """
    The general form of PyAutoFit#1526. A prior that reports a bound it does not
    actually have hands every consumer a licence to evaluate where the density is
    zero -- and for a strictly positive parameter, ``log(0)`` or a division by it
    is the failure that follows.
    """
    for value in interior_probes(prior):
        assert np.isfinite(
            prior.log_prior_from_value(value)
        ), f"{prior} reports limits {prior.limits} but log_prior({value}) is not finite"


@pytest.mark.parametrize("prior", all_priors(), ids=prior_id)
def test__log_prior_is_minus_inf_outside_the_reported_limits(prior):
    """
    The converse: the reported box must not be *narrower* than the support either.
    """
    lo, hi = prior.limits

    if np.isfinite(lo):
        assert prior.log_prior_from_value(lo - 1.0) == -np.inf
    if np.isfinite(hi):
        assert prior.log_prior_from_value(hi + 1.0) == -np.inf


@pytest.mark.parametrize("prior", all_priors(), ids=prior_id)
def test__strictness_flags_agree_with_the_density_at_the_bounds(prior):
    """
    A bound flagged strict must have zero density on it; a bound not flagged strict
    must have finite density on it. This is what lets a consumer clip onto a bound
    without a per-type switch -- ``ClipperPriorBox`` insets only the strict ones.
    """
    lo, hi = prior.limits

    if np.isfinite(lo):
        at_lower = prior.log_prior_from_value(lo)
        if prior.lower_limit_strict:
            assert at_lower == -np.inf
        else:
            assert np.isfinite(at_lower)

    if np.isfinite(hi):
        at_upper = prior.log_prior_from_value(hi)
        if prior.upper_limit_strict:
            assert at_upper == -np.inf
        else:
            assert np.isfinite(at_upper)


# === P7: the message support survives natural-parameter operations ===


@pytest.mark.parametrize("prior", all_priors(), ids=prior_id)
def test__message_power_keeps_the_support(prior):
    """
    The general form of PyAutoFit#1559 (D4). EP's very first step raises every
    prior message to a fractional power (``message_dict``), which rebuilds it
    from natural parameters; a ``TruncatedGaussianPrior`` used to come out of
    that with ``(-inf, inf)``. A transformed message's own limits stay +/-inf
    (#1527), so the sweep is a no-op there and the base message is checked too.
    """
    message = prior.message

    result = message ** 0.5

    assert type(result) is type(message)
    assert result.lower_limit == message.lower_limit
    assert result.upper_limit == message.upper_limit
    assert result._support_kwargs == message._support_kwargs
