"""
``LaplaceOptimiser(projection="moments")`` projects a factor's tilted
distribution by matching moments computed with nested quadrature: an outer
Gauss-Legendre rule over the factor's scale (bounded-support) variables and an
inner conditional Laplace approximation over the remaining variables at each
outer node (PyAutoFit#1654).
"""
import logging

import numpy as np
import pytest
from scipy import integrate, stats

import autofit as af
from autofit import graphical as graph
from autofit.graphical.laplace.optimiser import LaplaceOptimiser
from autofit.graphical.utils import Status, StatusFlag
from autofit.mapper.variable import Variable
from autofit.messages import NormalMessage
from autofit.messages.truncated_normal import TruncatedNormalMessage

# Cavity of `make_scale_approx`: x ~ N(M, A), s ~ TruncatedNormal(C, sqrt(CV), 0, 100)
M, A = 1.0, 0.5
C, CV = 0.8, 0.36


def make_scale_approx(c=C, cv=CV):
    """
    A two-variable factor N(x | 0, s) with an analytic Jacobian: `s` is a
    scale with a truncated (bounded-support) cavity, so it is the outer
    quadrature variable and `x` the inner Laplace variable, whose conditional
    tilted density is exactly Gaussian.
    """
    x_, s_ = Variable("x"), Variable("s")

    def f(x, s):
        return -0.5 * (x / s) ** 2 - np.log(s) - 0.5 * np.log(2 * np.pi)

    def f_jac(x, s):
        return f(x, s), (-x / s**2, x**2 / s**3 - 1 / s)

    factor = graph.Factor(f, x_, s_, factor_jacobian=f_jac)
    cavity = graph.MeanField(
        {
            x_: NormalMessage(M, np.sqrt(A)),
            s_: TruncatedNormalMessage(
                c, np.sqrt(cv), lower_limit=0.0, upper_limit=100.0
            ),
        }
    )
    return graph.FactorApproximation(factor, cavity, cavity, cavity), x_, s_


def exact_scale_moments():
    """
    The tilted moments of `make_scale_approx` by 1-D quadrature over s:
    p(s) ∝ TN(s | C, CV) N(M | 0, s² + A), E[x | s] = M s²/(s²+A),
    Var[x | s] = A s²/(s²+A).
    """
    a, b = (0.0 - C) / np.sqrt(CV), (100.0 - C) / np.sqrt(CV)
    prior = stats.truncnorm(a, b, loc=C, scale=np.sqrt(CV))

    def p(s):
        return prior.pdf(s) * stats.norm.pdf(M, 0.0, np.sqrt(s**2 + A))

    hi = C + 12 * np.sqrt(CV)
    kw = dict(epsabs=1e-14, epsrel=1e-12, limit=200)

    def integral(g):
        return integrate.quad(lambda s: g(s) * p(s), 0.0, hi, **kw)[0]

    z = integral(lambda s: 1.0)
    e_s = integral(lambda s: s) / z
    v_s = integral(lambda s: s**2) / z - e_s**2
    ex = lambda s: M * s**2 / (s**2 + A)
    vx = lambda s: A * s**2 / (s**2 + A)
    e_x = integral(ex) / z
    v_x = integral(lambda s: vx(s) + ex(s) ** 2) / z - e_x**2
    return dict(log_z=np.log(z), e_s=e_s, v_s=v_s, e_x=e_x, v_x=v_x)


def _bits(proj, *variables):
    return tuple(
        float(getattr(proj[v], attr))
        for v in variables
        for attr in ("mean", "variance")
    ) + (float(proj.log_norm),)


def test__known_moments_match_one_dimensional_quadrature():
    fa, x_, s_ = make_scale_approx()
    proj, status = LaplaceOptimiser(projection="moments").optimise(fa)
    assert status.success, status.messages
    assert status.flag is StatusFlag.SUCCESS
    assert any(m.startswith("moments: n_nodes=") for m in status.messages)

    exact = exact_scale_moments()
    assert proj[x_].mean == pytest.approx(exact["e_x"], abs=1e-6)
    assert proj[x_].variance == pytest.approx(exact["v_x"], abs=1e-6)
    # Truncated scale: the (E, Var)-as-parent convention of
    # TruncatedNormalMessage.invert_sufficient_statistics
    assert isinstance(proj[s_], TruncatedNormalMessage)
    assert proj[s_].mean == pytest.approx(exact["e_s"], abs=1e-6)
    assert proj[s_].variance == pytest.approx(exact["v_s"], abs=1e-6)
    assert (proj[s_].lower_limit, proj[s_].upper_limit) == (0.0, 100.0)
    # the tilted normalisation Z = ∫ f q_cavity
    assert proj.log_norm == pytest.approx(exact["log_z"], abs=1e-6)


def make_gaussian_approx():
    """
    `test_laplace_hessian.make_approx`, with `x`'s cavity a truncated normal
    whose limits sit hundreds of sigma out: the tilted density is Gaussian to
    roundoff, but `x` has a bounded support and so takes the moments path.
    """
    mu_, x_ = Variable("mu"), Variable("x")
    sigma_f = 10.0

    def f(mu, x):
        return -0.5 * ((x - mu) / sigma_f) ** 2

    def f_jac(mu, x):
        d = (x - mu) / sigma_f**2
        return f(mu, x), (d, -d)

    factor = graph.Factor(f, mu_, x_, factor_jacobian=f_jac)
    cavity = graph.MeanField(
        {
            mu_: NormalMessage(50.0, 10.0),
            x_: TruncatedNormalMessage(
                55.0, 20.0, lower_limit=-1e4, upper_limit=1e4
            ),
        }
    )
    return graph.FactorApproximation(factor, cavity, cavity, cavity), mu_, x_


def test__gaussian_tilted_moments_match_mode_and_covariance():
    P = np.array([[0.02, -0.01], [-0.01, 0.0125]])
    cov = np.linalg.inv(P)
    mode = np.linalg.solve(P, np.diag([0.01, 0.0025]) @ np.array([50.0, 55.0]))

    fa, mu_, x_ = make_gaussian_approx()
    proj, status = LaplaceOptimiser(projection="moments").optimise(fa)
    assert status.flag is StatusFlag.SUCCESS, status.messages
    assert proj[mu_].mean == pytest.approx(mode[0], abs=1e-6)
    assert proj[x_].mean == pytest.approx(mode[1], abs=1e-6)
    assert proj[mu_].variance == pytest.approx(cov[0, 0], abs=1e-6)
    assert proj[x_].variance == pytest.approx(cov[1, 1], abs=1e-6)


def test__narrow_tilted_density_is_rewindowed():
    """
    A tilted density ~14x narrower than the cavity window (x: cavity std 20,
    tilted std 1.4) is under-resolved by the first Gauss-Legendre pass; the
    rule is re-windowed onto the tilted density until it is resolved.
    """
    mu_, x_ = Variable("mu"), Variable("x")

    def f(mu, x):
        return -0.5 * (x - mu) ** 2

    def f_jac(mu, x):
        return f(mu, x), (x - mu, mu - x)

    factor = graph.Factor(f, mu_, x_, factor_jacobian=f_jac)
    cavity = graph.MeanField(
        {
            mu_: NormalMessage(50.0, 1.0),
            x_: TruncatedNormalMessage(55.0, 20.0, lower_limit=-1e4, upper_limit=1e4),
        }
    )
    fa = graph.FactorApproximation(factor, cavity, cavity, cavity)
    P = np.array([[2.0, -1.0], [-1.0, 1.0 + 1 / 400]])
    cov = np.linalg.inv(P)
    mode = np.linalg.solve(P, np.array([50.0, 55.0 / 400]))

    proj, status = LaplaceOptimiser(projection="moments").optimise(fa)
    assert status.flag is StatusFlag.SUCCESS, status.messages
    assert "passes=1," not in status.messages[0]
    assert proj[mu_].mean == pytest.approx(mode[0], abs=1e-6)
    assert proj[x_].mean == pytest.approx(mode[1], abs=1e-6)
    assert proj[mu_].variance == pytest.approx(cov[0, 0], abs=1e-6)
    assert proj[x_].variance == pytest.approx(cov[1, 1], abs=1e-6)


def test__moments_rng_independent():
    results = []
    for seed in (0, 1, 12345):
        fa, x_, s_ = make_scale_approx()
        np.random.seed(seed)
        proj, status = LaplaceOptimiser(projection="moments").optimise(fa)
        assert status.flag is StatusFlag.SUCCESS
        results.append(_bits(proj, x_, s_))
    assert results[0] == results[1] == results[2]


def test__moments_variable_id_independent():
    reference = None
    for n_throwaway in (1, 3, 6):
        _ = [Variable("k") for _ in range(n_throwaway)]
        fa, x_, s_ = make_scale_approx()
        np.random.seed(0)
        proj, status = LaplaceOptimiser(projection="moments").optimise(fa)
        assert status.flag is StatusFlag.SUCCESS
        bits = _bits(proj, x_, s_)
        if reference is None:
            reference = bits
        assert bits == reference


def _laplace_hessian_make_approx():
    from test_autofit.graphical.functionality.test_laplace_hessian import make_approx

    return make_approx()


def test__no_outer_variable_falls_back_to_mode_bit_for_bit():
    fa, mu_, x_ = _laplace_hessian_make_approx()
    np.random.seed(0)
    mode_proj, mode_status = LaplaceOptimiser().optimise(fa)
    mode_bits = _bits(mode_proj, mu_, x_)

    fa, mu_, x_ = _laplace_hessian_make_approx()
    np.random.seed(0)
    proj, status = LaplaceOptimiser(projection="moments").optimise(fa)

    assert status.flag is mode_status.flag is StatusFlag.SUCCESS
    assert status.messages == mode_status.messages
    assert _bits(proj, mu_, x_) == mode_bits


def test__over_moment_max_size_falls_back_and_logs(caplog):
    fa, x_, s_ = make_scale_approx()
    np.random.seed(0)
    mode_proj, mode_status = LaplaceOptimiser().optimise(fa)
    mode_bits = _bits(mode_proj, x_, s_) if mode_status.success else None

    fa, x_, s_ = make_scale_approx()
    np.random.seed(0)
    with caplog.at_level(logging.INFO, logger="autofit.graphical.laplace"):
        proj, status = LaplaceOptimiser(
            projection="moments", moment_max_size=1
        ).optimise(fa)

    assert any("moment_max_size" in r.getMessage() for r in caplog.records)
    assert status.flag is mode_status.flag
    assert status.messages == mode_status.messages
    if status.success:
        assert _bits(proj, x_, s_) == mode_bits
    else:
        assert proj is fa.model_dist


def test__too_many_outer_variables_falls_back():
    fa, x_, s_ = make_scale_approx()
    np.random.seed(0)
    _, mode_status = LaplaceOptimiser().optimise(fa)
    fa, x_, s_ = make_scale_approx()
    np.random.seed(0)
    _, status = LaplaceOptimiser(projection="moments", moment_max_outer=0).optimise(
        fa
    )
    assert status.messages == mode_status.messages


def test__bad_projection_value_raises():
    with pytest.raises(ValueError, match="projection"):
        LaplaceOptimiser(projection="median")


def test__cavity_outside_support_is_bad_projection():
    # The cavity window C ± 8 sd lies wholly below the scale's lower limit 0
    fa, x_, s_ = make_scale_approx(c=-100.0, cv=1.0)
    proj, status = LaplaceOptimiser(projection="moments").optimise(fa)
    assert status.flag is StatusFlag.BAD_PROJECTION
    assert not status.success
    assert status.updated is False
    assert proj is fa.model_dist
    assert any("window" in m for m in status.messages)


# --------------------------------------------------------------------------
# End to end: the hierarchical toy of hierarchical/test_truncated_support.py
# --------------------------------------------------------------------------


def make_hierarchical_toy(truths, noise=2.0):
    """
    Three groups with a `TruncatedGaussianPrior` scatter, as
    `test_truncated_support.py`. Returns the scatter/mean priors, the graph and
    each group's data.
    """
    import autofit as af
    from test_autofit.graphical.hierarchical.test_truncated_support import (
        GroupAnalysis,
        Level,
    )

    rng = np.random.default_rng(0)
    hf = af.HierarchicalFactor(
        af.GaussianPrior,
        mean=af.GaussianPrior(mean=50.0, sigma=10.0),
        sigma=af.TruncatedGaussianPrior(
            mean=10.0, sigma=5.0, lower_limit=0.0, upper_limit=100.0
        ),
    )
    analysis_factors, ys = [], []
    for truth in truths:
        model = af.Model(Level)
        model.x = af.GaussianPrior(50.0, 20.0)
        y = truth + noise * rng.standard_normal(20)
        ys.append(y)
        analysis_factors.append(af.AnalysisFactor(model, GroupAnalysis(y, noise)))
        hf.add_drawn_variable(model.x)
    return hf, af.FactorGraphModel(*analysis_factors, hf), ys


def exact_scatter_posterior(ys, noise=2.0):
    """
    Mean and std of the toy's exact σ posterior: given σ the model is Gaussian
    in (μ, x₁..x₃), so p(σ | y) ∝ TN(σ | 10, 5; 0, 100) · p(y | σ) with the
    marginal likelihood in closed form, then 1-D quadrature over σ.
    """
    n = len(ys)

    def log_marginal(s):
        L = np.zeros((n + 1, n + 1))
        h = np.zeros(n + 1)
        L[0, 0] += 1 / 10.0**2
        h[0] += 50.0 / 10.0**2
        for i, y in enumerate(ys):
            L[i + 1, i + 1] += 1 / 20.0**2 + len(y) / noise**2 + 1 / s**2
            h[i + 1] += 50.0 / 20.0**2 + y.sum() / noise**2
            L[0, 0] += 1 / s**2
            L[0, i + 1] = L[i + 1, 0] = L[0, i + 1] - 1 / s**2
        return (
            0.5 * h @ np.linalg.solve(L, h)
            - 0.5 * np.linalg.slogdet(L)[1]
            - n * np.log(s)
        )

    s = np.linspace(1e-4, 60.0, 30001)
    lp = np.array([log_marginal(v) for v in s]) + stats.norm.logpdf(s, 10.0, 5.0)
    w = np.exp(lp - lp.max())
    w /= w.sum()
    mean = float(np.sum(w * s))
    return mean, float(np.sqrt(np.sum(w * (s - mean) ** 2)))


def run_manual_ep(graph_model, optimiser, n_sweeps):
    """
    The manual factor_approximation -> optimise -> project_mean_field loop of
    `test_truncated_support.py`. Returns the final mean field and, per
    hierarchical-factor update, the flag after projection.
    """
    approx = graph_model.mean_field_approximation()
    flags = []
    for _ in range(n_sweeps):
        for factor in graph_model.graph.factors:
            factor_approx = approx.factor_approximation(factor)
            new_dist, status = optimiser.optimise(factor_approx)
            approx, status = approx.project_mean_field(
                new_dist, factor_approx, status=status
            )
            if hasattr(factor, "scale_variables"):
                flags.append(status.flag)
    return approx.mean_field, flags


def test__hierarchical_scale_variables():
    hf, graph_model, _ = make_hierarchical_toy((45.0, 52.0, 58.0))
    hierarchical = [f for f in graph_model.graph.factors if hasattr(f, "scale_variables")]
    assert len(hierarchical) == 3
    for factor in hierarchical:
        assert factor.scale_variables == frozenset({hf.sigma})


def test__hierarchical_scatter_moments_match_exact_posterior():
    np.random.seed(0)
    hf, graph_model, ys = make_hierarchical_toy((45.0, 52.0, 58.0))
    mean_field, flags = run_manual_ep(
        graph_model, LaplaceOptimiser(projection="moments"), n_sweeps=2
    )
    assert flags.count(StatusFlag.SUCCESS) >= 1, flags
    assert StatusFlag.EXCEPTION not in flags

    scatter = mean_field[hf.sigma]
    assert isinstance(scatter, TruncatedNormalMessage)
    assert (scatter.lower_limit, scatter.upper_limit) == (0.0, 100.0)

    exact_mean, exact_std = exact_scatter_posterior(ys)
    assert abs(scatter.mean - exact_mean) < 0.5 * exact_std, (
        scatter.mean,
        exact_mean,
        exact_std,
    )


def test__near_zero_scatter_updates_by_moments_not_by_mode():
    """
    Groups consistent with no scatter: the tilted density in σ piles up on
    σ = 0, so the mode path never lands an update of a hierarchical factor
    (each projection is rejected) while the moments path does.
    """
    truths = (50.0, 50.5, 49.5)

    np.random.seed(0)
    hf, graph_model, _ = make_hierarchical_toy(truths)
    mode_mean_field, mode_flags = run_manual_ep(
        graph_model, LaplaceOptimiser(), n_sweeps=2
    )
    assert StatusFlag.SUCCESS not in mode_flags, mode_flags

    np.random.seed(0)
    hf, graph_model, _ = make_hierarchical_toy(truths)
    mean_field, flags = run_manual_ep(
        graph_model, LaplaceOptimiser(projection="moments"), n_sweeps=1
    )
    assert flags == [StatusFlag.SUCCESS] * 3, flags
    # the scatter has moved off its prior (10 ± 5) towards 0
    assert mean_field[hf.sigma].mean < 9.0
    assert (mean_field[hf.sigma].lower_limit, mean_field[hf.sigma].upper_limit) == (
        0.0,
        100.0,
    )


# --- transformed messages: the tilted density is one in the base coordinate -----------


def make_log_scale_approx(m=np.log(0.8), v=0.25, message=None):
    """
    `make_scale_approx` with a log-normal cavity on the scale: a message in log s.
    A given (transformed) `message` replaces that cavity.
    """
    x_, s_ = Variable("x"), Variable("s")

    def f(x, s):
        return -0.5 * (x / s) ** 2 - np.log(s) - 0.5 * np.log(2 * np.pi)

    def f_jac(x, s):
        return f(x, s), (-x / s**2, x**2 / s**3 - 1 / s)

    factor = graph.Factor(f, x_, s_, factor_jacobian=f_jac)
    factor.scale_variables = frozenset({s_})
    cavity = graph.MeanField(
        {
            x_: NormalMessage(M, np.sqrt(A)),
            s_: message or af.LogGaussianPrior(m, np.sqrt(v)).message,
        }
    )
    return graph.FactorApproximation(factor, cavity, cavity, cavity), x_, s_


def test__log_space_scale_matches_one_dimensional_quadrature():
    """
    The outer rule runs over log s, where the cavity is already a density: a further
    d s / d log s drags the projected log s upwards.
    """
    m, v = np.log(0.8), 0.25
    fa, x_, s_ = make_log_scale_approx(m, v)
    proj, status = LaplaceOptimiser(projection="moments").optimise(fa)
    assert status.flag is StatusFlag.SUCCESS, status.messages

    def p(u):
        return stats.norm.pdf(u, m, np.sqrt(v)) * stats.norm.pdf(
            M, 0.0, np.sqrt(np.exp(2 * u) + A)
        )

    def integral(g):
        lo, hi = m - 12 * np.sqrt(v), m + 12 * np.sqrt(v)
        return integrate.quad(
            lambda u: g(u) * p(u), lo, hi, epsabs=1e-14, epsrel=1e-12, limit=200
        )[0]

    z = integral(lambda u: 1.0)
    e_u = integral(lambda u: u) / z
    v_u = integral(lambda u: (u - e_u) ** 2) / z
    ex = lambda u: M * np.exp(2 * u) / (np.exp(2 * u) + A)
    vx = lambda u: A * np.exp(2 * u) / (np.exp(2 * u) + A)
    e_x = integral(ex) / z
    v_x = integral(lambda u: vx(u) + (ex(u) - e_x) ** 2) / z

    log_s = proj[s_].base_message
    assert log_s.mean == pytest.approx(e_u, abs=1e-6)
    assert log_s.variance == pytest.approx(v_u, abs=1e-6)
    assert proj[x_].mean == pytest.approx(e_x, abs=1e-6)
    assert proj[x_].variance == pytest.approx(v_x, abs=1e-6)
    assert proj.log_norm == pytest.approx(np.log(z), abs=1e-6)


@pytest.mark.parametrize(
    "prior",
    [lambda: af.UniformPrior(0.0, 20.0), lambda: af.LogUniformPrior(0.1, 100.0)],
    ids=["U(0,20)", "LogUniform"],
)
def test__bounded_prior_scale_matches_one_dimensional_quadrature(prior):
    """
    A scale whose prior is a Uniform or LogUniform: its transform is undefined
    outside the prior's range, at s = inf (and, for LogUniform, s = 0), which once
    emptied the outer window (PyAutoFit#1878). The outer rule runs over the base
    coordinate u, in which the prior's range is the whole line.

    The tilted density, N(u) N(M | 0, (s(u)² + A)^½), has singularities in the complex
    plane close to the real axis: the default 64-node rule is good to 1e-3 here, and
    256 nodes to 1e-6.
    """
    message = prior().message
    projections = {}
    for n_quadrature in (64, 256):
        fa, x_, s_ = make_log_scale_approx(message=message)
        proj, status = LaplaceOptimiser(
            projection="moments", n_quadrature=n_quadrature
        ).optimise(fa)
        assert status.flag is StatusFlag.SUCCESS, status.messages
        projections[n_quadrature] = proj, x_, s_

    m, v = float(message.base_message.mean), float(message.base_message.variance)

    def p(u):
        s = message._inverse_transform(u)
        return stats.norm.pdf(u, m, np.sqrt(v)) * stats.norm.pdf(
            M, 0.0, np.sqrt(s**2 + A)
        )

    def integral(g):
        lo, hi = m - 12 * np.sqrt(v), m + 12 * np.sqrt(v)
        return integrate.quad(
            lambda u: g(u) * p(u), lo, hi, epsabs=1e-14, epsrel=1e-12, limit=200
        )[0]

    def s2(u):
        return message._inverse_transform(u) ** 2

    z = integral(lambda u: 1.0)
    e_u = integral(lambda u: u) / z
    v_u = integral(lambda u: (u - e_u) ** 2) / z
    ex = lambda u: M * s2(u) / (s2(u) + A)
    vx = lambda u: A * s2(u) / (s2(u) + A)
    e_x = integral(ex) / z
    v_x = integral(lambda u: vx(u) + (ex(u) - e_x) ** 2) / z

    for n_quadrature, tol in ((64, 1e-3), (256, 1e-6)):
        proj, x_, s_ = projections[n_quadrature]
        base = proj[s_].base_message
        assert base.mean == pytest.approx(e_u, abs=tol)
        assert base.variance == pytest.approx(v_u, abs=tol)
        assert proj[x_].mean == pytest.approx(e_x, abs=tol)
        assert proj[x_].variance == pytest.approx(v_x, abs=tol)
        assert proj.log_norm == pytest.approx(np.log(z), abs=tol)


def test__scale_prior_range_is_cut_at_zero():
    """
    A scale prior whose range straddles zero keeps only its positive part: the outer
    window of U(-10, 10) is cut at the base coordinate of s = 0. A range wholly below
    zero leaves no window.
    """
    from autofit.graphical.laplace.moments import _scale_base_support

    straddle = af.UniformPrior(-10.0, 10.0).message
    lo, hi = _scale_base_support(straddle, -np.inf, np.inf)
    assert lo == pytest.approx(float(straddle._transform(np.array(0.0))))
    assert hi == np.inf

    below = af.UniformPrior(-5.0, -1.0).message
    lo, hi = _scale_base_support(below, -np.inf, np.inf)
    assert not hi > lo

    fa, x_, s_ = make_log_scale_approx(message=below)
    _, status = LaplaceOptimiser(projection="moments").optimise(fa)
    assert status.flag is StatusFlag.BAD_PROJECTION


@pytest.mark.parametrize(
    "prior, density",
    [
        (lambda: af.UniformPrior(0.0, 10.0), stats.uniform(0.0, 10.0)),
        (lambda: af.UniformPrior(0.0, 20.0), stats.uniform(0.0, 20.0)),
        (lambda: af.LogUniformPrior(0.1, 100.0), stats.loguniform(0.1, 100.0)),
        (lambda: af.LogGaussianPrior(1.0, 0.5), stats.lognorm(0.5, scale=np.e)),
    ],
    ids=["U(0,10)", "U(0,20)", "LogUniform", "LogGaussian"],
)
def test__transformed_inner_variable_matches_quadrature(prior, density):
    """
    A truncated `t` puts the factor on the quadrature path, and `y`, whose prior is a
    transformed message, is integrated by the conditional Laplace approximation. That is
    made in base space, as in the ``mode`` projection, and has its error: up to 0.27 widths
    in the mean and 29% in the variance, both for the LogUniform prior.
    """
    t_, y_ = Variable("t"), Variable("y")

    def f(t, y):
        return -0.5 * ((t - 1.6) / 0.2) ** 2 - 0.5 * (y - 5.0 - 2.0 * (t - 1.5)) ** 2

    def f_jac(t, y):
        r = y - 5.0 - 2.0 * (t - 1.5)
        return f(t, y), (-(t - 1.6) / 0.04 + 2.0 * r, -r)

    factor = graph.Factor(f, t_, y_, factor_jacobian=f_jac)
    cavity = graph.MeanField(
        {
            t_: TruncatedNormalMessage(1.0, 0.5, lower_limit=0.0, upper_limit=2.0),
            y_: prior().message,
        }
    )
    fa = graph.FactorApproximation(factor, cavity, cavity, cavity)
    proj, status = LaplaceOptimiser(projection="moments").optimise(fa)
    assert status.flag is StatusFlag.SUCCESS, status.messages

    t = np.linspace(0.0, 2.0, 801)[:, None]
    y = np.linspace(0.1, 12.0, 4001)[1:]
    y = y[y < density.ppf(1.0)]
    tilted = (
        stats.truncnorm.pdf(t, -2.0, 2.0, 1.0, 0.5) * density.pdf(y) * np.exp(f(t, y))
    )

    def integral(values):
        return np.trapezoid(np.trapezoid(values, y, axis=1), t[:, 0])

    z = integral(tilted)
    base = proj[y_]._transform(y)
    e_y = integral(tilted * base) / z
    v_y = integral(tilted * (base - e_y) ** 2) / z
    e_t = integral(tilted * t) / z
    v_t = integral(tilted * (t - e_t) ** 2) / z

    assert proj.log_norm == pytest.approx(np.log(z), abs=0.15)
    assert proj[y_].base_message.mean == pytest.approx(e_y, abs=0.3 * np.sqrt(v_y))
    assert proj[y_].base_message.variance == pytest.approx(v_y, rel=0.3)
    assert proj[t_].mean == pytest.approx(e_t, abs=0.05 * np.sqrt(v_t))
    assert proj[t_].variance == pytest.approx(v_t, rel=0.05)


@pytest.mark.parametrize("centre", [0.5, 9.5])
@pytest.mark.parametrize(
    "prior",
    [lambda: af.UniformPrior(0.0, 10.0), lambda: af.LogUniformPrior(0.1, 100.0)],
    ids=["Uniform", "LogUniform"],
)
def test__transformed_inner_variable_far_from_its_start(prior, centre):
    """
    The inner mode is far from the cavity's, with a stretch between them where the
    log-density is convex in the base coordinate, or next to a limit of the prior, which
    no quadrature point may cross.
    """
    t_, y_ = Variable("t"), Variable("y")

    def f(t, y):
        return -0.5 * ((t - 1.6) / 0.2) ** 2 - 0.5 * (y - centre) ** 2

    def f_jac(t, y):
        return f(t, y), (-(t - 1.6) / 0.04, centre - y)

    factor = graph.Factor(f, t_, y_, factor_jacobian=f_jac)
    message = prior().message
    cavity = graph.MeanField(
        {
            t_: TruncatedNormalMessage(1.0, 0.5, lower_limit=0.0, upper_limit=2.0),
            y_: message,
        }
    )
    fa = graph.FactorApproximation(factor, cavity, cavity, cavity)
    proj, status = LaplaceOptimiser(projection="moments").optimise(fa)
    assert status.flag is StatusFlag.SUCCESS, status.messages

    u = np.linspace(-6.0, 6.0, 200001)
    log_p = stats.norm.logpdf(u) - 0.5 * (message._inverse_transform(u) - centre) ** 2
    i = np.argmax(log_p)
    step = u[1] - u[0]
    curvature = -(log_p[i + 1] - 2 * log_p[i] + log_p[i - 1]) / step**2
    assert proj[y_].base_message.mean == pytest.approx(u[i], abs=1e-3)
    assert proj[y_].base_message.variance == pytest.approx(1 / curvature, rel=1e-3)


# --- bounded variables that are not scales: a distant limit needs no quadrature --------


def make_bounded_parent_approx(mu, x, s, mu_lower=0.0, x_lower=0.0):
    """
    The hierarchical factor N(x | mu, s) with the priors of an EP scale-collapse
    configuration: `mu`, `x` and the scale `s`, each a (mean, std) cavity, are all
    truncated, with upper limits 100.
    """
    mu_, x_, s_ = Variable("mu"), Variable("x"), Variable("s")

    def f(mu, x, s):
        return -0.5 * ((x - mu) / s) ** 2 - np.log(s) - 0.5 * np.log(2 * np.pi)

    def f_jac(mu, x, s):
        r = (x - mu) / s
        return f(mu, x, s), (r / s, -r / s, (r**2 - 1) / s)

    factor = graph.Factor(f, mu_, x_, s_, factor_jacobian=f_jac)
    factor.scale_variables = frozenset({s_})
    cavity = graph.MeanField(
        {
            v: TruncatedNormalMessage(*c, lower_limit=lower, upper_limit=100.0)
            for v, c, lower in ((mu_, mu, mu_lower), (x_, x, x_lower), (s_, s, 0.0))
        }
    )
    return graph.FactorApproximation(factor, cavity, cavity, cavity), mu_, x_, s_


def exact_bounded_parent_moments(mu, x, s, mu_lower=0.0):
    """
    The tilted log normalisation, and the (mean, variance) of `mu` and `s`, of
    `make_bounded_parent_approx` with the limits of `x` ignored: `x` integrates out in
    closed form, then a grid over (mu, s) that respects their limits.
    """

    def grid(mean, std, lower):
        lo, hi = max(lower, mean - 12 * std), min(100.0, mean + 12 * std)
        edges = np.linspace(lo, hi, 4001)
        return 0.5 * (edges[1:] + edges[:-1]), edges[1] - edges[0]

    def pdf(values, mean, std, lower):
        a, b = (lower - mean) / std, (100.0 - mean) / std
        return stats.truncnorm.pdf(values, a, b, loc=mean, scale=std)

    u, du = grid(*mu, mu_lower)
    t, dt = grid(*s, 0.0)
    p = (
        pdf(u, *mu, mu_lower)[:, None]
        * pdf(t, *s, 0.0)
        * stats.norm.pdf(u[:, None], x[0], np.hypot(t, x[1]))
    )
    z = p.sum()
    moments = []
    for values, marginal in ((u, p.sum(axis=1)), (t, p.sum(axis=0))):
        mean = np.sum(marginal * values) / z
        moments.append((mean, np.sum(marginal * (values - mean) ** 2) / z))
    return np.log(z * du * dt), *moments


def outer_names(factor_approx):
    from autofit.graphical.laplace.moments import (
        distant_limit_variables,
        split_variables,
    )

    mean_field = factor_approx.model_dist
    distant = distant_limit_variables(factor_approx, mean_field)
    outer, _, _ = split_variables(factor_approx, mean_field, distant)
    return {v.name for v in outer}


def assert_matches_exact(proj, exact, mu_, s_, abs_tol):
    log_z, (e_mu, v_mu), (e_s, v_s) = exact
    assert proj.log_norm == pytest.approx(log_z, abs=abs_tol)
    assert proj[mu_].mean == pytest.approx(e_mu, abs=abs_tol)
    assert proj[mu_].variance == pytest.approx(v_mu, rel=abs_tol)
    assert proj[s_].mean == pytest.approx(e_s, abs=abs_tol)
    assert proj[s_].variance == pytest.approx(v_s, rel=abs_tol)


def test__distant_limits_leave_only_the_scale_an_outer_variable():
    """
    Three truncated variables exceed `moment_max_outer`, which sent this factor to the
    mode path although the limits of `mu` (5 std away) and `x` do not matter.
    """
    cavities = dict(mu=(50.0, 10.0), x=(57.0, 1.0), s=(10.0, 5.0))
    fa, mu_, x_, s_ = make_bounded_parent_approx(**cavities)
    assert outer_names(fa) == {"s"}

    proj, status = LaplaceOptimiser(projection="moments").optimise(fa)
    assert status.flag is StatusFlag.SUCCESS, status.messages
    assert status.messages[0].startswith("moments: n_nodes=")
    assert_matches_exact(
        proj, exact_bounded_parent_moments(**cavities), mu_, s_, abs_tol=1e-4
    )
    for v in (mu_, x_, s_):
        assert (proj[v].lower_limit, proj[v].upper_limit) == (0.0, 100.0)


@pytest.mark.parametrize(
    "n_std, outer", [(4.8, {"s"}), (4.7, {"mu", "s"}), (1.0, {"mu", "s"})]
)
def test__near_limit_is_still_truncated(n_std, outer):
    """
    A limit is distant when at most 1e-6 of the cavity lies beyond it, 4.753 std from a
    single limit. The projection is right on both sides of that boundary, and one std
    from the limit, where the truncation moves the answer.
    """
    cavities = dict(mu=(50.0, 2.0), x=(49.0, 1.0), s=(3.0, 0.5))
    mu_lower = 50.0 - 2.0 * n_std
    fa, mu_, _, s_ = make_bounded_parent_approx(**cavities, mu_lower=mu_lower)
    assert outer_names(fa) == outer

    proj, status = LaplaceOptimiser(projection="moments", n_quadrature=24).optimise(fa)
    assert status.flag is StatusFlag.SUCCESS, status.messages
    exact = exact_bounded_parent_moments(**cavities, mu_lower=mu_lower)
    assert_matches_exact(proj, exact, mu_, s_, abs_tol=1e-3)
    if n_std == 1.0:
        untruncated = exact_bounded_parent_moments(**cavities, mu_lower=0.0)
        assert exact[1][0] - untruncated[1][0] > 0.1


def test__factor_that_pulls_onto_a_distant_limit_is_still_truncated(caplog):
    """
    The limit of `mu` is 6 std from its cavity, but the factor pulls the tilted density
    to 2 std from it, so `mu`, and not `x`, goes back to being an outer variable.
    """
    cavities = dict(mu=(30.0, 5.0), x=(0.5, 1.0), s=(1.0, 0.2))
    fa, mu_, _, s_ = make_bounded_parent_approx(**cavities, x_lower=-100.0)
    assert outer_names(fa) == {"s"}

    with caplog.at_level(logging.INFO, logger="autofit.graphical.laplace"):
        proj, status = LaplaceOptimiser(projection="moments", n_quadrature=32).optimise(
            fa
        )
    assert any("inner mu reaches a limit" in r.getMessage() for r in caplog.records)
    assert status.flag is StatusFlag.SUCCESS, status.messages
    assert status.messages[0].startswith("moments: n_nodes=")
    assert_matches_exact(
        proj, exact_bounded_parent_moments(**cavities), mu_, s_, abs_tol=1e-3
    )
    # with the limits ignored, E[mu] is lower
    ignored = exact_bounded_parent_moments(**cavities, mu_lower=-100.0)
    assert proj[mu_].mean - ignored[1][0] > 0.05


def test__no_scale_and_only_distant_limits_keeps_quadrature():
    """With no other outer variable, a distant bounded one still takes the moments path."""
    fa, mu_, x_ = make_gaussian_approx()
    assert outer_names(fa) == {"x"}


def test__newton_polish_does_not_cross_a_limit(monkeypatch):
    """
    The polish of the conditional mode starts in a nearly straight tail of the
    log-density, so its first Newton step overshoots the mode at y ~ 6 and the lower
    limit 0. The log-density is -inf there, so the step is halved until it is inside.
    """
    t_, y_ = Variable("t"), Variable("y")
    evaluated = []

    def f(t, y):
        evaluated.append(float(y))
        return -0.5 * ((t - 1.6) / 0.2) ** 2 - 20.0 * np.sqrt(1.0 + (y - 6.0) ** 2)

    def f_jac(t, y):
        g = -20.0 * (y - 6.0) / np.sqrt(1.0 + (y - 6.0) ** 2)
        return f(t, y), (-(t - 1.6) / 0.04, g)

    factor = graph.Factor(f, t_, y_, factor_jacobian=f_jac)
    cavity = graph.MeanField(
        {
            t_: TruncatedNormalMessage(1.0, 0.5, lower_limit=0.0, upper_limit=2.0),
            y_: TruncatedNormalMessage(10.0, 2.0, lower_limit=0.0, upper_limit=100.0),
        }
    )
    fa = graph.FactorApproximation(factor, cavity, cavity, cavity)
    assert outer_names(fa) == {"t"}

    optimiser = LaplaceOptimiser(projection="moments")
    # leave the whole climb to the polish
    monkeypatch.setattr(
        optimiser, "optimise_state", lambda state, **_: (state, Status())
    )
    proj, status = optimiser.optimise_approx(fa, params={y_: 20.0})
    assert status.flag is StatusFlag.SUCCESS, status.messages
    assert min(evaluated) < 0.0

    y = np.linspace(0.0, 20.0, 200001)
    log_p = -0.125 * (y - 10.0) ** 2 - 20.0 * np.sqrt(1.0 + (y - 6.0) ** 2)
    assert proj[y_].mean == pytest.approx(y[np.argmax(log_p)], abs=1e-3)
    assert (proj[y_].lower_limit, proj[y_].upper_limit) == (0.0, 100.0)
