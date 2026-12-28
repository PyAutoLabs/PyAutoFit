"""
`LinearGaussianFactor` against the joint Gaussian it is part of, worked out here in one
piece with dense matrices.
"""

import pickle
from copy import deepcopy

import numpy as np
import pytest
from scipy import stats

import autofit as af
import autofit.graphical as g
from autofit.graphical.expectation_propagation.factor_optimiser import ExactFactorFit
from autofit.graphical.mean_field import MeanField
from autofit.messages.normal import NormalMessage

rng = np.random.default_rng(1)

N_ROWS, N_WEIGHTS = 6, 3
X = rng.normal(size=(N_ROWS, N_WEIGHTS)) * np.array([1.0, 5.0, 0.2])
OFFSET = rng.normal(size=N_ROWS)
SIGMA = np.array([0.3, 0.5, 0.2, 1.0, 0.7, 0.4])
W_MEAN, W_STD = np.array([0.5, -1.0, 2.0]), np.array([1.0, 0.3, 4.0])
Y_MEAN, Y_STD = rng.normal(size=N_ROWS), np.array([0.2, 2.0, 0.5, 1.5, 0.1, 0.8])


def joint_gaussian(mean, variance, terms):
    """
    The mean, covariance and evidence of `N(z; mean, diag(variance))` times factors
    `N(d; G z, diag(s^2))` given as `(G, d, s)`.

    The evidence is the density of all the `d` at once, whose covariance is dense.
    """
    G = np.concatenate([G for G, _, _ in terms])
    d = np.concatenate([d for _, d, _ in terms])
    s = np.concatenate([s for _, _, s in terms])
    marginal = np.diag(s ** 2) + G @ np.diag(variance) @ G.T
    gain = np.diag(variance) @ G.T @ np.linalg.inv(marginal)
    return (
        mean + gain @ (d - G @ mean),
        np.diag(variance) - gain @ G @ np.diag(variance),
        stats.multivariate_normal.logpdf(d, G @ mean, marginal),
    )


@pytest.fixture(name="w")
def make_w():
    return g.Variable("w")


@pytest.fixture(name="theta")
def make_theta():
    return g.Variable("theta")


@pytest.fixture(name="w_message")
def make_w_message():
    return NormalMessage(W_MEAN, W_STD)


@pytest.fixture(name="theta_message")
def make_theta_message():
    return NormalMessage(Y_MEAN, Y_STD)


def test_log_density(w, theta):
    values = {w: rng.normal(size=N_WEIGHTS), theta: rng.normal(size=N_ROWS)}
    centre = X @ values[w] + OFFSET
    expected = stats.norm.logpdf(values[theta], centre, SIGMA).sum()

    for y in (theta, values[theta]):
        factor = g.LinearGaussianFactor(w, y=y, sigma=SIGMA, A=X, b=OFFSET)
        assert factor(values).log_value == pytest.approx(expected)

        bare = g.LinearGaussianFactor(
            w, y=y, sigma=SIGMA, A=X, b=OFFSET, normalised=False
        )
        assert bare(values).log_value == pytest.approx(
            -0.5 * np.sum(((centre - values[theta]) / SIGMA) ** 2)
        )


@pytest.mark.parametrize(
    "x_shapes, y_shape, identity",
    [
        ([()], (), False),
        ([(3,)], (), False),
        ([()], (4,), False),
        ([(3,)], (4,), False),
        ([(3, 2)], (4, 2), False),
        ([(4, 2)], (4, 2), True),
        ([(3,), (), (2, 2)], (4,), False),
    ],
)
def test_gradient_and_moments_of_every_shape(x_shapes, y_shape, identity):
    xs = [g.Variable(f"x{i}") for i in range(len(x_shapes))]
    y = g.Variable("y")
    matrices = [None if identity else rng.normal(size=y_shape + s) for s in x_shapes]
    factor = g.LinearGaussianFactor(xs, y=y, sigma=0.7, A=matrices, b=0.3)
    shapes = dict(zip([*xs, y], [*x_shapes, y_shape]))

    values = {v: rng.normal(size=s) for v, s in shapes.items()}
    fval, jacobian = factor.func_jacobian(values)
    numerical = factor.numerical_func_jacobian(values, eps=1e-6)[1].grad()
    gradient = jacobian.grad()
    assert fval.log_value == pytest.approx(factor(values).log_value)
    for v, shape in shapes.items():
        assert np.shape(gradient[v]) == shape
        assert gradient[v] == pytest.approx(numerical[v], abs=1e-4)

    cavity = MeanField(
        {
            v: NormalMessage(rng.normal(size=s)[()], rng.uniform(0.5, 2, size=s)[()])
            for v, s in shapes.items()
        }
    )
    projection = factor.calc_exact_projection(cavity)

    n_y = int(np.prod(y_shape, dtype=int))
    G = np.concatenate(
        [
            np.eye(n_y) if m is None else m.reshape(n_y, -1)
            for m in matrices
        ]
        + [-np.eye(n_y)],
        axis=1,
    )
    order = [*xs, y]
    mean, covariance, log_evidence = joint_gaussian(
        np.concatenate([np.ravel(cavity[v].mean) for v in order]),
        np.concatenate([np.ravel(cavity[v].variance) for v in order]),
        [(G, np.full(n_y, -0.3), np.full(n_y, 0.7))],
    )
    assert projection.log_norm == pytest.approx(log_evidence)
    for v, message in projection.items():
        assert message.shape == shapes[v]
        assert message.id == cavity[v].id
    assert np.concatenate(
        [np.ravel(projection[v].mean) for v in order]
    ) == pytest.approx(mean)
    assert np.concatenate(
        [np.ravel(projection[v].variance) for v in order]
    ) == pytest.approx(np.diagonal(covariance))


def test_closed_form_of_a_regression_of_one_value(w, theta):
    """
    theta ~ N(x . w, sigma): the update of theta uses the updated mean and the full
    covariance of w (PyAutoFit#1823). With the variances of w alone it is wrong.
    """
    x, sigma = X[0], 0.6
    mu, v = 1.7, 0.4 ** 2
    cavity = MeanField(
        {w: NormalMessage(W_MEAN, W_STD), theta: NormalMessage(mu, v ** 0.5)}
    )
    projection = g.LinearGaussianFactor(w, y=theta, sigma=sigma, A=x)
    projection = projection.calc_exact_projection(cavity)

    P = np.diag(W_STD ** -2) + np.outer(x, x) / (sigma ** 2 + v)
    covariance = np.linalg.inv(P)
    m_w = covariance @ (W_MEAN / W_STD ** 2 + x * mu / (sigma ** 2 + v))
    a = v / (sigma ** 2 + v)

    assert projection[w].mean == pytest.approx(m_w)
    assert projection[w].variance == pytest.approx(np.diagonal(covariance))
    assert projection[theta].mean == pytest.approx(a * x @ m_w + (1 - a) * mu)
    between = 1 / (1 / sigma ** 2 + 1 / v)
    assert projection[theta].variance == pytest.approx(
        between + a ** 2 * x @ covariance @ x
    )
    assert projection[theta].variance != pytest.approx(
        between + a ** 2 * x ** 2 @ np.diagonal(covariance), rel=1e-2
    )


def test_data(w, w_message):
    y = rng.normal(size=N_ROWS)
    factor = g.LinearGaussianFactor(w, y=y, sigma=SIGMA, A=X, b=OFFSET)
    projection = factor.calc_exact_projection(MeanField({w: w_message}))

    mean, covariance, log_evidence = joint_gaussian(
        W_MEAN, W_STD ** 2, [(X, y - OFFSET, SIGMA)]
    )
    assert projection[w].mean == pytest.approx(mean)
    assert projection[w].variance == pytest.approx(np.diagonal(covariance))
    assert projection.log_norm == pytest.approx(log_evidence)

    bare = g.LinearGaussianFactor(
        w, y=y, sigma=SIGMA, A=X, b=OFFSET, normalised=False
    ).calc_exact_projection(MeanField({w: w_message}))
    constant = np.sum(np.log(SIGMA * np.sqrt(2 * np.pi)))
    assert bare.log_norm == pytest.approx(log_evidence + constant)


def test_several_y_variables_as_terms_of_x(w, theta, w_message, theta_message):
    """
    Values that are separate variables can share a factor: each is a term of x with y = 0.
    """
    joined = g.LinearGaussianFactor(w, y=theta, sigma=SIGMA, A=X, b=OFFSET)
    expected = joined.calc_exact_projection(
        MeanField({w: w_message, theta: theta_message})
    )

    thetas = [g.Variable(f"theta{i}") for i in range(N_ROWS)]
    split = g.LinearGaussianFactor(
        [w, *thetas],
        y=np.zeros(N_ROWS),
        sigma=SIGMA,
        A=[X, *-np.eye(N_ROWS)],
        b=OFFSET,
    )
    projection = split.calc_exact_projection(
        MeanField(
            {
                w: w_message,
                **{v: NormalMessage(m, s) for v, m, s in zip(thetas, Y_MEAN, Y_STD)},
            }
        )
    )

    assert projection.log_norm == pytest.approx(expected.log_norm)
    assert projection[w].mean == pytest.approx(expected[w].mean)
    assert [projection[v].mean for v in thetas] == pytest.approx(expected[theta].mean)
    assert [projection[v].sigma for v in thetas] == pytest.approx(expected[theta].sigma)


def _fit(graph, messages, max_steps=30, **kwargs):
    approx = g.EPMeanField.from_approx_dists(graph, messages)
    optimiser = g.EPOptimiser.from_meanfield(
        approx, paths=False, ep_history=af.EPHistory(kl_tol=None), **kwargs
    )
    return optimiser, optimiser.run(approx, max_steps=max_steps)


def test_graph_with_one_factor(w, theta, w_message, theta_message):
    """
    Regression weights, a scattered value per row and a Gaussian likelihood of each: EP
    gives the marginals and the evidence of the joint posterior.
    """
    linear = g.LinearGaussianFactor(w, y=theta, sigma=SIGMA, A=X, b=OFFSET)
    graph = (
        w_message.as_factor(w, name="prior")
        * linear
        * theta_message.as_factor(theta, name="likelihood")
    )
    optimiser, approx = _fit(
        graph,
        {
            w: NormalMessage(np.zeros(N_WEIGHTS), np.full(N_WEIGHTS, 10.0)),
            theta: NormalMessage(np.zeros(N_ROWS), np.full(N_ROWS, 10.0)),
        },
    )
    assert isinstance(optimiser.factor_optimisers[linear], ExactFactorFit)

    G = np.concatenate([X, -np.eye(N_ROWS)], axis=1)
    mean, covariance, log_evidence = joint_gaussian(
        np.concatenate([W_MEAN, Y_MEAN]),
        np.concatenate([W_STD, Y_STD]) ** 2,
        [(G, -OFFSET, SIGMA)],
    )
    std = np.diagonal(covariance) ** 0.5
    assert approx.mean_field[w].mean == pytest.approx(mean[:N_WEIGHTS])
    assert approx.mean_field[w].sigma == pytest.approx(std[:N_WEIGHTS])
    assert approx.mean_field[theta].mean == pytest.approx(mean[N_WEIGHTS:])
    assert approx.mean_field[theta].sigma == pytest.approx(std[N_WEIGHTS:])
    assert approx.log_evidence == pytest.approx(log_evidence)


def test_a_factor_for_each_row(w, w_message):
    """
    Split into a factor for each value of y the weights' means are still exact. Their
    variances are not, because no message holds the weights' correlation.
    """
    x = X / np.array([1.0, 5.0, 0.2])
    y = Y_MEAN
    factors = [w_message.as_factor(w, name="prior")] + [
        g.LinearGaussianFactor(w, y=y[i], sigma=SIGMA[i], A=x[i], name=f"row{i}")
        for i in range(N_ROWS)
    ]
    _, approx = _fit(g.FactorGraph(factors), {w: w_message}, max_steps=20)

    mean, covariance, _ = joint_gaussian(W_MEAN, W_STD ** 2, [(x, y, SIGMA)])
    assert approx.mean_field[w].mean == pytest.approx(mean, rel=1e-5)
    assert approx.mean_field[w].variance != pytest.approx(
        np.diagonal(covariance), rel=1e-2
    )


def test_elements_a_factor_says_nothing_about(w, w_message):
    """
    Each factor constrains one weight only. Its message on the others must be flat, not
    the starting one.
    """
    y = Y_MEAN[:N_WEIGHTS]
    factors = [w_message.as_factor(w, name="prior")] + [
        g.LinearGaussianFactor(w, y=y[i], sigma=SIGMA[i], A=row, name=f"row{i}")
        for i, row in enumerate(np.eye(N_WEIGHTS))
    ]
    _, approx = _fit(
        g.FactorGraph(factors), {w: NormalMessage(np.full(N_WEIGHTS, 3.0), np.ones(3))}
    )

    mean, covariance, log_evidence = joint_gaussian(
        W_MEAN, W_STD ** 2, [(np.eye(N_WEIGHTS), y, SIGMA[:N_WEIGHTS])]
    )
    assert approx.mean_field[w].mean == pytest.approx(mean)
    assert approx.mean_field[w].variance == pytest.approx(np.diagonal(covariance))
    assert approx.log_evidence == pytest.approx(log_evidence)


def test_a_flat_variable(theta, theta_message):
    """
    A variable that only this factor constrains has a flat prior.
    """
    slope, offset = g.Variable("slope"), g.Variable("offset")
    linear = g.LinearGaussianFactor(
        [slope, offset], y=theta, sigma=SIGMA, A=[X[:, 0], np.ones(N_ROWS)]
    )
    graph = linear * theta_message.as_factor(theta, name="likelihood")
    _, approx = _fit(
        graph,
        {
            slope: NormalMessage(0.0, 1.0),
            offset: NormalMessage(0.0, 1.0),
            theta: NormalMessage(np.zeros(N_ROWS), np.ones(N_ROWS)),
        },
    )

    design = np.c_[X[:, 0], np.ones(N_ROWS)]
    total = np.diag(SIGMA ** 2 + Y_STD ** 2)
    covariance = np.linalg.inv(design.T @ np.linalg.inv(total) @ design)
    mean = covariance @ design.T @ np.linalg.inv(total) @ Y_MEAN
    log_evidence = (
        stats.multivariate_normal.logpdf(Y_MEAN, design @ mean, total)
        + np.log(2 * np.pi)
        + 0.5 * np.linalg.slogdet(covariance)[1]
    )
    for i, variable in enumerate((slope, offset)):
        assert approx.mean_field[variable].mean == pytest.approx(mean[i])
        assert approx.mean_field[variable].variance == pytest.approx(covariance[i, i])
    assert approx.log_evidence == pytest.approx(log_evidence)


def test_a_chain_of_factors():
    """
    A random walk seen through noise: a tree of scalars, on which EP is exact.
    """
    data, noise, step = np.array([0.3, 1.4, 1.1, 2.9]), 0.5, 0.8
    n = len(data)
    zs = [g.Variable(f"z{i}") for i in range(n)]
    factors = [NormalMessage(0.0, 2.0).as_factor(zs[0], name="start")]
    factors += [
        g.LinearGaussianFactor(a, y=b, sigma=step, name=f"step{i}")
        for i, (a, b) in enumerate(zip(zs, zs[1:]))
    ]
    factors += [
        g.LinearGaussianFactor(z, y=y, sigma=noise, name=f"data{i}")
        for i, (z, y) in enumerate(zip(zs, data))
    ]
    _, approx = _fit(g.FactorGraph(factors), {z: NormalMessage(0.0, 5.0) for z in zs})

    covariance = 2.0 ** 2 + step ** 2 * np.minimum.outer(np.arange(n), np.arange(n))
    marginal = covariance + noise ** 2 * np.eye(n)
    gain = covariance @ np.linalg.inv(marginal)
    posterior = covariance - gain @ covariance
    assert [approx.mean_field[z].mean for z in zs] == pytest.approx(gain @ data)
    assert [approx.mean_field[z].variance for z in zs] == pytest.approx(
        np.diagonal(posterior)
    )
    assert approx.log_evidence == pytest.approx(
        stats.multivariate_normal.logpdf(data, np.zeros(n), marginal)
    )


def test_a_truncated_cavity_is_fitted_numerically():
    """
    One variable with limits that hardly cut it: not a Normal message, so the update is
    the default optimiser's.
    """
    slope = af.TruncatedGaussianPrior(1.0, 0.3, lower_limit=0.0, upper_limit=10.0)
    x = np.array([1.0, 2.0, 3.0])
    y = np.array([1.4, 2.2, 3.9])
    factor = g.LinearGaussianFactor(slope, y=y, sigma=0.5, A=x)
    assert not factor.has_exact_projection(MeanField({slope: slope.message}))

    optimiser, approx = _fit(
        g.PriorFactor(slope) * factor,
        {slope: slope.message},
        default_optimiser=g.LaplaceOptimiser(),
    )
    assert isinstance(optimiser.factor_optimisers[factor], g.LaplaceOptimiser)

    mean, covariance, _ = joint_gaussian(
        np.array([1.0]), np.array([0.3 ** 2]), [(x[:, None], y, np.full(3, 0.5))]
    )
    assert approx.mean_field[slope].mean == pytest.approx(mean[0], abs=1e-3)
    assert approx.mean_field[slope].sigma == pytest.approx(
        covariance[0, 0] ** 0.5, rel=1e-3
    )


@pytest.mark.parametrize(
    "sigma",
    [
        g.Variable("sigma"),
        af.GaussianPrior(1.0, 0.1),
        [g.Variable("sigma")],
        af.Model(af.ex.Gaussian),
    ],
)
def test_sigma_cannot_be_a_variable(w, sigma):
    with pytest.raises(TypeError, match="sigma must be a fixed number or array"):
        g.LinearGaussianFactor(w, y=0.0, sigma=sigma)


@pytest.mark.parametrize("sigma", [0.0, -1.0, np.nan, np.inf, [1.0, 0.0]])
def test_sigma_must_be_positive_and_finite(w, sigma):
    with pytest.raises(ValueError, match="sigma must be"):
        g.LinearGaussianFactor(w, y=np.zeros(2), sigma=sigma)


def test_arguments_that_do_not_fit(w, theta, w_message, theta_message):
    with pytest.raises(TypeError, match="another x"):
        g.LinearGaussianFactor(w, y=0.0, sigma=1.0, b=theta)
    with pytest.raises(ValueError, match="only once"):
        g.LinearGaussianFactor([w, w], y=0.0, sigma=1.0)
    with pytest.raises(ValueError, match="one matrix for each x"):
        g.LinearGaussianFactor([w, theta], y=0.0, sigma=1.0, A=[1.0])

    cavity = MeanField({w: w_message, theta: theta_message})
    for A, message in ((X.T, "the matrix has shape"), (None, "without a matrix")):
        factor = g.LinearGaussianFactor(w, y=theta, sigma=1.0, A=A)
        with pytest.raises(ValueError, match=message):
            factor.calc_exact_projection(cavity)
        with pytest.raises(ValueError, match=message):
            factor(cavity.mean)


@pytest.mark.parametrize("normalised", [True, False])
def test_an_unconstrained_y_is_predicted(w, theta, w_message, theta_message, normalised):
    """
    A y that no other factor constrains integrates to one whatever x is.
    """
    factor = g.LinearGaussianFactor(
        w, y=theta, sigma=SIGMA, A=X, b=OFFSET, normalised=normalised
    )
    projection = factor.calc_exact_projection(
        MeanField({w: w_message, theta: theta_message.zeros_like()})
    )

    assert projection[w].mean == pytest.approx(W_MEAN)
    assert projection[w].sigma == pytest.approx(W_STD)
    assert projection[theta].mean == pytest.approx(X @ W_MEAN + OFFSET)
    assert projection[theta].variance == pytest.approx(SIGMA ** 2 + X ** 2 @ W_STD ** 2)
    constant = 0.0 if normalised else np.sum(np.log(SIGMA * np.sqrt(2 * np.pi)))
    assert projection.log_norm == pytest.approx(constant, abs=1e-10)


def test_a_prediction_in_a_graph(w, theta):
    """
    Its factor changes neither the fit nor the evidence, wherever the messages start.
    """
    fit = g.LinearGaussianFactor(w, y=1.4, sigma=0.5, name="data")
    prediction = g.LinearGaussianFactor(w, y=theta, sigma=0.5, A=2.0, name="prediction")
    graph = NormalMessage(1.0, 1.0).as_factor(w, name="prior") * fit * prediction
    _, approx = _fit(graph, {w: NormalMessage(50.0, 1.0), theta: NormalMessage(0.0, 1.0)})

    mean, variance = (1.0 + 1.4 / 0.25) / 5.0, 1.0 / 5.0
    assert approx.mean_field[w].mean == pytest.approx(mean)
    assert approx.mean_field[w].variance == pytest.approx(variance)
    assert approx.mean_field[theta].mean == pytest.approx(2.0 * mean)
    assert approx.mean_field[theta].variance == pytest.approx(0.25 + 4.0 * variance)
    assert approx.log_evidence == pytest.approx(
        stats.norm.logpdf(1.4, 1.0, 1.25 ** 0.5)
    )


@pytest.mark.parametrize("prior, sigma", [(1e3, 1e-4), (1e5, 1e-3), (1e6, 1e-6)])
def test_a_wide_prior_on_what_the_data_leave_free(w, prior, sigma):
    """
    One value of a sum of two weights. Their difference is left to the prior, and the
    precision matrix is singular in double precision.
    """
    factor = g.LinearGaussianFactor(w, y=3.0, sigma=sigma, A=[1.0, 1.0])
    projection = factor.calc_exact_projection(
        MeanField({w: NormalMessage(np.zeros(2), np.full(2, prior))})
    )

    marginal = 2 * prior ** 2 + sigma ** 2
    assert projection[w].mean == pytest.approx(np.full(2, 3.0 * prior ** 2 / marginal))
    assert projection[w].variance == pytest.approx(
        np.full(2, prior ** 2 * (prior ** 2 + sigma ** 2) / marginal)
    )
    assert projection.log_norm == pytest.approx(
        stats.norm.logpdf(3.0, 0.0, marginal ** 0.5)
    )


@pytest.mark.parametrize("n_rows", [1, 2, 6])
def test_undetermined_weights_are_refused(w, n_rows):
    """
    Three flat weights with fewer independent rows of data have no proper posterior.
    """
    A = np.random.default_rng(1).normal(size=(n_rows, N_WEIGHTS))
    A[:, 2] = 0.3 * A[:, 0] + 0.7 * A[:, 1]
    flat = NormalMessage(np.zeros(N_WEIGHTS), np.ones(N_WEIGHTS)).zeros_like()
    for matrix in (A, np.random.default_rng(1).normal(size=(2, N_WEIGHTS))):
        factor = g.LinearGaussianFactor(w, y=np.ones(len(matrix)), sigma=0.5, A=matrix)
        with pytest.raises(ValueError, match="x is not determined"):
            factor.calc_exact_projection(MeanField({w: flat}))


def test_the_constant_of_every_value_is_left_out(w, theta, w_message, theta_message):
    """
    One `sigma` for several values of y, as data and as a variable.
    """
    cavity = MeanField({w: w_message, theta: theta_message})
    for y in (np.ones(N_ROWS), theta):
        normalised, bare = (
            g.LinearGaussianFactor(w, y=y, sigma=0.3, A=X, normalised=n)
            .calc_exact_projection(cavity)
            .log_norm
            for n in (True, False)
        )
        constant = N_ROWS * np.log(0.3 * np.sqrt(2 * np.pi))
        assert bare - normalised == pytest.approx(constant)


@pytest.mark.parametrize("setting", ["sigma", "b"])
@pytest.mark.parametrize("y_shape, shape", [((), (3,)), ((3,), (3, 1)), ((3,), (2,))])
def test_settings_larger_than_y(w, theta, setting, y_shape, shape):
    """
    They would count each y several times.
    """
    kwargs = {"sigma": 1.0, setting: np.ones(shape)}
    with pytest.raises(ValueError, match=f"{setting} has shape"):
        g.LinearGaussianFactor(w, y=np.ones(y_shape), **kwargs)

    factor = g.LinearGaussianFactor(w, y=theta, **kwargs)
    values = {w: np.zeros(y_shape), theta: np.ones(y_shape)}
    message = NormalMessage(np.zeros(y_shape)[()], np.ones(y_shape)[()])
    for call in (
        lambda: factor(values),
        lambda: factor.func_jacobian(values),
        lambda: factor.calc_exact_projection(MeanField({w: message, theta: message})),
    ):
        with pytest.raises(ValueError, match=f"{setting} has shape"):
            call()


def test_x_and_its_matrices(w, theta):
    prior = af.GaussianPrior(0.0, 1.0)
    for x in (3.0, "w", [w, 3.0], [prior * 2], prior + 1):
        with pytest.raises(TypeError, match="x must be a variable"):
            g.LinearGaussianFactor(x, y=0.0, sigma=1.0)

    # A square design matrix is not a matrix for each x.
    with pytest.raises(TypeError, match="A must be a list"):
        g.LinearGaussianFactor([w, theta], y=np.zeros(2), sigma=1.0, A=np.eye(2))


@pytest.mark.parametrize("duplicate", [deepcopy, lambda f: pickle.loads(pickle.dumps(f))])
def test_copies(w, theta, duplicate):
    factor = g.LinearGaussianFactor(w, y=theta, sigma=SIGMA, A=X, b=OFFSET)
    values = {w: W_MEAN, theta: Y_MEAN}
    copied = duplicate(factor)

    assert copied(values).log_value == factor(values).log_value
    gradient, expected = (f.func_jacobian(values)[1].grad() for f in (copied, factor))
    assert gradient[w] == pytest.approx(expected[w])
