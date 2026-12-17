import copy
import pickle

import numpy as np
import pytest

import autofit as af


class MockModel:

    def __init__(self, priors_ordered_by_id):

        self.priors_ordered_by_id = priors_ordered_by_id


@pytest.mark.parametrize(
    "lower, upper, unit",
    [
        (0.0, 1.0, 0.5),
        (1.0, 3.0, 0.25),
        (-2.0, 2.0, 0.75),
    ]
)
def test__uniform_vectorized_vs_scalar(lower, upper, unit):

    prior = af.UniformPrior(lower_limit=lower, upper_limit=upper)

    # Scalar transform
    value = prior.value_for(unit=unit)

    # Vectorized transform
    model = MockModel(priors_ordered_by_id=[prior])
    vectorized = af.PriorVectorized(model=model)
    value_via_vectorized = vectorized(np.array([[unit]]))

    assert np.allclose(value, value_via_vectorized[0])


@pytest.mark.parametrize(
    "mean, sigma, unit",
    [
        (0.0, 1.0, 0.5),
        (5.0, 2.0, 0.25),
        (-3.0, 0.5, 0.75),
    ]
)
def test__gaussian_vectorized_vs_scalar(mean, sigma, unit):
    prior = af.GaussianPrior(mean=mean, sigma=sigma)
    value = prior.value_for(unit)

    model = MockModel(priors_ordered_by_id=[prior])
    vectorized = af.PriorVectorized(model=model)
    value_via_vectorized = vectorized(np.array([[unit]]))

    assert np.allclose(value, value_via_vectorized[0])


@pytest.mark.parametrize(
    "mean, sigma, lower, upper, unit",
    [
        (0.0, 1.0, -1.0, 1.0, 0.5),
        (5.0, 2.0, 3.0, 7.0, 0.25),
        (-3.0, 0.5, -3.5, -2.5, 0.75),
    ]
)
def test__truncated_gaussian_vectorized_vs_scalar(mean, sigma, lower, upper, unit):
    prior = af.TruncatedGaussianPrior(mean=mean, sigma=sigma, lower_limit=lower, upper_limit=upper)
    value = prior.value_for(unit)

    model = MockModel(priors_ordered_by_id=[prior])
    vectorized = af.PriorVectorized(model=model)
    value_via_vectorized = vectorized(np.array([[unit]]))

    assert np.allclose(value, value_via_vectorized[0])


@pytest.mark.parametrize(
    "lower, upper, unit",
    [
        (1.0, 10.0, 0.5),
        (0.1, 100.0, 0.25),
        (1e-3, 1e3, 0.75),
    ]
)
def test__log_uniform_vectorized_vs_scalar(lower, upper, unit):
    prior = af.LogUniformPrior(lower_limit=lower, upper_limit=upper)
    value = prior.value_for(unit)

    model = MockModel(priors_ordered_by_id=[prior])
    vectorized = af.PriorVectorized(model=model)
    value_via_vectorized = vectorized(np.array([[unit]]))

    assert np.allclose(value, value_via_vectorized[0])


class _ModelOf:
    def __init__(self, *priors):
        self.priors_ordered_by_id = list(priors)


ALL_PRIORS = [
    af.UniformPrior(0.0, 2.5),
    af.LogUniformPrior(1e-2, 1e2),
    af.GaussianPrior(1.0, 0.5),
    af.TruncatedGaussianPrior(1.0, 0.5, 0.0, 2.0),
    af.LogGaussianPrior(1.0, 0.5),
]
PRIOR_IDS = [type(prior).__name__ for prior in ALL_PRIORS]

UNITS = np.array([0.001, 0.16, 0.5, 0.84, 0.999])


def _cavity(prior):
    """
    The prior carrying a message EP could pass it: in its own family, narrower than
    the prior and displaced from it.
    """
    displaced = prior.project(
        samples=np.array([prior.value_for(unit) for unit in (0.5, 0.6, 0.7)]),
        log_weight_list=np.zeros(3),
    )
    return prior.with_message(prior.message * displaced.message)


@pytest.mark.parametrize("prior", ALL_PRIORS, ids=PRIOR_IDS)
def test__replaced_message__vectorized_follows_it(prior):
    """
    EP passes a cavity to a factor search by replacing the prior's message.
    """
    cavity = _cavity(prior)
    expected = np.array([cavity.value_for(unit) for unit in UNITS])
    original = np.array([prior.value_for(unit) for unit in UNITS])
    assert not np.allclose(expected, original)

    vectorized = af.PriorVectorized(model=_ModelOf(cavity))

    assert vectorized(UNITS[:, None])[:, 0] == pytest.approx(expected, rel=1e-8)
    assert vectorized(UNITS[1:2]) == pytest.approx(expected[1:2], rel=1e-8)


@pytest.mark.parametrize("prior", ALL_PRIORS, ids=PRIOR_IDS)
def test__unmodified__vectorized_vs_scalar(prior):
    expected = np.array([prior.value_for(unit) for unit in UNITS])
    vectorized = af.PriorVectorized(model=_ModelOf(prior))

    assert vectorized(UNITS[:, None])[:, 0] == pytest.approx(expected, rel=1e-8)


def test__unmodified__limits_fast_paths_are_bitwise_unchanged():
    uniform, log_uniform = ALL_PRIORS[:2]
    out = af.PriorVectorized(model=_ModelOf(uniform, log_uniform))(
        np.stack([UNITS, UNITS], axis=1)
    )
    log_lower, log_upper = np.log(1e-2), np.log(1e2)

    assert np.array_equal(out[:, 0], 0.0 + UNITS * (2.5 - 0.0))
    assert np.array_equal(
        out[:, 1], np.exp(log_lower + UNITS * (log_upper - log_lower))
    )


def test__modified_and_unmodified_priors_fill_their_own_columns():
    priors = ALL_PRIORS + [_cavity(prior) for prior in ALL_PRIORS]
    cube = np.random.default_rng(1).uniform(size=(7, len(priors)))

    out = af.PriorVectorized(model=_ModelOf(*priors))(cube)

    expected = np.array(
        [[prior.value_for(u) for prior, u in zip(priors, row)] for row in cube]
    )
    assert out == pytest.approx(expected, rel=1e-8)


def test__unsupported_prior_raises():
    class OtherPrior:
        pass

    with pytest.raises(af.exc.PriorException, match="OtherPrior"):
        af.PriorVectorized(model=_ModelOf(ALL_PRIORS[0], OtherPrior()))


def test__has_constructor_message():
    prior = af.UniformPrior(0.0, 2.5)
    cavity = _cavity(prior)

    for unmodified in (
        prior,
        prior.new(),
        copy.deepcopy(prior),
        pickle.loads(pickle.dumps(prior)),
    ):
        assert unmodified.has_constructor_message

    for modified in (
        cavity,
        cavity.new(),
        copy.deepcopy(cavity),
        pickle.loads(pickle.dumps(cavity)),
        prior.project(np.array([0.5, 1.0, 1.5]), np.zeros(3)),
    ):
        assert not modified.has_constructor_message
