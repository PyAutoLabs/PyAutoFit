from collections.abc import Hashable
import math
from typing import Optional, Tuple, Union

import numpy as np

from autonerves import cached_property
from autofit.mapper.operator import LinearOperator
from autofit.messages.abstract import AbstractMessage
from .composed_transform import TransformedMessage
from .transform import (
    phi_transform,
    log_transform,
    multinomial_logit_transform,
    log_10_transform,
)
from .. import exc


def is_nan(value):
    is_nan_ = np.isnan(value)
    if isinstance(is_nan_, np.ndarray):
        is_nan_ = is_nan_.all()
    return is_nan_


def truncated_normal_moments(
    mean: Union[float, np.ndarray],
    sigma: Union[float, np.ndarray],
    lower_limit: Union[float, np.ndarray] = -math.inf,
    upper_limit: Union[float, np.ndarray] = math.inf,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    The mean, the variance and the log mass of a Gaussian cut to an interval.

    The closed forms, `mean + sigma (phi(a) - phi(b)) / Z` and its like for the
    variance, lose every digit when the interval is far in a tail or much narrower than
    `sigma`. The integrals are taken by Gauss-Legendre quadrature instead, in the
    distance from the highest point of the density in the interval and over the part of
    it where the density is above exp(-40) of its peak.

    The relative error of the mean's distance from the limit, and of the variance, is
    about 1e-14. The limits themselves are rounded, which adds about 1e-16 d / w for an
    interval d sigma from the mean and w sigma wide: 1e-6 with d = 1e5 and w = 1e-5. The
    error of the log mass is about 1e-16 d^2.

    Parameters
    ----------
    mean, sigma
        Of the Gaussian before it is cut.
    lower_limit, upper_limit
        The limits of the interval, which may be infinite.

    Returns
    -------
    The mean and variance within the interval, and the log of the probability that the
    uncut Gaussian gives to it.
    """
    a, b = (lower_limit - mean) / sigma, (upper_limit - mean) / sigma
    peak = np.clip(0.0, a, b)
    # The root of `|peak| t + t^2 / 2 = 40`.
    reach = 80.0 / (np.abs(peak) + np.sqrt(peak**2 + 80.0))
    low, high = np.maximum(a - peak, -reach), np.minimum(b - peak, reach)

    nodes, weights = np.polynomial.legendre.leggauss(100)
    half_width = 0.5 * (high - low)
    t = 0.5 * (high + low) + np.multiply.outer(nodes, half_width)
    density = np.exp(-0.5 * t**2 - peak * t)
    density = (density.T * weights).T

    total = density.sum(0)
    offset = (density * t).sum(0) / total
    variance = (density * (t - offset) ** 2).sum(0) / total
    log_mass = np.log(total * half_width) - 0.5 * peak**2 - 0.5 * np.log(2 * np.pi)

    # Measured from the limit the peak is at, not from the mean, which may be far away.
    origin = np.where(
        a > 0, lower_limit, np.where(b < 0, upper_limit, mean)
    )
    return origin + sigma * offset, sigma**2 * variance, log_mass


class TruncatedNormalMessage(AbstractMessage):

    def log_partition(self, xp=np) -> float:
        """
        Compute the log-partition function (normalizer) of the truncated Gaussian.

        For the exponential-family interface this is the full cumulant, made of
        two parts:

        1. the untruncated Gaussian log-partition ``A(η) = μ²/(2σ²) + log σ``
           (identical to ``NormalMessage.log_partition``), and
        2. the truncation-mass correction ``log Z`` with
           ``Z = Φ((b - μ)/σ) - Φ((a - μ)/σ)``, where Φ is the standard normal
           CDF and ``[a, b]`` are the truncation bounds.

        Previously only ``log Z`` was returned, dropping the Gaussian term. That
        made the generic exponential-family pdf integrate to
        ``σ·exp(μ²/2σ²)`` (e.g. 2.27 for the unit case) instead of 1.0 — the path
        the EP machinery consumes. Sampling and ``log_prior_from_value`` use a
        separate, correct path and were unaffected.

        Returns
        -------
        float
            The log-partition (log of the normalizing constant).
        """
        if xp is np:
            from scipy.special import log_ndtr
        else:
            from jax.scipy.special import log_ndtr

        # Untruncated Gaussian log-partition — see NormalMessage.log_partition.
        gaussian = (self.mean ** 2) / (2 * self.sigma ** 2) + xp.log(self.sigma)

        a = (self.lower_limit - self.mean) / self.sigma
        b = (self.upper_limit - self.mean) / self.sigma
        # Reflect upper-tail intervals so their CDFs stay distinguishable.
        upper_tail = a > 0
        log_upper = log_ndtr(xp.where(upper_tail, -a, b))
        log_lower = log_ndtr(xp.where(upper_tail, -b, a))

        # Mask zero mass before subtracting to avoid inf - inf and log(0).
        positive_mass = log_upper > log_lower
        difference = xp.where(positive_mass, log_lower, -xp.inf) - xp.where(
            positive_mass, log_upper, 0.0
        )
        log_Z = xp.where(
            positive_mass, log_upper + xp.log(-xp.expm1(difference)), -xp.inf
        )
        return gaussian + log_Z

    log_base_measure = -0.5 * np.log(2 * np.pi)

    @property
    def _support(self):
        return ((self.lower_limit, self.upper_limit),)

    _parameter_support = ((-np.inf, np.inf), (0, np.inf))

    def __init__(
        self,
        mean : Union[float, np.ndarray],
        sigma : Union[float, np.ndarray],
        lower_limit=-math.inf,
        upper_limit=math.inf,
        log_norm : Optional[float] = 0.0,
        id_ : Optional[Hashable] = None,
    ):
        """
        A Gaussian (Normal) message representing a probability distribution over a continuous variable.

        This message defines a Normal distribution parameterized by its mean and standard deviation (sigma).

        Parameters
        ----------
        mean
            The mean (μ) of the normal distribution.
        sigma
            The standard deviation (σ) of the distribution. Must be strictly positive.
        log_norm
            An additive constant to the log probability of the message. Used internally for message-passing normalization.
            Default is 0.0.
        id_
            An optional unique identifier used to track the message in larger probabilistic graphs or models.
        """
        if (np.array(sigma) < 0).any():
            raise exc.MessageException(
                f"TruncatedNormalMessage sigma cannot be negative, got sigma={sigma}."
            )

        # The truncation limits are *support*, not parameters: they are
        # stored as attributes by ``AbstractMessage.__init__`` and carried
        # through every rebuild via ``_support_kwargs`` (PyAutoFit#1559).
        super().__init__(
            mean,
            sigma,
            log_norm=log_norm,
            id_=id_,
            lower_limit=lower_limit,
            upper_limit=upper_limit,
        )

        self.mean, self.sigma = self.parameters

    @property
    def _support_kwargs(self) -> dict:
        return dict(lower_limit=self.lower_limit, upper_limit=self.upper_limit)

    def cdf(self, x: Union[float, np.ndarray], xp=np) -> Union[float, np.ndarray]:
        """
        Compute the cumulative distribution function (CDF) of the truncated Gaussian distribution
        at a given value or array of values `x`.

        The CDF is computed using `scipy.stats.truncnorm`, which handles the normalization
        over the truncated interval [lower_limit, upper_limit].

        Parameters
        ----------
        x
            The value(s) at which to evaluate the CDF.

        Returns
        -------
        The cumulative probability P(X ≤ x) under the truncated Gaussian.
        """
        from scipy.stats import truncnorm

        a = (self.lower_limit - self.mean) / self.sigma
        b = (self.upper_limit - self.mean) / self.sigma
        return truncnorm.cdf(x, a=a, b=b, loc=self.mean, scale=self.sigma)

    def ppf(self, x: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        """
        Compute the percent-point function (inverse CDF) of the truncated Gaussian distribution.

        This function maps a probability value `x` in [0, 1] to the corresponding value
        under the truncated Gaussian distribution.

        Parameters
        ----------
        x
            The cumulative probability or array of probabilities.

        Returns
        -------
        The value(s) corresponding to the input quantiles.
        """
        from scipy.stats import truncnorm

        a = (self.lower_limit - self.mean) / self.sigma
        b = (self.upper_limit - self.mean) / self.sigma
        return truncnorm.ppf(x, a=a, b=b, loc=self.mean, scale=self.sigma)

    def natural_parameters(self, xp=np) -> np.ndarray:
        """
        The pseudo-natural (canonical) parameters of a truncated Gaussian distribution.

        For a Gaussian with mean μ and standard deviation σ, the untruncated natural parameters η are:

            η₁ = μ / σ²
            η₂ = -1 / (2σ²)

        These are returned here even for the truncated case, but note that due to truncation,
        the distribution is no longer in the exponential family and the log-partition function
        depends on the lower and upper truncation limits.

        Returns
        -------
        A NumPy array containing the pseudo-natural parameters [η₁, η₂].
        """
        return self.calc_natural_parameters(self.mean, self.sigma, xp=xp)

    @staticmethod
    def calc_natural_parameters(mu : Union[float, np.ndarray], sigma : Union[float, np.ndarray], xp=np) -> np.ndarray:
        """
        Convert standard parameters of a Gaussian distribution (mean and standard deviation)
        into natural parameters used in its exponential family representation.

        This function does **not** directly account for truncation. In the case of a truncated Gaussian,
        these parameters are treated as pseudo-natural parameters, meaning they are defined analogously
        to the untruncated case but do not fully characterize the distribution. This is because truncation
        modifies the normalization constant (log-partition function), making the distribution fall outside
        the strict exponential family.

        For truncated Gaussians, any computations involving expectations, gradients, or log-partition
        functions must incorporate the effects of truncation separately.

        Parameters
        ----------
        mu
            Mean of the Gaussian distribution.
        sigma
            Standard deviation of the Gaussian distribution.

        Returns
        -------
        Natural parameters [η₁, η₂], where:
            η₁ = μ / σ²
            η₂ = -1 / (2σ²)
        """
        precision = 1 / sigma**2
        return xp.stack([mu * precision, -precision / 2])

    @staticmethod
    def invert_natural_parameters(natural_parameters : np.ndarray) -> Tuple[float, float]:
        """
        Convert natural parameters [η₁, η₂] back into standard parameters (mean and sigma)
        of a Gaussian distribution.

        For a truncated Gaussian, this inversion treats the natural parameters as if they
        came from an untruncated distribution. That is, the computed (mean, sigma) are
        the parameters of the *underlying* Gaussian prior to truncation.

        Parameters
        ----------
        natural_parameters
            The natural parameters [η₁, η₂] from the exponential family form.

        Returns
        -------
        The corresponding (mean, sigma) of the Gaussian distribution.
        """
        eta1, eta2 = natural_parameters
        mu = -0.5 * eta1 / eta2
        sigma = np.sqrt(-0.5 / eta2)
        return mu, sigma

    @staticmethod
    def to_canonical_form(x : Union[float, np.ndarray], xp=np) -> np.ndarray:
        """
        Convert a scalar input `x` to its sufficient statistics for the Gaussian exponential family.

        This form is unchanged by truncation, as sufficient statistics remain [x, x²] regardless
        of whether the distribution is truncated. However, note that for a truncated Gaussian,
        expectations (e.g. E[x], E[x²]) must be computed over the truncated support.

        Parameters
        ----------
        x
            Input data point or array of points.

        Returns
        -------
        The sufficient statistics [x, x²].
        """
        return xp.stack([x, x**2])

    @classmethod
    def invert_sufficient_statistics(cls, suff_stats: Tuple[float, float]) -> np.ndarray:
        """
        Convert sufficient statistics [E[x], E[x²]] into natural parameters [η₁, η₂].

        These moments are assumed to be expectations *under the truncated Gaussian* distribution,
        meaning that the inferred natural parameters correspond to the truncated form indirectly.

        Parameters
        ----------
        suff_stats
            First and second moments of the distribution.

        Returns
        -------
        Natural parameters of the Gaussian.
        """
        m1, m2 = suff_stats
        sigma = np.sqrt(m2 - m1**2)
        return cls.calc_natural_parameters(m1, sigma)

    @cached_property
    def variance(self) -> np.ndarray:
        """
        Return the variance σ² of the Gaussian distribution.
        """
        return self.sigma**2

    def sample(self, n_samples: Optional[int] = None) -> np.ndarray:
        """
        Draw samples from a truncated Gaussian distribution using inverse transform sampling.

        Samples are drawn from a standard Normal distribution, transformed using the mean and sigma,
        and then rejected if they fall outside the [lower_limit, upper_limit] bounds.

        Parameters
        ----------
        n_samples
            Number of samples to draw. If None, returns a single sample.

        Returns
        -------
        Sample(s) from the truncated Gaussian distribution.
        """
        from scipy.stats import truncnorm

        a, b = (self.lower_limit - self.mean) / self.sigma, (self.upper_limit - self.mean) / self.sigma
        shape = (n_samples,) + self.shape if n_samples else self.shape
        samples = truncnorm.rvs(a, b, loc=self.mean, scale=self.sigma, size=shape)

        return samples

    def kl(self, dist : "TruncatedNormalMessage") -> float:
        """
        The exact Kullback-Leibler divergence KL(self || dist) between two
        truncated Gaussians sharing the same support (#1332 F6).

        With p, q truncated to the same ``[a, b]``, standardised bounds
        ``α = (a − μ)/σ``, ``β = (b − μ)/σ``, truncation mass
        ``Z = Φ(β) − Φ(α)`` and the *truncated* moments ``m_p``, ``V_p`` of p:

            KL(p‖q) = log(σ_q/σ_p) + log(Z_q/Z_p)
                      + ½·[ (V_p + (m_p − μ_q)²)/σ_q² − (V_p + (m_p − μ_p)²)/σ_p² ]

        As the bounds recede (Z → 1, m_p → μ_p, V_p → σ_p²) this reduces to the
        untruncated Gaussian KL. Previously this method *used* the untruncated
        formula, which degrades as posterior mass approaches the bounds —
        directly distorting the ``EPHistory`` convergence metric for models
        built on ``af.TruncatedGaussianPrior`` (e.g. the HowToFit advanced chapter).

        Parameters
        ----------
        dist
            The target distribution for the KL divergence.

        Returns
        -------
        float
            The KL divergence KL(self || dist).
        """
        if (self.lower_limit != dist.lower_limit) or (self.upper_limit != dist.upper_limit):
            raise ValueError("KL divergence between truncated Gaussians with different support is not implemented.")

        from scipy.stats import truncnorm
        from autofit.mapper.prior._erf_helpers import _norm_cdf

        a_p = (self.lower_limit - self.mean) / self.sigma
        b_p = (self.upper_limit - self.mean) / self.sigma
        a_q = (self.lower_limit - dist.mean) / dist.sigma
        b_q = (self.upper_limit - dist.mean) / dist.sigma

        log_Z_p = np.log(_norm_cdf(b_p, np) - _norm_cdf(a_p, np))
        log_Z_q = np.log(_norm_cdf(b_q, np) - _norm_cdf(a_q, np))

        # Truncated mean and variance of p (scipy returns them for the
        # standardised bounds with loc/scale applied).
        m_p, V_p = truncnorm.stats(
            a_p, b_p, loc=self.mean, scale=self.sigma, moments="mv"
        )

        e_zp2 = (V_p + (m_p - self.mean) ** 2) / self.sigma**2
        e_zq2 = (V_p + (m_p - dist.mean) ** 2) / dist.sigma**2

        return (
            np.log(dist.sigma / self.sigma)
            + (log_Z_q - log_Z_p)
            + 0.5 * (e_zq2 - e_zp2)
        )

    @property
    def _parent(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        The mean and standard deviation of the Gaussian before it is truncated.
        """
        # `TruncatedNaturalNormal` overrides `mean` and `sigma` with other quantities.
        return TruncatedNormalMessage.invert_natural_parameters(
            self.natural_parameters()
        )

    def truncated_moments(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        The mean and variance of the truncated distribution.

        `mean` and `variance` are parameters: those of the Gaussian before it is
        truncated.
        """
        mean, variance, _ = truncated_normal_moments(
            *self._parent, self.lower_limit, self.upper_limit
        )
        return mean, variance

    def exact_kl(self, dist: "TruncatedNormalMessage") -> np.ndarray:
        """
        KL(self || dist) between the truncated distributions, also far from the limits.

        `kl` is the same quantity from a difference of normal CDFs. With `mean` more than
        about 6 `sigma` below the lower limit, or 35 above the upper one, it returns a
        wrong value, which can be negative, and then NaN or infinity. `kl` decides when
        an EP run stops and does not call this, as that would change when existing runs
        stop.

        With a mean d `sigma` outside the limits the absolute error is about 1e-16 d^2:
        1e-6 at d = 1e5. Beyond d = 1e7 the result is meaningless.

        It is infinite if `dist` does not cover the support of this message.
        """
        if (
            self.lower_limit < dist.lower_limit or self.upper_limit > dist.upper_limit
        ):
            return np.full(self.shape, np.inf)[()]

        mean_p, sigma_p = self._parent
        mean_q, sigma_q = dist._parent
        m, v, log_z_p = truncated_normal_moments(
            mean_p, sigma_p, self.lower_limit, self.upper_limit
        )
        _, _, log_z_q = truncated_normal_moments(
            mean_q, sigma_q, dist.lower_limit, dist.upper_limit
        )
        return (
            np.log(sigma_q / sigma_p)
            + log_z_q
            - log_z_p
            + 0.5 * (v + (m - mean_q) ** 2) / sigma_q**2
            - 0.5 * (v + (m - mean_p) ** 2) / sigma_p**2
        )

    @classmethod
    def from_mode(
        cls,
        mode: np.ndarray,
        covariance: Union[float, LinearOperator] = 1.0,
        **kwargs
    ) -> "TruncatedNormalMessage":
        """
        Construct a truncated Gaussian from its mode and covariance.

        For a Gaussian, the mode equals the mean. This method uses that identity to construct
        the message from point estimates.

        Parameters
        ----------
        mode
            The mode (same as mean for Gaussian).
        covariance
            The covariance or a linear operator with `.diagonal()` method.
        **kwargs
            Additional keyword arguments passed to the constructor, such as truncation bounds.

        Returns
        -------
        An instance of the TruncatedNormalMessage class.
        """
        if isinstance(covariance, LinearOperator):
            variance = covariance.diagonal()
        else:
            mode, variance = cls._get_mean_variance(mode, covariance)
        return cls(mode, np.abs(variance) ** 0.5, **kwargs)

    def _normal_gradient_hessian(
        self, x: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Compute the log-pdf, gradient, and Hessian of the truncated Gaussian
        with respect to ``x``.

        Inside the truncation support the gradient and Hessian are identical
        to the untruncated Gaussian's (the truncation normalisation ``Z`` and
        ``log σ`` are constants in ``x``). The ``logl`` value picks up an
        extra ``-log Z`` correction. Outside the support, ``logl`` is ``-inf``
        and the gradient is zeroed so the optimiser sees a flat region rather
        than NaNs that would crash linesearch.
        """
        return self._normal_gradient_hessian_from(self.mean, self.sigma, x)

    def _normal_gradient_hessian_from(
        self,
        mean: Union[float, np.ndarray],
        sigma: Union[float, np.ndarray],
        x: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        from autofit.mapper.prior._erf_helpers import _norm_cdf

        a = (self.lower_limit - mean) / sigma
        b = (self.upper_limit - mean) / sigma
        Z = _norm_cdf(b, np) - _norm_cdf(a, np)
        log_Z = np.log(Z) if Z > 0 else -np.inf

        shape = np.shape(x)
        if shape:
            x = np.asanyarray(x)
            deltax = x - mean
            hess_logl = -sigma ** -2
            grad_logl = deltax * hess_logl
            eta_t = 0.5 * grad_logl * deltax
            logl = self.log_base_measure + eta_t - np.log(sigma) - log_Z

            in_bounds = (x >= self.lower_limit) & (x <= self.upper_limit)
            logl = np.where(in_bounds, logl, -np.inf)
            grad_logl = np.where(in_bounds, grad_logl, 0.0)

            if shape[1:] == self.shape:
                hess_logl = np.repeat(
                    np.reshape(hess_logl, (1,) + np.shape(hess_logl)), shape[0], 0
                )

        else:
            deltax = x - mean
            hess_logl = -sigma ** -2
            grad_logl = deltax * hess_logl
            eta_t = 0.5 * grad_logl * deltax
            logl = self.log_base_measure + eta_t - np.log(sigma) - log_Z

            if not (self.lower_limit <= x <= self.upper_limit):
                logl = -np.inf
                grad_logl = 0.0

        return logl, grad_logl, hess_logl

    def logpdf_gradient(self, x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Return the gradient of the log-pdf of the Gaussian evaluated at `x`.

        Parameters
        ----------
        x
            Evaluation points.

        Returns
        -------
        Log-pdf values and gradients.
        """
        return self._normal_gradient_hessian(x)[:2]

    def logpdf_gradient_hessian(self, x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Return the gradient and Hessian of the log-pdf of the Gaussian at `x`.

        Parameters
        ----------
        x
            Evaluation points.

        Returns
        -------
        Gradient and Hessian of the log-pdf.
        """
        return self._normal_gradient_hessian(x)

    __name__ = "truncated_gaussian_prior"

    __default_fields__ = ("log_norm", "id_")

    def value_for(self, unit, xp=np):
        """
        Map a unit value in [0, 1] to a physical value drawn from this truncated Gaussian prior.

        For a truncated Gaussian, this is done using the percent-point function (inverse CDF)
        that accounts for the truncation bounds.

        Parameters
        ----------
        unit
            A unit value between 0 and 1 representing a uniform draw.
        xp
            Array-module to dispatch on (``numpy`` or ``jax.numpy``). Default ``numpy``.

        Returns
        -------
        A physical value sampled from the truncated Gaussian prior corresponding to the given unit.

        Examples
        --------
        >>> prior = af.TruncatedNormalMessage(mean=1.0, sigma=2.0, lower_limit=0.0, upper_limit=2.0)
        >>> physical_value = prior.value_for(unit=0.5)
        """
        from autofit.mapper.prior._erf_helpers import truncated_normal_value_for
        return truncated_normal_value_for(
            unit, self.mean, self.sigma, self.lower_limit, self.upper_limit, xp,
        )

    def log_prior_from_value(self, value: float, xp=np) -> float:
        """
        Compute the log prior probability of a given physical value under this truncated Gaussian prior.

        Returns ``log p(value)`` in density form, up to an additive constant, and
        ``-inf`` for values outside ``[lower_limit, upper_limit]``.

        The value-independent constants ``-log(sigma) - 0.5*log(2*pi)`` (the
        Gaussian normaliser) and ``-log(Z)`` (the truncation mass) are dropped, so
        this matches the constant-dropping convention already used by
        ``NormalMessage.log_prior_from_value`` (and Uniform / LogUniform / LogGaussian).
        Previously this method returned the *fully normalised* truncated density,
        making it the odd one out — harmless to posterior shape (constants cancel
        in the Metropolis ratio and nested samplers use the unit-cube transform),
        but inconsistent for anyone reading absolute ``log_prior`` values or doing
        evidence arithmetic. The dropped constant is recoverable via
        ``TruncatedGaussianPrior.log_normalisation``.

        Parameters
        ----------
        value
            A physical parameter value for which the log prior is evaluated.

        Returns
        -------
        The log prior density at the given value up to an additive constant, or
        -inf if outside the truncation bounds.
        """

        # Density-form quadratic, constants dropped (see docstring / NormalMessage).
        z = (value - self.mean) / self.sigma
        log_pdf = -0.5 * z ** 2

        # Truncation mask (must be xp.where for JAX).
        in_bounds = (self.lower_limit <= value) & (value <= self.upper_limit)

        return xp.where(in_bounds, log_pdf, -xp.inf)

    def __str__(self):
        """
        Generate a short string summary describing the prior for use in model summaries.
        """
        return (f"TruncatedNormalMessage, mean = {self.mean}, sigma = {self.sigma}, "
                f"lower_limit = {self.lower_limit}, upper_limit = {self.upper_limit}")

    def __repr__(self):
        """
        Return the official string representation of this Gaussian prior including
        the ID, mean, sigma, and optional bounds.
        """
        return (
            "<TruncatedNormalMessage id={} mean={} sigma={} "
            "lower_limit={} upper_limit={}>".format(
                self.id, self.mean, self.sigma, self.lower_limit, self.upper_limit
            )
        )

    @property
    def natural(self)-> "NaturalNormal":
        """
        Return a 'zeroed' natural parameterization of this Gaussian prior.

        Returns
        -------
        A natural form Gaussian with zeroed parameters but same configuration.
        """
        return TruncatedNaturalNormal.from_natural_parameters(
            self.natural_parameters() * 0.0, **self._init_kwargs
        )

    def zeros_like(self) -> "AbstractMessage":
        """
        Return a new instance of this prior with the same structure but zeroed natural parameters.

        Useful for initializing messages in variational inference frameworks.

        Returns
        -------
        A new prior object with zeroed natural parameters.
        """
        return self.natural.zeros_like()


class TruncatedNaturalNormal(TruncatedNormalMessage):
    """
    Identical to the TruncatedNormalMessage but allows non-normalised values,
    e.g negative or infinite variances
    """

    _parameter_support = ((-np.inf, np.inf), (-np.inf, 0))

    def __init__(
        self,
        eta1 : float,
        eta2 : float,
        lower_limit=-math.inf,
        upper_limit=math.inf,
        log_norm : Optional[float] = 0.0,
        id_ : Optional[Hashable] = None,
    ):
        """
        A natural parameterization of a Gaussian distribution.

        This class behaves like `TruncatedNormalMessage`, but allows non-normalized or degenerate distributions,
        including those with negative or infinite variance. This flexibility is useful in advanced
        inference settings like message passing or variational approximations, where intermediate
        natural parameter values may fall outside standard constraints.

        In natural form, the parameters `eta1` and `eta2` correspond to:
            - eta1 = mu / sigma^2
            - eta2 = -1 / (2 * sigma^2)

        Parameters
        ----------
        eta1
            First natural parameter, related to the mean.
        eta2
            Second natural parameter, related to the variance (must be < 0).
        log_norm
            Optional additive normalization term for use in message passing.
        id_
            Optional identifier for the distribution instance.
        """
        AbstractMessage.__init__(
            self,
            eta1,
            eta2,
            log_norm=log_norm,
            lower_limit=lower_limit,
            upper_limit=upper_limit,
            id_=id_,
        )

    @cached_property
    def sigma(self) -> float:
        """
        Return the standard deviation σ of the truncated Gaussian corresponding to
        the natural parameters and truncation limits.

        Uses scipy.stats.truncnorm to compute std dev on the truncated interval.

        Returns
        -------
        The truncated Gaussian standard deviation σ.
        """
        from scipy.stats import truncnorm

        precision = -2 * self.parameters[1]
        if precision <= 0 or np.isinf(precision) or np.isnan(precision):
            # Degenerate or invalid precision: fallback to NaN or zero
            return np.nan

        mean = -self.parameters[0] / (2 * self.parameters[1])
        std = precision ** -0.5

        a, b = (self.lower_limit - mean) / std, (self.upper_limit - mean) / std

        # Compute truncated std dev
        truncated_std = truncnorm.std(a, b, loc=mean, scale=std)
        return truncated_std

    @cached_property
    def mean(self) -> float:
        """
        Return the mean μ of the truncated Gaussian corresponding to the natural parameters
        and truncation limits.

        Uses scipy.stats.truncnorm to compute mean on the truncated interval.

        Returns
        -------
        The truncated Gaussian mean μ.
        """
        from scipy.stats import truncnorm

        precision = -2 * self.parameters[1]
        if precision <= 0 or np.isinf(precision) or np.isnan(precision):
            # Degenerate or invalid precision: fallback to NaN or zero
            return np.nan

        mean = -self.parameters[0] / (2 * self.parameters[1])
        std = precision**-0.5

        a, b = (self.lower_limit - mean) / std, (self.upper_limit - mean) / std

        # Compute truncated mean
        truncated_mean = truncnorm.mean(a, b, loc=mean, scale=std)
        return truncated_mean

    @staticmethod
    def calc_natural_parameters(
        eta1: float,
        eta2: float,
        lower_limit: float = -np.inf,
        upper_limit: float = np.inf,
        xp=np
    ) -> np.ndarray:
        """
        Return the natural parameters in array form (identity function for this class).

        Currently returns eta1 and eta2 ignoring truncation,
        but can be extended to adjust natural parameters based on truncation.

        Parameters
        ----------
        eta1
            The first natural parameter.
        eta2
            The second natural parameter.
        """
        return xp.stack([eta1, eta2])

    def natural_parameters(self, xp=np) -> np.ndarray:
        """
        Return the natural parameters of this distribution.
        """
        return self.calc_natural_parameters(*self.parameters, self.lower_limit, self.upper_limit, xp=xp)

    def _normal_gradient_hessian(
        self, x: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        # ``self.mean`` and ``self.sigma`` here are the truncated moments
        # (scipy.stats.truncnorm.mean / .std), not the underlying Gaussian.
        # The gradient/Hessian formula needs the underlying (μ, σ), which we
        # reconstruct from the natural parameters.
        precision = -2 * self.parameters[1]
        if np.any(precision <= 0) or np.any(np.isinf(precision)) or np.any(np.isnan(precision)):
            return np.nan, np.nan, np.nan
        mean_underlying = -self.parameters[0] / (2 * self.parameters[1])
        sigma_underlying = precision ** -0.5
        return self._normal_gradient_hessian_from(mean_underlying, sigma_underlying, x)

    @classmethod
    def invert_sufficient_statistics(
            cls,
            suff_stats: Tuple[float, float],
            lower_limit: float = -np.inf,
            upper_limit: float = np.inf
    ) -> np.ndarray:
        """
        Convert sufficient statistics back to natural parameters.

        Parameters
        ----------
        suff_stats
            Tuple of first and second moments: (mean, second_moment).

        Returns
        -------
        Natural parameters [eta1, eta2] recovered from the sufficient statistics.
        """
        m1, m2 = suff_stats
        precision = 1 / (m2 - m1**2)
        return cls.calc_natural_parameters(m1 * precision, -precision / 2, lower_limit, upper_limit)

    @staticmethod
    def invert_natural_parameters(natural_parameters: np.ndarray) -> np.ndarray:
        """
        Identity function for natural parameters (no inversion needed).

        Parameters
        ----------
        natural_parameters : np.ndarray
            Natural parameters [eta1, eta2].

        Returns
        -------
        np.ndarray
            The same input array.
        """
        return natural_parameters

    @classmethod
    def from_mode(
            cls,
            mode: np.ndarray,
            covariance: Union[float, LinearOperator] = 1.0,
            lower_limit: float = -np.inf,
            upper_limit: float = np.inf,
            **kwargs
    ) -> "NaturalNormal":
        """
        Construct a `NaturalNormal` distribution from mode and covariance.

        Parameters
        ----------
        mode
            The mode (mean) of the distribution.
        covariance
            Covariance of the distribution. If a `LinearOperator`, its inverse is used for precision.
        kwargs
            Additional keyword arguments passed to the constructor.

        Returns
        -------
        An instance of `NaturalNormal` with the corresponding natural parameters.
        """
        if isinstance(covariance, LinearOperator):
            precision = covariance.inv().diagonal()
        else:
            mode, variance = cls._get_mean_variance(mode, covariance)
            precision = 1 / variance

        return cls(mode * precision, -precision / 2, lower_limit=lower_limit, upper_limit=upper_limit, **kwargs)

    zeros_like = AbstractMessage.zeros_like

    @property
    def natural(self) -> "NaturalNormal":
        """
        Return self — already in natural form -- for clean API.
        """
        return self


UniformNormalMessage = TransformedMessage(TruncatedNormalMessage(0, 1), phi_transform)

Log10UniformNormalMessage = TransformedMessage(UniformNormalMessage, log_10_transform)

LogNormalMessage = TransformedMessage(TruncatedNormalMessage(0, 1), log_transform)
Log10NormalMessage = TransformedMessage(TruncatedNormalMessage(0, 1), log_10_transform)

# Support is the simplex
MultiLogitNormalMessage = TransformedMessage(
    TruncatedNormalMessage(0, 1), multinomial_logit_transform
)
