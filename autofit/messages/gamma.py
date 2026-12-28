import numpy as np

from autonerves import cached_property
from autofit.messages.abstract import AbstractMessage
from autofit.messages.utils import invpsilog


class GammaMessage(AbstractMessage):

    def log_partition(self, xp=np):
        if xp is np:
            from scipy.special import gammaln
        else:
            from jax.scipy.special import gammaln

        alpha, beta = GammaMessage.invert_natural_parameters(
            self.natural_parameters(xp=xp)
        )
        return gammaln(alpha) - alpha * xp.log(beta)

    log_base_measure = 0.0
    _support = ((0, np.inf),)
    _parameter_support = ((0, np.inf), (0, np.inf))

    def __init__(
            self,
            alpha=1.0,
            beta=1.0,
            log_norm=0.0,
            id_=None
    ):
        if isinstance(alpha, (np.ndarray, np.generic, float, int, list)):
            xp = np
        else:
            import jax.numpy as jnp

            xp = jnp

        super().__init__(
            alpha,
            beta,
            log_norm=log_norm,
            id_=id_,
            _xp=xp,
        )
        self.alpha, self.beta = self.parameters

    def value_for(self, unit: float) -> float:
        raise NotImplemented()

    def natural_parameters(self, xp=np) -> np.ndarray:
        return self.calc_natural_parameters(self.alpha, self.beta, xp=xp)

    @staticmethod
    def calc_natural_parameters(alpha, beta, xp=np):
        return xp.stack([alpha - 1, -beta])

    @staticmethod
    def invert_natural_parameters(natural_parameters):
        eta1, eta2 = natural_parameters
        return eta1 + 1, -eta2

    @staticmethod
    def to_canonical_form(x, xp=np):
        return xp.stack([xp.log(x), x])

    @classmethod
    def invert_sufficient_statistics(cls, suff_stats):
        logX, X = suff_stats
        alpha = invpsilog(logX - np.log(X))
        beta = alpha / X
        return cls.calc_natural_parameters(alpha, beta)

    @cached_property
    def mean(self):
        return self.alpha / self.beta

    @cached_property
    def variance(self):
        return self.alpha / self.beta ** 2

    def sample(self, n_samples=None):
        a1, b1 = self.parameters
        shape = (n_samples,) + self.shape if n_samples else self.shape
        return np.random.gamma(a1, scale=1 / b1, size=shape)

    @classmethod
    def from_mode(
        cls, mode, covariance, lower_limit=None, upper_limit=None, **kwargs
    ):
        """
        The message with the mean ``mode`` and the variance ``covariance``.

        For a Normal message these are its mode and curvature too, which gives the method
        its name. Here they are not: the mode and curvature of a skewed density have to be
        turned into a mean and variance first (`graphical.laplace.unconstrained`). The
        limits every message is given are the support, which a Gamma message has anyway.
        """
        m, V = cls._get_mean_variance(mode, covariance)

        # Match the requested mean m and variance V, consistent with the Normal
        # family. For a Gamma, mean = alpha / beta and variance = alpha / beta**2,
        # which inverts to alpha = m**2 / V, beta = m / V. The previous
        # ``alpha = 1 + m**2 * V`` had the variance the wrong way up (requesting
        # variance 0.25 produced 2.0, and 4.0 produced 0.235).
        alpha = m ** 2 / V
        beta = m / V
        return cls(alpha, beta, **kwargs)

    def kl(self, dist):
        """
        The Kullback-Leibler divergence KL(self || dist).

        Family-wide contract (#1332 F2): ``message.kl(other)`` returns
        ``KL(message || other)``, matching ``NormalMessage.kl``. Previously
        this method assigned ``P, Q = dist, self`` and returned the reverse
        direction ``KL(dist || self)`` — a graph mixing Normal and Gamma
        variables summed KLs measured in opposite directions inside
        ``EPHistory.kl_divergence``.

        Reference: https://arxiv.org/pdf/0911.4863.pdf
        """
        from scipy import special

        P, Q = self, dist
        return (
                (P.alpha - Q.alpha) * special.psi(P.alpha)
                - special.gammaln(P.alpha)
                + special.gammaln(Q.alpha)
                + Q.alpha * (np.log(P.beta / Q.beta))
                + P.alpha * (Q.beta / P.beta - 1)
        )

    def logpdf_gradient(self, x):
        logl = self.logpdf(x)
        eta1 = self.natural_parameters()[0]
        gradl = eta1 / x - self.beta
        return logl, gradl

    def logpdf_gradient_hessian(self, x):
        logl = self.logpdf(x)
        eta1 = self.natural_parameters()[0]
        gradl = eta1 / x
        hessl = -gradl / x
        gradl -= self.beta
        return logl, gradl, hessl
