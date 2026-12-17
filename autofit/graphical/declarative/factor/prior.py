import numpy as np

from autofit.graphical.factor_graphs.factor import FactorKW
from autofit.graphical.mean_field import MeanField
from autofit.mapper.prior.abstract import Prior
from autofit.mapper.prior_model.collection import Collection
from autofit.non_linear.analysis import Analysis
from autofit.messages.composed_transform import TransformedMessage
from autofit.tools.namer import namer


def _family(message):
    """
    The exponential family of a message and the transforms it is expressed through.
    """
    if isinstance(message, TransformedMessage):
        return type(message.base_message), tuple(map(type, message.transforms))
    return type(message), ()


class PriorFactor(FactorKW, Analysis):
    def __init__(self, prior: Prior):
        """
        A factor that wraps a prior.

        The prior is itself a message of the family used to approximate its variable,
        so its EP update is exact: the tilted distribution is the product of the
        cavity and the prior's message (`calc_exact_projection`). `EPOptimiser` uses
        that update unless an optimiser is given explicitly for this factor.

        A numerical fit of `factor` is not equivalent for a transformed prior. Its
        density in physical space (flat, for a `UniformPrior`) is multiplied there by
        a cavity density that already carries the transform's Jacobian, so the update
        loses the prior's own message.

        It also implements a prior_model and analysis so that it can be optimised by
        classic AutoFit optimisers.

        Parameters
        ----------
        prior
            A message/prior, usually of another factor. Prior factors
            are generated programmatically.
        """
        super().__init__(prior.factor, x=prior, name=namer(self.__class__.__name__))
        self.prior = prior
        self.label = f"PriorFactor({prior.label})"

        # `ExactFactorFit` picks the update from these. The wrapped function may
        # itself offer `calc_exact_update`, which carries no evidence.
        self._calc_exact_update = None
        self._calc_exact_projection = self.calc_exact_projection

    def has_exact_projection(self, mean_field) -> bool:
        """
        Whether the mean field represents this factor's variable in the prior's own
        family, which makes the update exact.
        """
        return _family(mean_field[self.prior]) == _family(self.prior.message)

    def calc_exact_projection(self, cavity_dist: MeanField) -> MeanField:
        """
        The tilted distribution, `cavity * prior`, in closed form.

        Its `log_norm` is the log of the integral of that product, the per-factor
        evidence `EPMeanField.log_evidence` expects.
        """
        if not self.has_exact_projection(cavity_dist):
            raise ValueError(
                f"{self.name}: the cavity is not in the family of the prior's message"
            )
        cavity = cavity_dist[self.prior]
        message = self.prior.message
        return MeanField(
            {self.prior: cavity * message},
            log_norm=np.sum(message.log_normalisation(cavity)),
        )

    @property
    def _unique_representation(self):
        return (
            self.prior,
            self.arg_names,
            self.args,
            self.deterministic_variables,
        )

    @property
    def prior_model(self) -> Collection:
        """
        A trivial prior model to conform to the expected interface.
        """
        return Collection(self.prior)

    @property
    def analysis(self) -> "PriorFactor":
        """
        This is the analysis class for a PriorFactor
        """
        return self

    def log_likelihood_function(self, instance, shared=None) -> float:
        """
        Compute the likelihood.

        The instance is a collection with a single argument expressing a
        possible value for this prior. The likelihood is computed by simply
        evaluating the prior's PDF for the given value.

        The `shared` argument (the cross-factor shared state of a
        `FactorGraphModel`) is accepted for a uniform calling convention but is
        not used by a prior factor.
        """
        return self.prior.factor(instance[0])

    @property
    def variable(self):
        return list(self.variables)[0]
