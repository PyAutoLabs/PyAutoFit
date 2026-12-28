import itertools
import random
from abc import ABC, abstractmethod
from copy import copy
from typing import Union, Tuple, Optional, Dict

import numpy as np

from autonerves import conf

from autofit import exc
from autofit.mapper.prior.arithmetic import ArithmeticMixin
from autofit.mapper.prior.constant import Constant
from autofit.mapper.prior.deferred import DeferredArgument
from autofit.mapper.variable import Variable
from autofit.messages.composed_transform import TransformedMessage


class Prior(Variable, ABC, ArithmeticMixin):
    __database_args__ = ("id_")

    _ids = itertools.count()

    #: Whether the support *excludes* the corresponding limit itself, i.e. whether
    #: the bound is ``value > limit`` rather than ``value >= limit``.
    #:
    #: Most priors are inclusive at their limits: ``UniformPrior.log_prior_from_value``
    #: is finite exactly on the bound. ``LogGaussianPrior`` is not — its support is the
    #: open ``(0, inf)`` — and a consumer that clips onto an exclusive bound lands on a
    #: point of zero density. These flags let such a consumer tell the two apart without
    #: a per-type ``isinstance`` switch (see ``non_linear.clipper.ClipperPriorBox``).
    #:
    #: Class attributes, deliberately: they are a property of the prior *family*, never
    #: of an instance, so they stay out of ``__dict__`` and out of the identifier.
    lower_limit_strict = False
    upper_limit_strict = False

    def __init__(self, message, id_=None):
        """
        An object used to mappers a unit value to an attribute value for a specific
        class attribute.

        Parameters
        ----------
        message

        """
        super().__init__(id_=id_)
        self.message = message
        self._constructor_message = message
        message.id_ = self.id

        self.width_modifier = None

    @property
    def has_constructor_message(self) -> bool:
        """
        Whether this prior still carries the message its constructor built, so that
        closed-form expressions in the constructor arguments (e.g. the limits of a
        ``UniformPrior``) describe its distribution.

        ``False`` once ``with_message`` or ``project`` has replaced the message, as
        expectation propagation does when it passes a cavity to a factor search: the
        distribution is then the message's, and the constructor arguments no longer
        describe it.

        A prior unpickled from a version without this record has no
        ``_constructor_message`` and is taken to be unmodified.
        """
        constructor_message = self.__dict__.get("_constructor_message")
        return constructor_message is None or self.message is constructor_message

    def _message_log_prior_from_value(self, value, xp=np):
        """
        ``log_prior_from_value`` of a bounded prior whose message has been replaced:
        the message's density inside the limits and ``-inf`` outside them.

        A value on a limit, where a transform to base space is infinite, is evaluated
        just inside it.
        """
        lower, upper = self.lower_limit, self.upper_limit
        value = xp.asarray(value, dtype=float)
        in_bounds = (value >= lower) & (value <= upper)

        nudge = 4.0 * np.finfo(value.dtype).eps
        inside = xp.clip(
            value,
            lower + nudge * max(abs(lower), upper - lower),
            upper - nudge * max(abs(upper), upper - lower),
        )
        log_prior = xp.where(
            in_bounds, self.message.log_prior_from_value(inside, xp=xp), -xp.inf
        )
        return log_prior[()] if xp is np else log_prior

    def _message_log_normalisation(self, xp=np):
        """
        The constant ``log_prior_from_value`` drops when the message has been replaced:
        that of the Gaussian base message.
        """
        message = getattr(self.message, "base_message", self.message)
        return -xp.log(message.sigma) - 0.5 * xp.log(2.0 * np.pi)

    @property
    def _tree_aux_data(self) -> tuple:
        """
        The static part of this prior's PyTree: empty, or the replaced message, which
        the constructor arguments that form the children do not describe.
        """
        return () if self.has_constructor_message else (self.message,)

    def log_normalisation(self, xp=np) -> float:
        """
        The additive constant dropped from :meth:`log_prior_from_value`.

        By contract ``log_prior_from_value`` returns the log prior density *up to
        an additive constant*: the value-independent normaliser is dropped because
        it is irrelevant to posterior shape (it cancels in the Metropolis ratio,
        and nested samplers use the unit-cube transform rather than the prior
        density). This is harmless for sampling but means absolute ``log_prior``
        values are not comparable across prior types.

        For code that needs the *fully normalised* log density — e.g. evidence or
        Bayes-factor arithmetic — the normalised value is::

            log_prior_from_value(value) + log_normalisation()

        The default is ``0.0`` (constant unknown / already normalised). Priors with
        a known closed-form normaliser override this.
        """
        return 0.0

    def logpdf(self, x, xp=np):
        """
        The normalised log probability density of this prior at a physical value: its
        exponential integrates to one over the prior's support.

        This is not ``self.message.logpdf`` for a prior whose message is a
        ``TransformedMessage`` (uniform, log uniform and log gaussian). That method is
        the density of the message's *base* variable, without the Jacobian of the
        transform, which is the convention of the expectation propagation internals.
        They evaluate messages, not priors, so they do not use this method. Methods
        reached through the message, such as ``logpdf_gradient``, keep its convention
        (PyAutoFit#1498).

        Parameters
        ----------
        x
            The physical value(s) at which to evaluate the density.
        xp
            Array-module to dispatch on (``numpy`` or ``jax.numpy``). Default ``numpy``.
        """
        if isinstance(self.message, TransformedMessage):
            x = xp.asarray(x)
            return self.log_prior_from_value(x, xp=xp) + self.log_normalisation(xp=xp)
        return self.message.logpdf(x, xp=xp)

    def pdf(self, x, xp=np):
        """
        The probability density of this prior at a physical value. See ``logpdf``.
        """
        return xp.exp(self.logpdf(x, xp=xp))

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        """
        Create a prior from a flattened PyTree

        Parameters
        ----------
        aux_data
            Auxiliary information that remains unchanged including
            the keys of the dict
        children
            Child objects subject to change

        Returns
        -------
        An instance of this class
        """
        prior = cls(*children)
        return prior.with_message(*aux_data) if aux_data else prior

    def unit_value_for(self, physical_value: float) -> float:
        """
        Compute the unit value between 0 and 1 for the physical value.
        """
        return self.message.cdf(physical_value)

    def with_message(self, message):
        """Return a copy of this prior with a different message (distribution).

        Parameters
        ----------
        message
            The new message object defining the prior's distribution.

        Returns
        -------
        Prior
            A copy of this prior using the new message.
        """
        new = copy(self)
        new.message = message
        return new

    def new(self):
        """
        Returns a copy of this prior with a new id assigned making it distinct
        """
        new = copy(self)
        new.id = next(self._ids)
        return new

    @abstractmethod
    def with_limits(self, lower_limit: float, upper_limit: float) -> "Prior":
        """
        Create a new instance of the same prior class with the passed limits.
        """

    @property
    def factor(self):
        """
        A callable PDF used as a factor in factor graphs
        """
        return self.message.factor

    @staticmethod
    def for_class_and_attribute_name(cls, attribute_name):
        """Create a prior from the configuration for a given class and attribute.

        Looks up the prior type and parameters in the prior config files
        for the specified class and attribute name.

        Parameters
        ----------
        cls
            The model class whose config is looked up.
        attribute_name
            The name of the attribute on that class.

        Returns
        -------
        Prior
            A prior instance constructed from the config entry.
        """
        prior_dict = conf.instance.prior_config.for_class_and_suffix_path(
            cls, [attribute_name]
        )
        return Prior.from_dict(prior_dict)

    def random(
        self,
        lower_limit : float = 0.0,
        upper_limit : float = 1.0
    ) -> float:
        """
        A random value sampled from this prior
        """
        return self.value_for(
            random.uniform(
                lower_limit,
                upper_limit,
            )
        )

    def value_for(self, unit, xp=np):
        """
        Return a physical value for a value between 0 and 1 with the transformation
        described by this prior.

        Parameters
        ----------
        unit
            A unit value between 0 and 1.
        xp
            Array-module to dispatch on (``numpy`` or ``jax.numpy``). Default ``numpy``.
            Concrete subclasses override this method to provide a JAX-traceable
            closed-form when ``xp`` is ``jax.numpy``; the base path delegates to
            the message stack which is scipy-backed and NumPy-only.

        Returns
        -------
        A physical value, mapped from the unit value accoridng to the prior.
        """
        return self.message.value_for(unit)

    def instance_for_arguments(
        self,
        arguments,
        ignore_assertions=False,
        xp=np,
    ):
        """Look up this prior's value in an arguments dictionary.

        Parameters
        ----------
        arguments
            A dictionary mapping Prior objects to physical values.
        ignore_assertions
            Unused for priors (present for interface compatibility).
        xp
            Unused for direct prior lookup. Accepted so compound prior models can
            propagate their selected NumPy/JAX backend recursively.
        """
        _ = ignore_assertions, xp
        return arguments[self]

    def project(self, samples, log_weight_list):
        """Project this prior given samples and log weights from a search.

        Returns a copy of this prior whose message has been updated to
        reflect the posterior information from the samples.

        Parameters
        ----------
        samples
            Array of sample values for this parameter.
        log_weight_list
            Log weights for each sample. These must be log (not linear)
            importance weights: the projection exponentiates them for its
            weighted moment match. Passing linear weights makes every sample
            count almost equally, which drags the projected message towards
            the prior bounds (see PyAutoFit#1382).
        """
        result = copy(self)
        try:
            result.message = self.message.project(
                samples=samples,
                log_weight_list=log_weight_list,
                id_=self.id,
                **self.message._support_kwargs,
            )
        except exc.ProjectionException as e:
            raise exc.ProjectionException(
                f"Projecting prior id={self.id} ({type(self).__name__}) failed: {e}"
            ) from e
        return result

    def __getattr__(self, item):
        if item in ("__setstate__", "__getstate__"):
            raise AttributeError(item)
        return getattr(self.message, item)

    def __eq__(self, other):
        # Priors are numbered from their own counter (``Prior._ids``), so an id
        # only identifies a prior among other priors: a non-``Prior`` operand
        # (a plain ``Variable``, the ``FactorValue`` sentinel, ...) is never
        # equal, whatever its id. ``Variable.__eq__`` applies the same rule in
        # the other direction so the comparison is symmetric.
        return isinstance(other, Prior) and self.id == other.id

    def __ne__(self, other):
        return not self.__eq__(other)

    def __hash__(self):
        return hash(self.id)

    def __repr__(self):
        return "<{} id={}>".format(
            self.__class__.__name__, self.id,
        )

    def __str__(self):
        """The line of text describing this prior for the model_mapper.info file"""
        return f"{self.__class__.__name__} [{self.id}], {self.parameter_string}"

    @property
    @abstractmethod
    def parameter_string(self) -> str:
        """A human-readable string summarizing this prior's parameters.

        Subclasses must implement this to return a description such as
        ``"mean = 0.0, sigma = 1.0"`` or ``"lower_limit = 0.0, upper_limit = 1.0"``.
        """
        pass

    def __float__(self):
        # ``value_for`` may return a ``np.float64``, which Python deprecates here.
        return float(self.value_for(0.5))

    @classmethod
    def from_dict(
        cls,
        prior_dict: dict,
        reference: Optional[Dict[str, str]] = None,
        loaded_ids: Optional[Dict[int, "Prior"]] = None,
    ) -> Union["Prior", DeferredArgument]:
        """
        Returns a prior from a JSON representation.

        Parameters
        ----------
        prior_dict : dict
            A dictionary representation of a prior including a type (e.g. Uniform) and all constructor arguments.
        reference
            A dictionary mapping prior ids to the priors they reference.
        loaded_ids
            A dictionary mapping prior ids to the priors they have loaded.

        Returns
        -------
        An instance of a child of this class.
        """
        loaded_ids = {} if loaded_ids is None else loaded_ids
        id_ = prior_dict.get("id")
        try:
            return loaded_ids[id_]
        except KeyError:
            pass
        if prior_dict["type"] == "Deferred":
            return DeferredArgument()

        from .uniform import UniformPrior
        from .log_uniform import LogUniformPrior
        from .gaussian import GaussianPrior
        from .log_gaussian import LogGaussianPrior
        from .truncated_gaussian import TruncatedGaussianPrior

        prior_type_dict = {
            "Uniform": UniformPrior,
            "LogUniform": LogUniformPrior,
            "Gaussian": GaussianPrior,
            "LogGaussian": LogGaussianPrior,
            "TruncatedGaussian" : TruncatedGaussianPrior,
            "Constant": Constant,
        }

        # noinspection PyProtectedMember
        prior = prior_type_dict[prior_dict["type"]](
            **{
                key: value
                for key, value in prior_dict.items()
                if key not in ("type", "width_modifier", "limits", "id")
            },
        )
        if id_ is not None:
            loaded_ids[id_] = prior

        return prior

    def dict(self) -> dict:
        """
        A dictionary representation of this prior
        """
        prior_dict = {
            "type": self.name_of_class(),
            "id": self.id,
        }
        return prior_dict

    @classmethod
    def name_of_class(cls) -> str:
        """
        A string name for the class, with the prior suffix removed.
        """
        return cls.__name__.replace("Prior", "")

    @property
    def limits(self) -> Tuple[float, float]:
        """The (lower, upper) bounds of this prior.

        Derived from ``lower_limit`` / ``upper_limit`` rather than stated
        separately, so the two cannot disagree. They used to: this property
        returned a hardcoded ``(-inf, inf)`` for every prior that did not
        override it, which was right for ``GaussianPrior`` and wrong for
        ``LogGaussianPrior``, whose support is ``(0, inf)``.

        Use ``lower_limit_strict`` / ``upper_limit_strict`` to tell whether the
        support includes the bounds returned here.
        """
        return (float(self.lower_limit), float(self.upper_limit))

    def gaussian_prior_model_for_arguments(self, arguments):
        """Look up this prior in an arguments dict and return the mapped value.

        Used during prior replacement workflows where each prior is mapped
        to a new prior or fixed value via an arguments dictionary.

        Parameters
        ----------
        arguments
            A dictionary mapping Prior objects to their replacement values.
        """
        return arguments[self]
