import collections.abc
import copy
import inspect
import logging
import numpy as np
import typing
from typing import *

from autonerves import conf
from autonerves.class_path import get_class_path
from autonerves.exc import ConfigException
from autofit.mapper.model import ModelInstance, assert_not_frozen, frozen_cache
from autofit.mapper.model_object import ModelObject
from autofit.mapper.prior.abstract import Prior
from autofit.mapper.prior.constant import Constant
from autofit.mapper.prior.deferred import DeferredInstance
from autofit.mapper.prior.tuple_prior import TuplePrior
from autofit.mapper.prior_model.abstract import AbstractPriorModel
from autofit.mapper.prior_model.constraint import (
    MODEL_CONSTRAINT,
    MODEL_BALL_CONSTRAINT,
    MODEL_VALIDITY,
    ball_constraints_for,
    declares_ball_constraints,
    declares_model_constraint,
    declares_model_validity,
)
from autofit.mapper.prior_model.util import gather_namespaces
from autofit.tools.namer import namer

logger = logging.getLogger(__name__)

class_args_dict = dict()


class Model(AbstractPriorModel):
    """
    @DynamicAttrs
    """

    @property
    def name(self):
        return self.cls.__name__

    @property
    def has_model_constraint(self) -> bool:
        """
        Whether this component's class declares a model constraint.

        Resolved from ``cls`` rather than cached on the instance, so a model
        rebuilt or deserialised without going through ``__init__`` still reports
        correctly.
        """
        return declares_model_constraint(self.cls)

    @property
    def has_model_validity(self) -> bool:
        """
        Whether this component's class declares a validity test.

        Resolved from ``cls`` for the same reason as :attr:`has_model_constraint`.
        """
        return declares_model_validity(self.cls)

    @property
    def has_ball_constraints(self) -> bool:
        """
        Whether this component's class declares one or more ball constraints.

        Resolved from ``cls`` for the same reason as
        :attr:`has_model_constraint`: a model rebuilt or deserialised without
        going through ``__init__`` must still report correctly.
        """
        return declares_ball_constraints(self.cls)

    def __str__(self):
        prior_string = ", ".join(map(str, self.prior_tuples))
        return f"{self.name} {prior_string}"

    def __repr__(self):
        return f"<{self.__class__.__name__} {self}>"

    def as_model(self):
        return Model(self.cls)

    def __hash__(self):
        return self.id

    def __add__(self, other):
        if self.cls != other.cls:
            raise TypeError(
                f"Cannot add PriorModels with different classes "
                f"({self.cls.__name__} and {other.cls.__name__})"
            )
        return super().__add__(other)

    def __init__(
        self,
        cls,
        **kwargs,
    ):
        """
        The object a Python class is input into to create a model-component, which has free parameters that are fitted
        by a non-linear search.

        The ``Model`` object is flexible, and can create models from many input Python data structures
        (e.g. a list of classes, dictionary of classes, hierarchy of classes).

        For a complete description of the model composition API, see the **PyAutoFit** model API cookbooks:

        https://pyautofit.readthedocs.io/en/latest/cookbooks/model.html

        The Python class input into a ``Model`` to create a model component is written using the following format:

        - The name of the class is the name of the model component (e.g. ``Gaussian``).
        - The input arguments of the constructor are the parameters of the mode (e.g. ``centre``, ``normalization`` and ``sigma``).
        - The default values of the input arguments tell PyAutoFit whether a parameter is a single-valued float or a
        multi-valued tuple.

        [Rich explain everything else]

        Parameters
        ----------
        cls
            The class associated with this instance

        Examples
        --------

        class Gaussian:

            def __init__(
                self,
                centre=0.0,        # <- PyAutoFit recognises these
                normalization=0.1, # <- constructor arguments are
                sigma=0.01,        # <- the Gaussian's parameters.
            ):
                self.centre = centre
                self.normalization = normalization
                self.sigma = sigma

        model = af.Model(Gaussian)
        """
        super().__init__(
            label=namer(cls.__name__) if inspect.isclass(cls) else None,
        )
        if cls is self:
            return

        if not (inspect.isclass(cls) or inspect.isfunction(cls)):
            raise AssertionError(f"{cls} is not a class or function")

        self.cls = cls

        namespaces = gather_namespaces(cls)

        annotations = typing.get_type_hints(
            cls.__init__,
            namespaces,
            namespaces,
        )

        try:
            arg_spec = inspect.getfullargspec(cls)
            defaults = dict(
                zip(arg_spec.args[-len(arg_spec.defaults) :], arg_spec.defaults)
            )
            defaults = {
                key: value.default if hasattr(value, "default") else value
                for key, value in defaults.items()
            }
        except TypeError:
            defaults = {}

        args = self.constructor_argument_names

        if "settings" in defaults:
            del defaults["settings"]
        if "settings" in args:
            args.remove("settings")

        for arg in args:
            if isinstance(defaults.get(arg), str):
                continue

            if arg in kwargs:
                keyword_arg = kwargs[arg]
                if isinstance(keyword_arg, (list, dict)):
                    from autofit.mapper.prior_model.collection import Collection

                    ls = Collection(keyword_arg)

                    setattr(self, arg, ls)
                else:
                    keyword_arg = self._convert_value(keyword_arg)
                    setattr(self, arg, keyword_arg)
            elif arg in defaults and isinstance(defaults[arg], tuple):
                setattr(self, arg, self.make_tuple_prior(arg, len(defaults[arg])))
            elif arg in annotations and annotations[arg] is not float:
                spec = annotations[arg]

                if isinstance(spec, typing._GenericAlias) and spec.__origin__ is tuple:
                    setattr(self, arg, self.make_tuple_prior(arg, len(spec.__args__)))

                # noinspection PyUnresolvedReferences
                elif inspect.isclass(spec) and issubclass(spec, float):
                    from autofit.mapper.prior_model.annotation import (
                        AnnotationPriorModel,
                    )

                    setattr(self, arg, AnnotationPriorModel(spec, cls, arg))
                elif hasattr(spec, "__args__") and type(None) in spec.__args__:
                    setattr(self, arg, None)
                else:
                    annotation = annotations[arg]

                    if isinstance(annotation, str):
                        continue

                    if arg in defaults:
                        value = self._convert_value(defaults[arg])
                    elif (
                        (
                            hasattr(annotation, "__origin__")
                            and issubclass(
                                annotation.__origin__, collections.abc.Collection
                            )
                        )
                        or isinstance(annotation, collections.abc.Collection)
                        or issubclass(annotation, collections.abc.Collection)
                    ):
                        from autofit.mapper.prior_model.collection import Collection

                        value = Collection()
                    else:
                        value = Model(annotation)
                    setattr(self, arg, value)
            else:
                prior = self.make_prior(arg)
                if (
                    isinstance(prior, ConfigException)
                    and hasattr(cls, "__default_fields__")
                    and arg in cls.__default_fields__
                ):
                    prior = defaults[arg]
                setattr(self, arg, prior)
        for key, value in kwargs.items():
            if not hasattr(self, key):
                setattr(self, key, self._convert_value(value))

        # Surface a class-declared model constraint at composition time, so a
        # malformed declaration fails where the model is built rather than deep
        # inside a jitted likelihood. Nothing is stored on the instance: the
        # `__setattr__` above routes underscore-containing names into tuple
        # priors, so the authoritative lookup stays on `cls`.
        if MODEL_CONSTRAINT in vars(cls) and not declares_model_constraint(cls):
            raise AssertionError(
                f"{cls.__name__}.{MODEL_CONSTRAINT} must be callable; got "
                f"{vars(cls)[MODEL_CONSTRAINT]!r}"
            )

        if MODEL_VALIDITY in vars(cls) and not declares_model_validity(cls):
            raise AssertionError(
                f"{cls.__name__}.{MODEL_VALIDITY} must be callable; got "
                f"{vars(cls)[MODEL_VALIDITY]!r}"
            )

        # Same reasoning for the ball declaration: a malformed `(path, radius)`
        # entry fails here, where the model is built, rather than when a search
        # first asks the model for its index pairs.
        if MODEL_BALL_CONSTRAINT in vars(cls):
            ball_constraints_for(cls)

        # try:
        #     # noinspection PyTypeChecker
        #     register_pytree_node(
        #         self.cls,
        #         self.instance_flatten,
        #         self.instance_unflatten,
        #     )
        # except ValueError:
        #     pass

    @staticmethod
    def _convert_value(value):
        if inspect.isclass(value):
            value = Model(value)
        if isinstance(value, int):
            value = float(value)
        if isinstance(value, float):
            value = Constant(value)
        return value

    @property
    def direct_argument_names(self) -> List[str]:
        """
        The names of priors, constants and other attributes that are direct
        attributes of this model.
        """
        return [
            t.name
            for t in self.direct_prior_tuples
            + self.direct_prior_model_tuples
            + self.direct_instance_tuples
            + self.direct_deferred_tuples
            + self.direct_prior_tuples
        ]

    def instance_flatten(self, instance):
        """
        Flatten an instance of this model as a PyTree.
        """
        attribute_names = [
            name
            for name in self.direct_argument_names
            if hasattr(instance, name) and name not in self.constructor_argument_names
        ]
        return (
            (
                [getattr(instance, name) for name in self.constructor_argument_names],
                [getattr(instance, name) for name in attribute_names],
            ),
            (attribute_names,),
        )

    def instance_unflatten(self, aux_data, children):
        """
        Unflatten a PyTree into an instance of this model.

        Parameters
        ----------
        aux_data
        children

        Returns
        -------
        An instance of this model.
        """
        constructor_arguments, other_arguments = children
        attribute_names = aux_data[0]
        instance = self.cls(*constructor_arguments)
        for name, value in zip(attribute_names, other_arguments):
            setattr(instance, name, value)
        return instance

    def tree_flatten(self):
        """
        Flatten this model as a PyTree.

        The children are the model's direct priors and its direct
        ``TuplePrior`` attributes (e.g. a ``grid_offset`` tuple), so both
        survive ``tree_unflatten``. A model with neither flattens to empty
        children.

        Fixed direct attributes (e.g. a fixed sky level) are not priors, so
        they travel in the aux data and ``tree_unflatten`` restores them,
        rather than the rebuilt model falling back to a prior-config lookup.
        """
        tuples = list(self.direct_prior_tuples) + list(self.direct_tuple_priors)
        names = tuple(name for name, _ in tuples)
        children = tuple(value for _, value in tuples)
        return children, (names, self.cls, self._direct_fixed_tuples)

    @property
    def _direct_fixed_tuples(self):
        """
        (name, value) tuples for direct attributes that are fixed values: not
        priors, tuple priors or child models.
        """
        return tuple(
            (key, value)
            for key, value in self.__dict__.items()
            if not key.startswith("_")
            and key not in ("cls", "id")
            and not isinstance(value, (Prior, TuplePrior, AbstractPriorModel))
        )

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        """
        Unflatten a PyTree into a model.
        """
        names, cls_, fixed = aux_data
        arguments = {name: child for name, child in zip(names, children)}
        return cls(cls_, **dict(fixed), **arguments)

    def dict(self):
        return {"class_path": get_class_path(self.cls), **super().dict()}

    # noinspection PyAttributeOutsideInit
    @property
    def constructor_argument_names(self) -> List[str]:
        """
        The argument names of the constructor of the class of this model.

        The **bound** first argument is not a model parameter and is dropped:
        ``self`` for an ordinary ``__init__``, and ``cls`` when
        ``inspect.getfullargspec`` resolves the class through a custom
        ``__new__`` instead (e.g. ``Redshift(float)``, whose
        ``__new__(cls, redshift)`` otherwise made ``cls`` a parameter and
        overwrote ``Model.cls`` with its own ``ConfigException``).
        """
        if self.cls not in class_args_dict:
            try:
                class_args_dict[self.cls] = [
                    arg
                    for arg in inspect.getfullargspec(self.cls).args
                    if arg not in ("self", "cls")
                ]
            except TypeError:
                class_args_dict[self.cls] = []
        return class_args_dict[self.cls]

    def __eq__(self, other):
        return (
            isinstance(other, Model)
            and self.cls == other.cls
            and self.prior_tuples == other.prior_tuples
        )

    def make_prior(self, attribute_name):
        """
        Returns a prior for an attribute of a class with a given name. The prior is
        created by searching the default prior config for the attribute.

        Entries in configuration with a u become uniform priors; with a g become
        gaussian priors; with a c become instances.

        If prior configuration for a given attribute is not specified in the
        configuration for a class then the configuration corresponding to the parents
        of that class is searched. If no configuration can be found then a prior
        exception is raised.

        Parameters
        ----------
        attribute_name: str
            The name of the attribute for which a prior is created

        Returns
        -------
        prior: p.Prior
            A prior

        Raises
        ------
        exc.PriorException
            If no configuration can be found
        """
        cls = self.cls
        if isinstance(cls, ConfigException):
            return cls
        if not inspect.isclass(cls):
            # noinspection PyProtectedMember
            owner = inspect._findclass(cls)
            if owner is None:
                # A plain function has its own config path, but no class MRO.
                # The class lookup walks __bases__, so do not send it a function
                # (or None). Keep the actual model callable unchanged.
                path = f"{cls.__module__}.{cls.__name__}".split(".")
                for config in conf.instance.prior_config.prior_configs:
                    try:
                        prior_config = config(path + [attribute_name])
                    except KeyError:
                        continue
                    return Prior.from_dict(prior_config)
                raise ConfigException(
                    f"No prior config found for function {cls.__module__}."
                    f"{cls.__name__}, parameter {attribute_name!r}. "
                    "Add prior configuration or pass an explicit prior to Model."
                )
            cls = owner
        try:
            return Prior.for_class_and_attribute_name(cls, attribute_name)
        except ConfigException as e:
            return e

    def make_tuple_prior(self, name, length):
        tuple_prior = TuplePrior()
        for i in range(length):
            attribute_name = "{}_{}".format(name, i)
            setattr(tuple_prior, attribute_name, self.make_prior(attribute_name))
        return tuple_prior

    @assert_not_frozen
    def __setattr__(self, key, value):
        try:
            value.label = namer(key)
        except (AttributeError, TypeError):
            pass

        if key not in (
            "component_number",
            "phase_property_position",
            "mapping_name",
            "id",
            "_is_frozen",
            "_frozen_cache",
        ):
            try:
                if "_" in key:
                    name = key.split("_")[0]
                    tuple_prior = [v for k, v in self.tuple_prior_tuples if name == k][
                        0
                    ]
                    setattr(tuple_prior, key, value)
                    return

            except IndexError:
                pass

            if isinstance(value, float):
                value = Constant(value)
        try:
            super().__setattr__(key, value)
        except AttributeError as e:
            logger.exception(e)
            logger.exception(key)

    def __getattr__(self, item):
        try:
            if (
                "_" in item
                and item not in ("_is_frozen", "tuple_prior_tuples")
                and not item.startswith("_")
            ):
                return getattr(
                    [v for k, v in self.tuple_prior_tuples if item.split("_")[0] == k][
                        0
                    ],
                    item,
                )

        except IndexError:
            pass

        self.__getattribute__(item)

    @property
    def is_deferred_arguments(self):
        return len(self.direct_deferred_tuples) > 0

    # noinspection PyUnresolvedReferences
    def _instance_for_arguments(
        self,
        arguments: {ModelObject: object},
        ignore_assertions=False,
        xp=np,
    ):
        """
        Returns an instance of the associated class for a set of arguments

        Parameters
        ----------
        arguments: {Prior: float}
            Dictionary mapping_matrix priors to attribute analysis_path and value pairs

        Returns
        -------
            An instance of the class
        """
        if getattr(self, "_is_frozen", False):
            return self._instance_for_arguments_frozen(
                arguments, ignore_assertions=ignore_assertions, xp=xp
            )

        model_arguments = dict()
        attribute_arguments = {
            key: value
            for key, value in self.__dict__.items()
            if key in self.constructor_argument_names
        }

        for tuple_prior in self.tuple_prior_tuples:
            model_arguments[tuple_prior.name] = tuple_prior.prior.value_for_arguments(
                arguments
            )
        for prior_model_tuple in self.direct_prior_model_tuples:
            prior_model = prior_model_tuple.prior_model
            model_arguments[prior_model_tuple.name] = (
                prior_model.instance_for_arguments(
                    arguments, ignore_assertions=ignore_assertions, xp=xp
                )
            )

        prior_arguments = dict()

        for name, prior in self.direct_prior_tuples:
            try:
                prior_arguments[name] = arguments[prior]
            except KeyError as e:
                raise KeyError(f"No argument given for prior {name}") from e

        constructor_arguments = {
            **attribute_arguments,
            **model_arguments,
            **prior_arguments,
        }

        constructor_arguments = {
            key: value.value if isinstance(value, Constant) else value
            for key, value in constructor_arguments.items()
        }

        if self.is_deferred_arguments:
            return DeferredInstance(self.cls, constructor_arguments)

        if (
            inspect.isclass(self.cls)
            and issubclass(self.cls, Prior)
            and any(
                isinstance(value, tuple) for value in constructor_arguments.values()
            )
        ):
            # A Prior's constructor only takes scalars, so a tuple here can only be an
            # (lower, upper) bounds pair from errors_at_sigma / values_at_sigma. Every
            # other model class simply stores such a pair as an attribute, so store it
            # as an attribute here too instead of building a message from it. Scalar
            # arguments (median_pdf, max_log_likelihood) still construct the real prior.
            return ModelInstance(constructor_arguments)

        if not inspect.isclass(self.cls):
            owner = inspect._findclass(self.cls)
            if owner is None:
                result = self.cls(**constructor_arguments)
            else:
                result = object.__new__(owner)
                self.cls(result, **constructor_arguments)
        else:
            result = self.cls(**constructor_arguments)

        excluded = type(self)._cached_property_names()
        for key, value in self.__dict__.items():
            if (
                not hasattr(result, key)
                and not isinstance(value, Prior)
                and not key == "cls"
                and not key.startswith("_")
                and key not in excluded
            ):
                if isinstance(value, Model):
                    value = value.instance_for_arguments(
                        arguments, ignore_assertions=ignore_assertions, xp=xp
                    )
                elif isinstance(value, Constant):
                    value = value.value
                elif isinstance(value, Prior):
                    value = arguments[value]
                try:
                    setattr(result, key, value)
                except AttributeError:
                    pass

        return result

    @frozen_cache
    def _instance_plan(self):
        """
        The parts of ``_instance_for_arguments`` that depend only on the model's
        structure, never on the argument values: which attributes are constructor
        arguments, which are tuple priors / child models / priors, whether the
        model is deferred, how the class is constructed, and which attributes are
        candidates for being set on the instance after construction.

        Only ever built for a frozen model (whose ``__dict__`` cannot change) and
        cached until ``unfreeze()``; see ``_instance_for_arguments_frozen``.
        """
        cls = self.cls
        is_class = inspect.isclass(cls)
        excluded = type(self)._cached_property_names()
        constructor_argument_names = self.constructor_argument_names

        attribute_arguments = {
            key: value
            for key, value in self.__dict__.items()
            if key in constructor_argument_names
        }
        tuple_priors = tuple(
            (name, tuple_prior)
            for name, tuple_prior in self.direct_tuples_with_type(TuplePrior)
        )
        child_models = tuple(
            (name, prior_model)
            for name, prior_model in self.direct_tuples_with_type(AbstractPriorModel)
        )
        priors = tuple(
            (name, prior) for name, prior in self.direct_tuples_with_type(Prior)
        )
        # ``(key, value)`` pairs that pass every value-independent condition of the
        # post-construction loop; ``hasattr(result, key)`` is checked per call.
        post_construction = tuple(
            (key, value)
            for key, value in self.__dict__.items()
            if not isinstance(value, Prior)
            and not key == "cls"
            and not key.startswith("_")
            and key not in excluded
        )
        return (
            attribute_arguments,
            tuple_priors,
            child_models,
            priors,
            self.is_deferred_arguments,
            is_class and issubclass(cls, Prior),
            None if is_class else inspect._findclass(cls),
            post_construction,
        )

    def _instance_for_arguments_frozen(
        self,
        arguments: {ModelObject: object},
        ignore_assertions=False,
        xp=np,
    ):
        """
        ``_instance_for_arguments`` for a frozen model: identical behaviour, with
        the value-independent structure read from the cached ``_instance_plan``
        instead of being rediscovered from ``__dict__`` on every call.
        """
        (
            attribute_arguments,
            tuple_priors,
            child_models,
            priors,
            is_deferred,
            is_prior_class,
            found_class,
            post_construction,
        ) = self._instance_plan()

        constructor_arguments = dict(attribute_arguments)

        for name, tuple_prior in tuple_priors:
            constructor_arguments[name] = tuple_prior.value_for_arguments(arguments)
        for name, prior_model in child_models:
            constructor_arguments[name] = prior_model.instance_for_arguments(
                arguments, ignore_assertions=ignore_assertions, xp=xp
            )
        for name, prior in priors:
            try:
                constructor_arguments[name] = arguments[prior]
            except KeyError as e:
                raise KeyError(f"No argument given for prior {name}") from e

        constructor_arguments = {
            key: value.value if isinstance(value, Constant) else value
            for key, value in constructor_arguments.items()
        }

        if is_deferred:
            return DeferredInstance(self.cls, constructor_arguments)

        if is_prior_class and any(
            isinstance(value, tuple) for value in constructor_arguments.values()
        ):
            # See ``_instance_for_arguments``: a bounds pair on a Prior model.
            return ModelInstance(constructor_arguments)

        if found_class is not None:
            result = object.__new__(found_class)
            self.cls(result, **constructor_arguments)
        else:
            result = self.cls(**constructor_arguments)

        for key, value in post_construction:
            if not hasattr(result, key):
                if isinstance(value, Model):
                    value = value.instance_for_arguments(
                        arguments, ignore_assertions=ignore_assertions, xp=xp
                    )
                elif isinstance(value, Constant):
                    value = value.value
                try:
                    setattr(result, key, value)
                except AttributeError:
                    pass

        return result

    def gaussian_prior_model_for_arguments(self, arguments):
        """
        Returns a new instance of model mapper with a set of Gaussian priors based on \
        tuples provided by a previous nonlinear search.

        Parameters
        ----------
        arguments: [(float, float)]
            Tuples providing the mean and sigma of gaussians

        Returns
        -------
        new_model: ModelMapper
            A new model mapper populated with Gaussian priors
        """
        self.unfreeze()
        new_model = copy.deepcopy(self)

        new_model._assertions = list()

        model_arguments = {t.name: arguments[t.prior] for t in self.direct_prior_tuples}

        for tuple_prior_tuple in self.tuple_prior_tuples:
            setattr(
                new_model,
                tuple_prior_tuple.name,
                tuple_prior_tuple.prior.gaussian_tuple_prior_for_arguments(arguments),
            )
        for prior_tuple in self.direct_prior_tuples:
            setattr(new_model, prior_tuple.name, model_arguments[prior_tuple.name])
        for instance_tuple in self.direct_instance_tuples:
            setattr(new_model, instance_tuple.name, instance_tuple.instance)

        for name, prior_model in self.direct_prior_model_tuples:
            setattr(
                new_model,
                name,
                prior_model.gaussian_prior_model_for_arguments(arguments),
            )

        return new_model
