import inspect
import json
import sys
from collections.abc import Iterable
from hashlib import md5
from typing import Optional

import numpy as np

from autonerves.class_path import get_class_path

# floats are rounded to this increment so floating point errors
# have no impact on identifier value
RESOLUTION = 1e-8


class IdentifierField:
    """
    A field that the identifier depends on.

    If the value of the field is changed then the identifier
    must be recomputed prior to use.
    """

    def __set_name__(self, owner: object, name: str):
        """
        Called on instantiation

        Parameters
        ----------
        owner
            The object for which this field is an attribute
        name
            The name of the attribute
        """
        self.private = f"_{name}"
        setattr(owner, self.private, None)

    def __get__(self, obj: object, objtype=None) -> Optional:
        """
        Retrieve the value of this field.

        Parameters
        ----------
        obj
            The object for which this field is an attribute
        objtype

        Returns
        -------
        The value (or None if it has not been set)
        """
        return getattr(obj, self.private)

    def __set__(self, obj, value):
        """
        Set a value for this field

        Parameters
        ----------
        obj
            The object for which the field is an attribute
        value
            A new value for the attribute
        """
        obj._identifier = None
        setattr(obj, self.private, value)


def _assertion_operands(assertion) -> list:
    """
    The operands of an assertion, in order.

    A `CompoundAssertion` joins two assertions as `assertion_1` and `assertion_2`. Every
    other assertion is a `CompoundPrior`, which holds its two sides in `_left` and
    `_right`; its public aliases are named after the caller's local variables, so they
    are not a stable component of an identifier.

    Parameters
    ----------
    assertion
        An assertion attached to a model.

    Returns
    -------
    The operands of the assertion, in order.
    """
    if hasattr(assertion, "assertion_1"):
        return [assertion.assertion_1, assertion.assertion_2]
    if hasattr(assertion, "_left"):
        return [assertion._left, assertion._right]
    return []


def _is_concrete_jax_array(value) -> bool:
    """
    Whether ``value`` is a JAX array holding values, as opposed to a tracer.

    A JAX array can only exist once JAX has been imported, so JAX is looked up rather
    than imported and hashing a model never pays for (or requires) it.
    """
    jax = sys.modules.get("jax")
    array_type = getattr(jax, "Array", None)
    if array_type is None or not isinstance(value, array_type):
        return False
    return not isinstance(value, jax.core.Tracer)


def _python_values_of_jax_array(array):
    """
    The values of a JAX array as (nested lists of) Python scalars, so that it hashes
    like the NumPy array or Python values it equals.
    """
    jax = sys.modules["jax"]
    if jax.dtypes.issubdtype(array.dtype, jax.dtypes.prng_key):
        # A typed PRNG key refuses conversion to NumPy: use the integers it wraps.
        array = jax.random.key_data(array)
    return np.asarray(array).tolist()


TAGGED_ENCODING = "autofit.identifier.analysis_tag/1"
"""
The ``encoding`` of a tagged identifier's description (``Identifier.description``).
"""


def _tagged_description(description: str) -> bool:
    """
    Whether ``description`` is a tagged identifier's description (a JSON object
    naming ``TAGGED_ENCODING``) rather than an untagged one (``hash_list`` lines).
    """
    if not description.startswith("{"):
        return False
    try:
        document = json.loads(description)
    except ValueError:
        return False
    return isinstance(document, dict) and document.get("encoding") == TAGGED_ENCODING


CUSTOM_IDENTIFIER_FILE = ".custom_identifier"
"""
The file an output with a custom ``identifier=`` string records that literal string
in (``AbstractPaths.save_identifier``); readers prefer it to ``.identifier``.
"""


def identifier_from_description(description: str) -> str:
    """
    The identifier (``str(Identifier)``) whose ``description`` is ``description``,
    e.g. as persisted in an output's ``.identifier`` file.
    """
    if _tagged_description(description):
        return md5(description.encode("utf-8")).hexdigest()
    return md5(".".join(description.split("\n")).encode("utf-8")).hexdigest()


def settings_for_model(search, model):
    """
    The search with the settings it fits ``model`` with, which are those to hash. A search
    has a ``for_model`` method if the default of a setting depends on the model
    (``AbstractMultiStartGradient.for_model``). Any other object is returned as it is.
    """
    for_model = getattr(type(search), "for_model", None)
    if for_model is None or model is None:
        return search
    return for_model(search, model)


class Identifier:
    def __init__(self, obj, analysis_tag: Optional[str] = None):
        """
        Wraps an object and recursively generates an identifier

        The version can be set in general.ini (output/identifier_version). It can
        be overridden by specifying it explicitly in the constructor.

        Parameters
        ----------
        obj
            The object hashed into the identifier.
        analysis_tag
            An ``Analysis.identifier_tag``. ``None`` (the default) hashes exactly as
            before the tag existed: the md5 of the ``hash_list`` joined by ``.``. A tag
            switches to a structured encoding instead, the md5 of a JSON document
            holding the ``hash_list`` and the tag separately (``description``). Joining
            the tag into the ``hash_list`` would let an untagged ``unique_tag`` such as
            ``"analysis_tag.north"`` hash like the tag ``"north"``; the JSON document
            starts with ``{`` where every untagged preimage starts with a class name,
            so no untagged identifier can equal a tagged one.
        """
        self.hash_list = list()
        self.analysis_tag = analysis_tag
        self._add_value_to_hash_list(obj)

    @property
    def description(self):
        if self.analysis_tag is None:
            return "\n".join(self.hash_list)
        return json.dumps(
            {
                "encoding": TAGGED_ENCODING,
                "hash_list": self.hash_list,
                "analysis_tag": self.analysis_tag,
            },
            sort_keys=True,
        )

    def _add_value_to_hash_list(self, value):
        """
        Add some object and recursively add its children to the hash_list.

        The md5 hash of this object is taken to create an identifier.

        If an object specifies __identifier_fields__ then only attributes
        with a name in this list are included.

        Parameters
        ----------
        value
            An object
        """
        from .model_object import ModelObject
        from autofit.mapper.prior.constant import Constant

        if isinstance(value, Constant):
            self.add_value_to_hash_list(value.value)
            return

        if inspect.isclass(value):
            self.add_value_to_hash_list(get_class_path(value))
            return

        if isinstance(value, Exception):
            raise value
        if _is_concrete_jax_array(value):
            # Before the __dict__ branch: a JAX array has a __dict__, which holds
            # none of its values.
            self.add_value_to_hash_list(_python_values_of_jax_array(value))
        elif hasattr(value, "__dict__"):
            if hasattr(value, "__class__"):
                self.add_value_to_hash_list(value.__class__.__name__)
            d = value.__dict__

            if hasattr(value, "__identifier_fields__"):
                fields = value.__identifier_fields__

                try:
                    d = {k: getattr(value, k) for k in fields}
                except AttributeError as e:
                    raise AssertionError(
                        f"Missing identifier fields for {type(value)}"
                    ) from e

                # The search-level seed (search-extensibility A4, D4) is hashed only
                # when not None, and only for a search whose fields do not already
                # name it (Nautilus and NSS hash it statically).
                identifier_seed = getattr(type(value), "_identifier_seed", None)
                if identifier_seed is not None and "seed" not in fields:
                    seed = identifier_seed(value)
                    if seed is not None:
                        d["seed"] = seed
            elif (
                hasattr(value, "__class__")
                and not inspect.isclass(value)
                and not isinstance(value, ModelObject)
            ):
                args = inspect.getfullargspec(value.__class__).args
                d = {k: v for k, v in d.items() if k in args}
                if hasattr(value, "__exclude_identifier_fields__"):
                    excluded_fields = value.__exclude_identifier_fields__

                    d = {k: v for k, v in d.items() if k not in excluded_fields}
            self.add_value_to_hash_list(d)
            self._add_assertions_to_hash_list(value)
        elif isinstance(value, dict):
            for key, value in value.items():
                key = str(key)
                if not (key.startswith("_") or key in ("id", "paths")):
                    self.hash_list.append(key)
                    self.add_value_to_hash_list(value)
        elif isinstance(value, float):
            try:
                value = RESOLUTION * round(value / RESOLUTION)
            except (OverflowError, ValueError):
                # inf and NaN respectively, which cannot be rounded
                pass

            self.hash_list.append(str(value))
        elif isinstance(value, (str, int, bool)):
            self.hash_list.append(str(value))
        elif isinstance(value, Iterable):
            if getattr(value, "ndim", None) == 0:
                # A 0-d NumPy array is Iterable by type but cannot be iterated:
                # hash the scalar it holds, so it matches the equivalent Python
                # value. NumPy scalars such as np.float64 are not Iterable and JAX
                # arrays are handled above, so neither reaches here.
                self.add_value_to_hash_list(value.item())
                return
            for value in value:
                self.add_value_to_hash_list(value)
        elif isinstance(value, complex):
            self.add_value_to_hash_list([value.real, value.imag])
        elif isinstance(value, np.generic):
            self._add_numpy_scalar_to_hash_list(value)

    def _add_numpy_scalar_to_hash_list(self, value: np.generic):
        """
        Add a NumPy scalar which is not also a Python scalar (np.float32, np.int64,
        np.bool_...; np.float64 is a float) as the Python value it equals.
        """
        if isinstance(value, np.longdouble):
            # .item() of an extended precision scalar returns the scalar itself
            scalar = float(value)
        elif isinstance(value, np.clongdouble):
            scalar = complex(value)
        else:
            scalar = value.item()

        if isinstance(scalar, (float, int, complex, Iterable)):
            self.add_value_to_hash_list(scalar)
        else:
            # e.g. np.datetime64, whose Python equivalent is not hashed by value
            self.hash_list.append(str(value))

    def _add_assertions_to_hash_list(self, model):
        """
        Add the assertions attached to a model to the hash_list.

        Assertions live in the underscore prefixed `_assertions` attribute, which the
        attribute walk above skips. Without this a model carrying an ordering assertion
        hashes identically to the same model without it, so an ordered fit is written to
        the unordered fit's output directory and loads its completed result instead of
        running.

        Nothing at all is added for a model with no assertions, so the identifier of
        every model which does not use them is unchanged.

        Parameters
        ----------
        model
            An object which may be an `AbstractPriorModel` carrying assertions.
        """
        assertions = getattr(model, "_assertions", None)
        if not assertions:
            return

        self.hash_list.append("assertions")

        prior_paths = {
            id(prior): ".".join(path) for path, prior in model.path_priors_tuples
        }

        for assertion in assertions:
            self._add_assertion_to_hash_list(assertion, prior_paths)

    def _add_assertion_to_hash_list(self, assertion, prior_paths):
        """
        Add a single assertion to the hash_list as its class name followed by its
        operands in order, so that `a < b` and `b < a` hash differently.

        An operand which is a prior of the model is identified by its path (e.g.
        "gaussian.sigma") rather than by its value, because two priors with identical
        limits hash identically and a value based hash could not tell the two directions
        apart. An operand which is itself compound (a chained assertion, or arithmetic on
        priors) is recursed into for the same reason: its own operands are underscore
        prefixed and would otherwise be skipped.

        Parameters
        ----------
        assertion
            An assertion attached to a model.
        prior_paths
            A map from the id of each prior in the model to its path in that model.
        """
        from autofit.mapper.prior.arithmetic.compound import Compound

        self.hash_list.append(type(assertion).__name__)

        for operand in _assertion_operands(assertion):
            if id(operand) in prior_paths:
                self.hash_list.append(prior_paths[id(operand)])
            elif isinstance(operand, Compound):
                self._add_assertion_to_hash_list(operand, prior_paths)
            else:
                self.add_value_to_hash_list(operand)

    def add_value_to_hash_list(self, value):
        if isinstance(value, property):
            return
        self._add_value_to_hash_list(value)

    def __str__(self):
        if self.analysis_tag is not None:
            return md5(self.description.encode("utf-8")).hexdigest()
        return md5(".".join(self.hash_list).encode("utf-8")).hexdigest()

    def __repr__(self):
        return f"<{self.__class__.__name__} {self}>"

    def __eq__(self, other):
        return str(self) == str(other)
