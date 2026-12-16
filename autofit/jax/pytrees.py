"""Lazy JAX pytree registration for PyAutoFit's model and prior classes.

The classes themselves already carry the necessary ``tree_flatten`` /
``tree_unflatten`` methods. This module simply registers them with
``jax.tree_util`` on demand, via the lazy autonerves wrapper, so callers can
pass ``Model`` / ``Collection`` / ``ModelInstance`` / prior instances
through ``jax.jit`` and ``jax.vmap`` directly.
"""

from autonerves.jax_wrapper import register_pytree_node, register_pytree_node_class

_ENABLED = False
_REGISTERED_INSTANCE_CLASSES: set = set()
_CLASS_FIELD_CLASSIFIERS: dict = {}
_CLASS_SUB_MODEL_FIELDS: dict = {}
_CLASS_CONSTRUCTOR_ARGS: dict = {}


def _instances_carry_dict(cls) -> bool:
    """Whether instances of ``cls`` have a ``__dict__``.

    Only such classes may be registered as instance pytree nodes: the flatten
    built by ``_build_instance_pytree_funcs`` reads ``vars(instance)``, which
    raises ``TypeError`` on an instance without a ``__dict__``.

    This excludes native JAX leaf types (``int``, ``float``, ``str``, ``bool``,
    ``NoneType``, ``tuple``, ...) — which JAX already handles correctly as
    opaque leaves — and any purely ``__slots__`` class. ``register_model``
    reaches these via ``af.Model(int)`` sub-models (e.g. a ``ShapeletPolar``'s
    integer ``n``/``m`` constructor args): without this guard ``int`` gets
    registered, JAX then calls the instance-flatten on every ``int`` leaf, and
    ``vars(5)`` crashes the whole ``jax.jit``/``jax.vmap`` flatten.

    A class defines a ``__dict__`` for its instances iff some class in its MRO
    carries the ``__dict__`` descriptor.
    """
    return any("__dict__" in vars(klass) for klass in cls.__mro__)


def enable_pytrees() -> bool:
    """Register PyAutoFit model and prior classes as JAX pytree nodes.

    Returns ``True`` if registration was performed, ``False`` if JAX is not
    installed (in which case the call is a silent no-op). Safe to call more
    than once: subsequent calls return ``True`` without re-registering.
    """
    global _ENABLED
    if _ENABLED:
        return True

    try:
        import jax  # noqa: F401
    except ImportError:
        return False

    import autofit as af
    from autofit.mapper.prior_model.prior_model import Model
    from autofit.mapper.prior_model.collection import Collection
    from autofit.mapper.prior.tuple_prior import TuplePrior

    for cls in (
        af.GaussianPrior,
        af.UniformPrior,
        af.LogGaussianPrior,
        af.LogUniformPrior,
        af.TruncatedGaussianPrior,
        Model,
        Collection,
        TuplePrior,
        af.ModelInstance,
    ):
        try:
            register_pytree_node_class(cls)
        except ValueError:
            # Already registered (e.g. by another caller or a test fixture).
            # Re-registration is a JAX error but harmless for our purposes.
            pass

    _ENABLED = True
    return True


def register_model(model) -> bool:
    """Register every concrete ``model.cls`` in ``model`` as a JAX pytree node.

    PyAutoFit's ``Model.instance_flatten`` / ``instance_unflatten`` produce
    flatten/unflatten functions for instances of the user-defined class
    referenced by ``Model.cls`` (e.g. a ``Galaxy`` or ``Gaussian``). For JAX
    to recurse into those instances rather than treat them as opaque leaves,
    the user class itself must be registered with ``jax.tree_util``.

    This walks ``model`` (a ``Model`` or ``Collection``) and registers each
    ``cls`` it finds. Re-registering the same class is a silent no-op. Returns
    ``True`` if registration ran (or was already complete), ``False`` if JAX
    is missing.
    """
    if not enable_pytrees():
        return False

    from autofit.mapper.prior.abstract import Prior
    from autofit.mapper.prior.tuple_prior import TuplePrior
    from autofit.mapper.prior_model.prior_model import Model
    from autofit.mapper.prior_model.collection import Collection
    from autofit.mapper.prior_model.abstract import AbstractPriorModel

    def _walk(node):
        if isinstance(node, Model):
            cls = node.cls
            classifier = _CLASS_FIELD_CLASSIFIERS.setdefault(cls, {})
            sub_model_fields = _CLASS_SUB_MODEL_FIELDS.setdefault(cls, set())
            for name, value in node.items():
                # Different models sharing the same cls (e.g. lens vs source
                # Galaxy) may declare different attribute sets; we accumulate
                # them all.
                if isinstance(value, Collection) or (
                    isinstance(value, Model) and _instances_carry_dict(value.cls)
                ):
                    # A sub-model in any model counts, whatever the order.
                    sub_model_fields.add(name)
                elif value is not None:
                    # setdefault: earliest classification wins, so a fixed
                    # redshift stays constant if a later model frees it. None
                    # says nothing about the attribute, so it is not recorded.
                    # AbstractPriorModel here covers those resolving to numbers
                    # or arrays (``af.Model(int)``, ``af.Array``, compound
                    # priors).
                    classifier.setdefault(
                        name,
                        isinstance(value, (Prior, AbstractPriorModel, TuplePrior)),
                    )
            _CLASS_CONSTRUCTOR_ARGS.setdefault(
                cls, tuple(node.constructor_argument_names)
            )
            # Only register classes whose instances carry a ``__dict__`` — the
            # instance flatten reads ``vars(instance)``. ``af.Model(int)``
            # sub-models (e.g. a shapelet's integer ``n``/``m`` args) would
            # otherwise register ``int`` and crash the flatten on every int leaf.
            if (
                cls not in _REGISTERED_INSTANCE_CLASSES
                and _instances_carry_dict(cls)
            ):
                flatten, unflatten = _build_instance_pytree_funcs(cls)
                try:
                    register_pytree_node(cls, flatten, unflatten)
                except ValueError:
                    # Already registered elsewhere — keep going.
                    pass
                _REGISTERED_INSTANCE_CLASSES.add(cls)
            for _, sub in node.direct_prior_model_tuples:
                _walk(sub)
        elif isinstance(node, Collection):
            for _, sub in node.direct_prior_model_tuples:
                _walk(sub)

    _walk(model)
    return True


def _build_instance_pytree_funcs(cls):
    """Build flatten/unflatten functions for any instance of ``cls``.

    At flatten time we iterate the instance's own public attributes rather
    than a list captured from a single model at registration time. This is
    required because classes like ``Galaxy`` use ``**kwargs`` in ``__init__``,
    so different ``af.Model(Galaxy, ...)`` instances (e.g. a lens galaxy vs a
    source galaxy) produce instances with completely different attribute sets
    that nonetheless share the same ``cls`` — and JAX allows only one
    registration per class.

    Each attribute is classified as:

    * **Dynamic** (prior-derived): the corresponding ``Model`` attribute was
      a ``Prior``, ``AbstractPriorModel``, or ``TuplePrior``. Resolved to
      concrete numbers (or nested instances, or a Python tuple of scalars in
      the ``TuplePrior`` case) per sampled point, so it becomes a JAX child
      leaf (or tuple of leaves) and gets traced under ``jax.jit``.
    * **Constant**: everything else — a fixed ``redshift=0.5``, or a concrete
      non-prior kwarg like ``Galaxy(pixelization=<Pixelization>)``. Goes into
      ``aux_data`` so it stays as the original Python object inside a trace.
      Required for control flow that reads constants
      (``sorted(..., key=lambda g: g.redshift)``) and for ``isinstance``
      dispatch on concrete kwargs (``isinstance(obj, Pixelization)``).

    Classification is read from the shared ``_CLASS_FIELD_CLASSIFIERS`` and
    ``_CLASS_SUB_MODEL_FIELDS`` dicts, which are updated by every
    ``register_model`` call. An attribute that is a sub-model (of a class whose
    instances are objects, not numbers or arrays) in any registered model is
    dynamic whenever its value is a model instance, regardless of registration
    order; a ``None`` or an object of an unregistered class in the same
    attribute stays constant. An attribute that is a fixed number in one model
    and a prior in another keeps its earliest classification. Attributes unknown
    to both (never declared on any walked model) default to constant —
    safer than tracing an unknown object — with one override: an attribute
    whose *value* is a JAX array or tracer is always a dynamic child,
    whatever the classifier says. Such values arise from attributes derived
    inside ``__init__`` from traced parameters (e.g. an ``NFWMCRLudlowSph``
    computing ``scale_radius`` from a free ``mass_at_200``); as aux data they
    survive the flatten as raw Python references and re-enter nested traces
    (a ``custom_jvp`` rule's inner jvp) as stale tracers, raising
    ``UnexpectedTracerError``. A traced value is never safe aux.
    """
    constructor_args = _CLASS_CONSTRUCTOR_ARGS.get(cls, ())
    constructor_arg_set = set(constructor_args)

    def _is_jax_value(value):
        import jax

        if isinstance(value, (jax.Array, jax.core.Tracer)):
            return True
        if isinstance(value, (tuple, list)):
            return any(_is_jax_value(v) for v in value)
        return False

    def _is_model_instance(value):
        from autofit.mapper.model import ModelInstance

        return (
            isinstance(value, ModelInstance)
            or type(value) in _REGISTERED_INSTANCE_CLASSES
        )

    def _partition(instance):
        classifier = _CLASS_FIELD_CLASSIFIERS.get(cls, {})
        sub_model_fields = _CLASS_SUB_MODEL_FIELDS.get(cls, ())
        ctor_dyn: list = []
        ctor_const: list = []
        attr_dyn: list = []
        attr_const: list = []
        for name, value in vars(instance).items():
            if name.startswith("_") or name in ("cls", "id"):
                continue
            is_dynamic = (
                classifier.get(name, False)
                or _is_jax_value(value)
                or (name in sub_model_fields and _is_model_instance(value))
            )
            in_ctor = name in constructor_arg_set
            if in_ctor and is_dynamic:
                ctor_dyn.append((name, value))
            elif in_ctor:
                ctor_const.append((name, value))
            elif is_dynamic:
                attr_dyn.append((name, value))
            else:
                attr_const.append((name, value))
        return ctor_dyn, ctor_const, attr_dyn, attr_const

    def flatten(instance):
        ctor_dyn, ctor_const, attr_dyn, attr_const = _partition(instance)
        children = (
            [v for _, v in ctor_dyn],
            [v for _, v in attr_dyn],
        )
        aux = (
            tuple(n for n, _ in ctor_dyn),
            tuple(n for n, _ in ctor_const),
            tuple(v for _, v in ctor_const),
            tuple(n for n, _ in attr_dyn),
            tuple(n for n, _ in attr_const),
            tuple(v for _, v in attr_const),
        )
        return children, aux

    def unflatten(aux, children):
        (
            dyn_names,
            const_names,
            const_vals,
            attr_dyn_names,
            attr_const_names,
            attr_const_vals,
        ) = aux
        dyn_vals, attr_dyn_vals = children
        kwargs = dict(zip(dyn_names, dyn_vals))
        kwargs.update(zip(const_names, const_vals))
        ordered = [kwargs[name] for name in constructor_args if name in kwargs]
        instance = cls(*ordered)
        for name, value in zip(attr_dyn_names, attr_dyn_vals):
            setattr(instance, name, value)
        for name, value in zip(attr_const_names, attr_const_vals):
            setattr(instance, name, value)
        return instance

    return flatten, unflatten
