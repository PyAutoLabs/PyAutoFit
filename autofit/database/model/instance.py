from .model import Object
from ..sqlalchemy_ import sa


class NoneInstance(Object):
    __tablename__ = "none"

    id = sa.Column(
        sa.Integer,
        sa.ForeignKey("object.id"),
        primary_key=True,
        index=True,
    )

    __mapper_args__ = {"polymorphic_identity": "none"}

    def __call__(self):
        return None


class Collection(Object):
    """
    A tuple or list
    """

    __tablename__ = "collection"

    id = sa.Column(
        sa.Integer,
        sa.ForeignKey("object.id"),
        primary_key=True,
        index=True,
    )

    __mapper_args__ = {"polymorphic_identity": "collection"}

    @classmethod
    def _from_object(cls, source):
        instance = cls()
        instance.cls = type(source)
        instance._add_children([(str(i), item) for i, item in enumerate(source)])
        return instance

    def __call__(self):
        return self.cls(
            [
                child()
                for child in sorted(self.children, key=lambda child: int(child.name))
            ]
        )


class Instance(Object):
    """
    An instance, such as a class instance
    """

    __tablename__ = "instance"

    id = sa.Column(
        sa.Integer,
        sa.ForeignKey("object.id"),
        primary_key=True,
        index=True,
    )

    __mapper_args__ = {"polymorphic_identity": "instance"}

    @classmethod
    def _from_object(cls, source):
        instance = cls()
        instance.cls = type(source)
        if hasattr(source, "__getstate__"):
            instance._add_children(source.__getstate__().items())
        elif hasattr(source, "__dict__"):
            instance._add_children(source.__dict__.items())
        return instance


class Value(Object):
    """
    A number: a float, int or bool.

    The value is stored in a float column. ``value_type`` records whether it
    was an ``int`` or a ``bool`` so that it comes back with its original type
    (e.g. a mesh ``shape=(16, 16)`` must not reload as ``(16.0, 16.0)``).
    Rows written before ``value_type`` existed have it ``None`` and load as
    floats.
    """

    __tablename__ = "value"

    __mapper_args__ = {"polymorphic_identity": "value"}

    id = sa.Column(
        sa.Integer,
        sa.ForeignKey("object.id"),
        primary_key=True,
        index=True,
    )

    value = sa.Column(sa.Float)
    value_type = sa.Column(sa.String)

    _types = {"int": int, "bool": bool}

    @classmethod
    def _from_object(cls, source):
        instance = cls()
        instance.value = source
        if isinstance(source, bool):
            instance.value_type = "bool"
        elif isinstance(source, int):
            instance.value_type = "int"
        return instance

    def __call__(self):
        if self.value is None or self.value_type is None:
            return self.value
        return self._types[self.value_type](self.value)


class StringValue(Object):
    """
    A string
    """

    __tablename__ = "string_value"

    __mapper_args__ = {"polymorphic_identity": "string_value"}

    id = sa.Column(
        sa.Integer,
        sa.ForeignKey("object.id"),
        primary_key=True,
        index=True,
    )

    value = sa.Column(sa.String)

    @classmethod
    def _from_object(cls, source):
        instance = cls()
        instance.value = source
        return instance

    def __call__(self):
        return self.value
