import inspect
from abc import ABC, abstractmethod
from typing import List, Iterator

from autofit.mapper.prior.abstract import Prior
from autofit.mapper.prior_model.abstract import AbstractPriorModel

from .search_output import SearchOutput


class NoValue(Exception):
    """
    A search has no value for a path, e.g. because its model does not have that
    component. No comparison with it is true.
    """


class AttributePredicate:
    def __init__(self, *path):
        """
        Used to produce predicate objects for filtering in the aggregator.

        When an unrecognised attribute is called on an aggregator an instance
        of this object is created. This object implements comparison methods
        facilitating construction of predicates.

        Parameters
        ----------
        path
            A series of names of attributes that can be used to get a value.
            For example, (mask, pixel_size) would get the pixel size of a mask
            when evaluated for a given search.
        """
        self.path = path

    def value_for_search_output(
            self,
            search_output: SearchOutput
    ):
        """
        Recurse the search output by iterating the attributes in the path
        and getting a value for each attribute.

        A path in the model, e.g. (model, gaussian, sigma), gives the value in the
        maximum log likelihood instance, as it does when querying a database.
        """
        if self.is_in_model:
            return self._value_in_model(search_output)
        return self._follow(search_output, self.path)

    @property
    def is_in_model(self) -> bool:
        return len(self.path) > 1 and self.path[0] == "model"

    @staticmethod
    def _follow(value, path):
        for attribute in path:
            value = getattr(
                value,
                attribute
            )
        return value

    def _value_in_model(self, search_output: SearchOutput):
        """
        The value in the maximum log likelihood instance or, for an attribute that only
        the model has (e.g. `prior_count`), the value in the model.

        Raises
        ------
        NoValue
            If neither has the attribute, or if the search has no result yet and the
            model only has a prior.
        """
        path = self.path[1:]
        try:
            return self._follow(search_output.max_log_likelihood_instance, path)
        except AttributeError:
            pass
        try:
            value = self._follow(search_output.model, path)
        except AttributeError as e:
            raise NoValue(".".join(self.path)) from e
        if isinstance(value, (Prior, AbstractPriorModel)):
            raise NoValue(".".join(self.path))
        return value

    def __eq__(self, value):
        """
        Returns a predicate which asks whether the given value is equal to
        the attribute of a search.
        """
        return EqualityPredicate(
            self,
            value
        )

    def __le__(self, other):
        return OrPredicate(
            self == other,
            self < other
        )

    def __ge__(self, other):
        return OrPredicate(
            self == other,
            self > other
        )

    def __getattr__(self, item: str) -> "AttributePredicate":
        """
        Adds another item to the path
        """
        return AttributePredicate(
            *self.path, item
        )

    def __gt__(self, other):
        """
        Is the value of this attribute for a given search greater than some
        other value?
        """
        return GreaterThanPredicate(
            self, other
        )

    def __lt__(self, other):
        """
        Is the value of this attribute for a given search less than some
        other value?
        """
        return LessThanPredicate(
            self, other
        )

    def __ne__(self, other):
        """
        Returns a predicate which asks whether the given value is not equal to
        the attribute of a search.
        """
        return ~(self == other)

    def contains(self, value):
        """
        Returns a predicate which asks whether the given is contained within
        the attribute of a search.
        """
        return ContainsPredicate(
            self,
            value
        )


class AbstractPredicate(ABC):
    """
    Comparison between a value and some attribute of a search
    """

    def filter(
            self,
            search_outputs: List[SearchOutput]
    ) -> Iterator[SearchOutput]:
        """
        Only return searchs for which this predicate evaluates to True

        Parameters
        ----------
        search_outputs

        Returns
        -------

        """
        return filter(
            lambda search_output: self(search_output),
            search_outputs
        )

    def __invert__(self) -> "NotPredicate":
        """
        A predicate that evaluates to `True` when this predicate evaluates
        to False
        """
        return NotPredicate(
            self
        )

    def __or__(self, other: "AbstractPredicate") -> "OrPredicate":
        """
        Returns a predicate that is true if either predicate is true
        for a given search.
        """
        return OrPredicate(self, other)

    def __and__(self, other: "AbstractPredicate") -> "AndPredicate":
        """
        Returns a predicate that is true if both predicates are true
        for a given search.
        """
        return AndPredicate(self, other)

    @abstractmethod
    def __call__(self, search_output: SearchOutput) -> bool:
        """
        Does the attribute of the search match the requirement of this predicate?
        """


class CombinationPredicate(AbstractPredicate, ABC):
    def __init__(
            self,
            one: AbstractPredicate,
            two: AbstractPredicate
    ):
        """
        Abstract predicate combining two other predicates.

        Parameters
        ----------
        one
        two
            Child predicates
        """
        self.one = one
        self.two = two


class OrPredicate(CombinationPredicate):
    def __call__(self, search_output: SearchOutput):
        """
        The disjunction of two predicates.

        Parameters
        ----------
        search_output
            An object representing the output of a given search.

        Returns
        -------
        True if either predicate is `True` for the search
        """
        return self.one(search_output) or self.two(search_output)


class AndPredicate(CombinationPredicate):
    def __call__(self, search_output: SearchOutput):
        """
        The conjunction of two predicates.

        Parameters
        ----------
        search_output
            An object representing the output of a given search.

        Returns
        -------
        True if both predicates are `True` for the search
        """
        return self.one(search_output) and self.two(search_output)


class ComparisonPredicate(AbstractPredicate, ABC):
    def __init__(
            self,
            attribute_predicate: AttributePredicate,
            value
    ):
        """
        Compare an attribute of a search with a value.

        Parameters
        ----------
        attribute_predicate
            An attribute path of a search
        value
            A value to which the attribute is compared
        """
        self.attribute_predicate = attribute_predicate
        self._value = value

    def value(
            self,
            search_output
    ):
        if isinstance(self._value, AttributePredicate):
            return self._value.value_for_search_output(
                search_output
            )
        return self._value

    def __call__(
            self,
            search_output: SearchOutput
    ) -> bool:
        """
        Parameters
        ----------
        search_output
            An object representing the output of a given search.

        Returns
        -------
        True iff the comparison holds between the value of the attribute of the
        search and the value associated with this predicate
        """
        try:
            attribute = self.attribute_predicate.value_for_search_output(
                search_output
            )
            value = self.value(search_output)
        except NoValue:
            return False
        try:
            return self.compare(attribute, value)
        except TypeError:
            # The same path can be a number in one model and a component in another.
            if self.attribute_predicate.is_in_model:
                return False
            raise

    @abstractmethod
    def compare(self, attribute, value) -> bool:
        """
        Does the comparison hold between an attribute of a search and a value?
        """


class GreaterThanPredicate(ComparisonPredicate):
    def compare(self, attribute, value) -> bool:
        return attribute > value


class LessThanPredicate(ComparisonPredicate):
    def compare(self, attribute, value) -> bool:
        return attribute < value


class ContainsPredicate(ComparisonPredicate):
    def compare(self, attribute, value) -> bool:
        return value in attribute


class EqualityPredicate(ComparisonPredicate):
    def value(self, search_output):
        try:
            return super().value(search_output)
        except AttributeError as e:
            raise NoValue from e

    def compare(self, attribute, value) -> bool:
        """
        An attribute is equal to a class if it is an instance of exactly that class, so
        that `aggregator.model.gaussian == Gaussian` finds the fits of a `Gaussian`.
        """
        if inspect.isclass(value) and type(attribute) is value:
            return True
        return attribute == value


class NotPredicate(AbstractPredicate):
    def __init__(
            self,
            predicate: AbstractPredicate
    ):
        """
        Negates the output of a predicate.

        If the predicate would have returned `True` for a given search
        it now returns `False` and vice-versa.

        Parameters
        ----------
        predicate
            A predicate that is negated
        """
        self.predicate = predicate

    def __call__(self, search_output: SearchOutput) -> bool:
        """
        Evaluate the predicate for the search and return the negation
        of the result.

        Parameters
        ----------
        search_output
            The output of an AutoFit search

        Returns
        -------
        The negation of the underlying predicate
        """
        return not self.predicate(
            search_output
        )
