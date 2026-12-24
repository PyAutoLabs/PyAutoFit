import inspect

import pytest

from autofit import graphical as g
from autofit.messages.normal import NormalMessage


@pytest.fixture(name="message")
def make_message():
    return NormalMessage(mean=0.0, sigma=1.0)


def test_equal_by_id(message):
    same_id = NormalMessage(mean=5.0, sigma=2.0, id_=message.id)

    assert message == message
    assert message == same_id
    assert message != NormalMessage(mean=0.0, sigma=1.0)


@pytest.mark.parametrize("other", [type, 1, None, "message"])
def test_unequal_to_what_has_no_id(message, other):
    assert not message == other
    assert message != other


def test_a_message_can_be_a_factor(message):
    """
    Python 3.12.3 compares a callable with ``type`` in ``inspect.signature``, which
    ``Factor`` calls on the message.
    """
    inspect.signature(message)
    g.Factor(message, g.Variable("x"))
