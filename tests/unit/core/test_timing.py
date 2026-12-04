import logging

import pytest

from app.core.timing import timed

_LOGGER = logging.getLogger("tests.timing")


def test_timed_fills_the_stopwatch_and_logs_duration_ms(caplog):
    with caplog.at_level(logging.DEBUG, logger="tests.timing"):
        with timed("image.encode", _LOGGER) as watch:
            assert watch.seconds == 0.0  # not set while running
    assert watch.seconds > 0.0
    assert watch.ms == round(watch.seconds * 1000, 1)
    record = caplog.records[-1]
    assert record.getMessage().startswith("image.encode took ")
    assert record.duration_ms == watch.ms


def test_timed_logs_even_when_the_block_raises(caplog):
    with caplog.at_level(logging.DEBUG, logger="tests.timing"):
        with pytest.raises(ZeroDivisionError):
            with timed("broken", _LOGGER):
                1 / 0  # noqa: B018
    assert caplog.records[-1].getMessage().startswith("broken took ")
