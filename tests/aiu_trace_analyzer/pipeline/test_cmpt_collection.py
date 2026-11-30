# Copyright 2026 IBM Corporation

from unittest.mock import patch

from aiu_trace_analyzer.pipeline.cmpt_collection import (
    QueueingCounterContext,
    queueing_counter,
)
from aiu_trace_analyzer.pipeline.tools import PipelineContextTool


def test_queue_counter_overlapping_intervals():
    context = QueueingCounterContext()

    first = context.create_counter({"pid": 0, "ts": 1.0, "dur": 2.0})
    second = context.create_counter({"pid": 0, "ts": 2.0, "dur": 2.0})
    events = first + second + context.drain()

    actual = [
        (event["ts"], event["args"]["Concurrency"])
        for event in events
    ]

    assert actual == [(1.0, 1), (2.0, 2), (3.0, 1), (4.0, 0)]


def test_queue_counter_tracks_processes_separately():
    context = QueueingCounterContext()

    context.create_counter({"pid": 0, "ts": 1.0, "dur": 2.0})
    context.create_counter({"pid": 1, "ts": 2.0, "dur": 2.0})

    actual = sorted(
        (event["pid"], event["ts"], event["args"]["Concurrency"])
        for event in context.drain()
    )

    assert actual == [
        (0, 1.0, 1),
        (0, 3.0, 0),
        (1, 2.0, 1),
        (1, 4.0, 0),
    ]


def test_queueing_counter_keep_prep():
    context = QueueingCounterContext()
    event = {
        "ph": "X",
        "name": "op Cmpt Prep",
        "pid": 0,
        "ts": 1.0,
        "dur": 2.0,
    }

    with patch.object(PipelineContextTool, "is_category", return_value=True):
        result = queueing_counter(event, context, {"keep_prep": True})

    assert result == [event]
    assert [
        (counter["ts"], counter["args"]["Concurrency"])
        for counter in context.drain()
    ] == [(1.0, 1), (3.0, 0)]


def test_queueing_counter_drops_prep_by_default():
    context = QueueingCounterContext()
    event = {
        "ph": "X",
        "name": "op Cmpt Prep",
        "pid": 0,
        "ts": 1.0,
        "dur": 2.0,
    }

    with patch.object(PipelineContextTool, "is_category", return_value=True):
        result = queueing_counter(event, context, {"keep_prep": False})

    assert result == []
    assert [
        (counter["ts"], counter["args"]["Concurrency"])
        for counter in context.drain()
    ] == [(1.0, 1), (3.0, 0)]
