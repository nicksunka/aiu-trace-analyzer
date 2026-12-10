# Copyright 2026 IBM Corporation

from aiu_trace_analyzer.pipeline.power_stats import (
    PowerStatisticsContext,
    analyze_power_statistics,
)


def test_power_statistics_skips_zero_timestamp():
    context = PowerStatisticsContext()

    events = [
        {"ph": "C", "name": "Power", "ts": 0.0, "args": {"Watts": 5}},
        {"ph": "C", "name": "Power", "ts": 10.0, "args": {"Watts": 8}},
    ]

    for event in events:
        assert analyze_power_statistics(event, context) == [event]

    assert context.last_power_sample == (10.0, 8)
    assert context.power_periods == []


def test_power_statistics_skips_zero_timestamp_kernel():
    context = PowerStatisticsContext()

    for ts in (0.0, 10.0):
        event = {
            "ph": "X",
            "name": "test Cmpt Exec",
            "ts": ts,
            "dur": 5.0,
        }
        analyze_power_statistics(event, context)

    assert context.kernel_periods == [(10.0, 15.0)]


def test_power_statistics_skips_missing_timestamp():
    context = PowerStatisticsContext()
    event = {"ph": "C", "name": "Power", "args": {"Watts": 5}}

    assert analyze_power_statistics(event, context) == [event]
    assert context.last_power_sample is None
    assert context.power_periods == []


def test_power_statistics_preserves_positive_timestamps():
    context = PowerStatisticsContext()

    for ts, watts in ((1.0, 5), (11.0, 8)):
        event = {
            "ph": "C",
            "name": "Power",
            "ts": ts,
            "args": {"Watts": watts},
        }
        analyze_power_statistics(event, context)

    assert context.power_periods == [(1.0, 11.0, 5)]
