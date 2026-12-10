# Copyright 2026 IBM Corporation

from aiu_trace_analyzer.pipeline.iteration_detect import IterationDectectContext


def test_detect_reference_word():
    context = IterationDectectContext()

    assert context.detect_reference_word("ABCDEABCDE") == (0, "ABCDE")
    assert context.detect_reference_word("XABCDEABCDE") == (1, "ABCDE")
    assert context.detect_reference_word("ABCDEFGHIJ") == (0, "ABCDEFGHIJ")


def test_detect_repeated_kernel_iterations():
    context = IterationDectectContext()

    for ts in range(1, 16):
        context.detect_iteration({
            "name": "test_kernel",
            "pid": 0,
            "ts": float(ts),
        })

    result = context.queues[0]
    assert result.iterations == 2
    assert result.avg_time == 5.0


def test_iteration_detection_separates_processes():
    context = IterationDectectContext()

    for ts in range(1, 16):
        context.detect_iteration({
            "name": "test_kernel",
            "pid": 0,
            "ts": float(ts),
        })

        if ts <= 10:
            context.detect_iteration({
                "name": "test_kernel",
                "pid": 1,
                "ts": float(ts + 100),
            })

    assert context.queues[0].iterations == 2
    assert context.queues[1].iterations == 1
    assert context.queues[0].avg_time == 5.0
    assert context.queues[1].avg_time == 5.0
