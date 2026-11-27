from unittest.mock import patch

from aiu_trace_analyzer.pipeline.tid_mapping import (
    TIDMappingContext,
    map_tid_to_range,
)
from aiu_trace_analyzer.types import GlobalIngestData


def test_tid_mapping_extends_capacity():
    context = TIDMappingContext(2, 1000, 100)
    mapped = []

    with patch.object(GlobalIngestData, "get_dialect", return_value={"NAME": "FLEX"}):
        for tid in (10, 20, 30, 10):
            event = {"ph": "X", "tid": tid, "args": {"jobhash": 1}}
            mapped.append(map_tid_to_range(event, context)[0]["tid"])

    assert mapped == [1000, 1100, 1200, 1000]
    assert context.tid_original == [10, 20, 30]


def test_tid_mapping_preserves_torch_tid():
    context = TIDMappingContext(2, 1000, 100)
    event = {"ph": "X", "tid": 987654, "args": {"jobhash": 1}}

    with patch.object(GlobalIngestData, "get_dialect", return_value={"NAME": "TORCH"}):
        result = map_tid_to_range(event, context)

    assert result[0]["tid"] == 987654
    assert context.tid_original == []
