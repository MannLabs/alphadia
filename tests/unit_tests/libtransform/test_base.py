from unittest.mock import call, patch

from alphadia.libtransform.base import ProcessingPipeline


@patch("alphadia.libtransform.base.gc.collect")
def test_pipeline_collects_garbage_after_each_step(mock_collect):
    # Given: a pipeline of two steps that record the garbage collections before them
    collections_before_step = []

    def record_step(value: int) -> int:
        collections_before_step.append(mock_collect.call_count)
        return value + 1

    pipeline = ProcessingPipeline([record_step, record_step])

    # When: the pipeline runs
    result = pipeline(0)

    # Then: the steps run in order, with one garbage collection after each step
    assert result == 2
    assert collections_before_step == [0, 1]
    assert mock_collect.call_args_list == [call(), call()]
