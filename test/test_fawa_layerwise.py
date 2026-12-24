"""CPU checks for FAWA same-forward loads and Ascend's composite attention hook."""

import ast
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
from test_ucm_connector_metrics import (
    UCMConnector,
    _async_fawa_worker,
    _reset_fakes,
    fake_ucmmetrics,
)


def _batch(has_window=False, first=2):
    _reset_fakes()
    worker = _async_fawa_worker(has_window=has_window, load_async=False)
    worker.fawa_load_mode = "layerwise"
    worker._deferred_fa = None
    worker.is_ascend_v41_layout = True
    worker.fa_group_ids = [0]
    worker._vllm_config = NS(
        parallel_config=NS(prefill_context_parallel_size=1),
        model_config=NS(hf_text_config=NS(kv_source_layer_ids=[first, 8])),
    )
    fa = f"model.layers.{first}.self_attn.long_kv_cache"
    worker._kv_cache_config = NS(kv_cache_groups=[NS(layer_names=[fa])])
    worker.has_connector_metadata = lambda: worker._connector_metadata is not None
    layers = {}
    for i in range(first + 1):
        prefix = f"model.layers.{i}.self_attn"
        name = prefix + ".v41_attn"
        layers[name] = NS(
            v41_layer_name=name,
            role=NS(has_long_context=i == first, is_kv_source=i == first),
            kv_transfer_cache_names=(prefix + ".swa_cache",)
            + ((fa,) if i == first else ()),
        )
    context = NS(
        no_compile_layers=layers,
        attn_metadata={fa: object()},
        cudagraph_runtime_mode=NS(name="NONE"),
    )
    outer = object.__new__(UCMConnector)
    outer.connector = worker
    return outer, worker, context


@pytest.mark.parametrize("has_window", [False, True])
@pytest.mark.parametrize("first", [1, 2])
def test_first_source_waits_once_for_all_requests(has_window, first):
    outer, worker, ctx = _batch(has_window, first)
    worker._can_route_fa_wait = Mock(return_value=True)
    requests = worker._get_connector_metadata().request_meta
    requests["second"] = requests["req"]
    worker.fa_store.load_data.side_effect = [object(), object()]
    if has_window:
        worker.wa_store.load_data.side_effect = [object(), object()]
    assert not outer.supports_composite_kv_loads
    outer.start_load_kv(ctx)
    assert outer.supports_composite_kv_loads
    assert worker.fa_store.load_data.call_count == 2
    if has_window:
        assert worker.wa_store.wait.call_count == 2
    *early, source = ctx.no_compile_layers
    for name in early:
        outer.wait_for_layer_load(name)
    worker.fa_store.wait.assert_not_called()
    assert not worker.device.destroyed
    outer.wait_for_layer_load(source)
    outer.wait_for_layer_load(source)
    outer.finish_forward()
    assert worker.fa_store.wait.call_count == 2
    assert not worker._rank_consistency._load_task_contexts
    assert not outer.supports_composite_kv_loads
    assert worker.device.created == worker.device.destroyed == [101]
    samples = [
        s
        for s in fake_ucmmetrics.updated
        if "layerwise_batch_load_wait_duration_sum_ms" in s
    ]
    assert len(samples) == 1
    assert (
        samples[0]["layerwise_batch_load_duration_sum_ms"]
        >= samples[0]["layerwise_batch_load_wait_duration_sum_ms"]
        >= 0
    )


@pytest.mark.parametrize(
    "reason",
    [
        "pcp",
        "ubatch",
        "graph",
        "metadata",
        "earlier_fa",
        "missing_layer",
        "hidden",
        "other_model",
        "sync",
    ],
)
def test_unsafe_forward_waits_before_return(reason):
    outer, worker, ctx = _batch()
    worker._can_route_fa_wait = Mock(return_value=reason != "hidden")
    if reason == "pcp":
        worker._vllm_config.parallel_config.prefill_context_parallel_size = 2
    elif reason == "ubatch":
        ctx.ubatch_slices = [object(), object()]
    elif reason == "graph":
        ctx.cudagraph_runtime_mode.name = "FULL"
    elif reason == "metadata":
        ctx.attn_metadata = None
    elif reason == "earlier_fa":
        next(iter(ctx.no_compile_layers.values())).role.has_long_context = True
    elif reason == "missing_layer":
        ctx.no_compile_layers.popitem()
    elif reason == "other_model":
        worker.is_ascend_v41_layout = False
    elif reason == "sync":
        worker.fawa_load_mode = "sync"
    outer.start_load_kv(ctx)
    worker.fa_store.wait.assert_called_once()
    assert worker.device.created == worker.device.destroyed == [101]
    assert not outer.supports_composite_kv_loads
    outer.finish_forward()


@pytest.mark.parametrize(
    "method",
    ["finish_forward", "wait_for_save", "clear_connector_metadata", "shutdown"],
)
def test_missing_callback_drains_before_releasing_buffers(method):
    outer, worker, ctx = _batch()
    worker._can_route_fa_wait = Mock(return_value=True)
    outer.start_load_kv(ctx)
    if method == "shutdown":
        outer.shutdown()
    else:
        with pytest.raises(RuntimeError, match="missed the FA wait"):
            getattr(outer, method)()
    worker.fa_store.wait.assert_called_once()
    assert worker.device.created == worker.device.destroyed == [101]
    assert not worker._rank_consistency._load_task_contexts


@pytest.mark.parametrize("failure", ["wa_submit", "fa_wait"])
def test_failure_preserves_sync_invalidation(failure):
    outer, worker, ctx = _batch(has_window=True)
    worker._can_route_fa_wait = Mock(return_value=True)
    if failure == "wa_submit":
        worker.wa_store.load_data.side_effect = RuntimeError("WA submit")
    else:
        worker.fa_store.wait.side_effect = RuntimeError("FA wait")
    outer.start_load_kv(ctx)
    if failure == "wa_submit":
        assert not outer.supports_composite_kv_loads
    else:
        outer.wait_for_layer_load(list(ctx.no_compile_layers)[-1])
    worker.fa_store.wait.assert_called_once()
    worker._connector_worker_meta.mark_failed.assert_called_once_with("req")
    assert worker._invalid_block_ids == {10, 11}
    assert worker.device.created == worker.device.destroyed == [101]


def test_late_boundary_cannot_hide_missing_wait():
    outer, worker, ctx = _batch()
    worker._can_route_fa_wait = Mock(return_value=True)
    outer.start_load_kv(ctx)
    with pytest.raises(RuntimeError, match="expected"):
        outer.wait_for_layer_load("model.layers.3.self_attn.v41_attn")
    worker.fa_store.wait.assert_called_once()
    assert worker.device.created == worker.device.destroyed == [101]


def test_no_external_hit_skips_submission_and_routing():
    outer, worker, ctx = _batch()
    worker._get_connector_metadata().request_meta["req"].load_keys = []
    worker._can_route_fa_wait = Mock()
    outer.start_load_kv(ctx)
    worker.fa_store.load_data.assert_not_called()
    worker._can_route_fa_wait.assert_not_called()
    assert not worker.device.created
    assert not outer.supports_composite_kv_loads


@pytest.mark.parametrize("route", ["direct", "multi", "hidden"])
def test_ascend_composite_route(monkeypatch, route):
    """Exercise real vLLM pre_forward and vllm-ascend callback routing on CPU."""
    from test_fawa_vllm_protocol import _engine_protocol

    src = os.getenv("VLLM_ASCEND_SOURCE_DIR")
    if not src:
        pytest.skip(
            "set VLLM_ASCEND_SOURCE_DIR and VLLM_SOURCE_DIR for protocol replay"
        )
    engine = _engine_protocol()
    path = "vllm_ascend/attention/utils.py"
    ref = os.getenv("VLLM_ASCEND_SOURCE_REF")
    source = (
        subprocess.check_output(["git", "-C", src, "show", f"{ref}:{path}"], text=True)
        if ref
        else (Path(src) / path).read_text()
    )
    outer, worker, ctx = _batch()
    group = (
        outer
        if route == "direct"
        else NS(
            sub_connectors=[outer] if route == "multi" else [],
            has_connector_metadata=lambda: True,
        )
    )
    api = dict(
        get_forward_context=lambda: ctx,
        get_kv_transfer_group=lambda: group,
        has_kv_transfer_group=lambda: True,
        is_v1_kv_transfer_group=lambda: True,
    )
    module = ast.parse("from __future__ import annotations")
    names = {
        "_kv_layer_transfer_connectors",
        "_supports_attention_prefetch_gate",
        "wait_for_kv_layer_from_connector",
    }
    module.body.extend(
        n for n in ast.parse(source).body if getattr(n, "name", None) in names
    )
    exec(compile(module, path, "exec"), api)
    monkeypatch.setitem(sys.modules, "vllm.distributed.kv_transfer", NS(**api))
    monkeypatch.setitem(sys.modules, "vllm_ascend.attention.utils", NS(**api))
    adapter = object.__new__(engine.ActiveKVConnector)
    adapter._disabled = False
    adapter.kv_connector = outer
    adapter._start_load_kv.__globals__["get_forward_context"] = lambda: ctx
    adapter.pre_forward(
        NS(
            kv_connector_metadata=worker._get_connector_metadata(),
            has_sync_kv_loads=True,
        )
    )
    *early, source = ctx.no_compile_layers
    for name in early:
        api["wait_for_kv_layer_from_connector"](name)
    assert worker.fa_store.wait.call_count == int(route == "hidden")
    api["wait_for_kv_layer_from_connector"](source)
    worker.fa_store.wait.assert_called_once()
    outer.finish_forward()
