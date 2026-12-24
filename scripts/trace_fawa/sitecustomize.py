"""Opt-in, single-host vLLM FAWA timeline for short diagnostic runs.

Set UCM_FAWA_TRACE_DIR to a fresh local directory and prepend this directory
(scripts/trace_fawa) to PYTHONPATH before launching the prefill service.
Use "LC_ALL=C sort -n <trace-dir>/*.log" to merge worker and engine spans.
The first three columns are monotonic start, end and elapsed milliseconds.
Spans can nest or overlap. Compare timestamps only within the same host.
"""

import os
import sys
from functools import wraps
from queue import Queue
from time import monotonic_ns

_directory = os.environ.get("UCM_FAWA_TRACE_DIR")


def _record(dp, name, start, end, detail=""):
    global _directory
    if not _directory:
        return
    pid = os.getpid()
    try:
        with open(os.path.join(_directory, f"{pid}.log"), "a") as log:
            print(
                f"{start / 1e6:.3f} {end / 1e6:.3f} {(end - start) / 1e6:.3f} "
                f"dp={dp} pid={pid} {name} {detail}",
                file=log,
            )
    except OSError as exc:
        # A trace write failure after submit must never lose a live Store task.
        _directory = None
        print(f"Disabling FAWA trace: {exc}", file=sys.stderr)


def _trace(obj, name, dp, details=None):
    original = getattr(obj, name, None)
    if original is None:
        return

    @wraps(original)
    def timed(*args, **kwargs):
        start = monotonic_ns()
        result = original(*args, **kwargs)
        end = monotonic_ns()
        detail = details(args, kwargs, result) if details else ""
        _record(dp, name, start, end, detail)
        return result

    setattr(obj, name, timed)


def _schedule_detail(args, kwargs, output):
    metadata = getattr(output, "kv_connector_metadata", None)
    children = getattr(metadata, "metadata", None)
    plans = children if isinstance(children, (list, tuple)) else (metadata,)
    sync, prefetch = [], []
    for plan in plans:
        requests = getattr(plan, "request_meta", None)
        if not isinstance(requests, dict):
            continue
        for req_id, dispatch in requests.items():
            keys = getattr(dispatch, "load_keys", None)
            if isinstance(keys, list) and keys and hasattr(dispatch, "load_async"):
                (prefetch if dispatch.load_async else sync).append(req_id)
    return (
        f"tokens={output.total_num_scheduled_tokens} "
        f"compute={getattr(output, 'num_scheduled_tokens', {})!r} "
        f"sync={sync!r} prefetch={prefetch!r}"
    )


def _instrument_loop(core):
    # Instrument the concrete scheduler and bound step_fn chosen at startup,
    # including Ascend overrides and the async batch-queue path.
    dp = getattr(core, "dp_rank", None)
    sched = core.scheduler
    step = core.step_fn.__name__
    now = monotonic_ns()
    _record(
        dp,
        "loop",
        now,
        now,
        f"{type(core).__name__} {type(sched).__name__} {step} "
        f"depth={core.batch_queue_size}",
    )
    _trace(core, "_process_input_queue", dp)
    if isinstance(core.input_queue, Queue):
        _trace(
            core.input_queue,
            "get",
            dp,
            lambda a, k, out: f"input_queue block={a[0] if a else k.get('block', True)}",
        )
    _trace(core, "_process_engine_step", dp)
    _trace(core, "execute_dummy_batch", dp)
    _trace(core, "_has_global_unfinished_reqs", dp)
    _trace(
        core,
        "step_fn",
        dp,
        lambda a, k, out: f"{step} executed={out[1]} queued={len(core.batch_queue or ())}",
    )
    _trace(sched, "schedule", dp, _schedule_detail)
    _trace(sched, "update_from_output", dp)

    def received(args, kwargs, result):
        output = args[0] if args else kwargs["kv_connector_output"]
        return f"recv={output.finished_recving!r}"

    def request(args, kwargs, result):
        req = args[0] if args else kwargs["request"]
        return f"req={req.request_id!r}"

    def allocation(args, kwargs, result):
        tokens = args[1] if len(args) > 1 else kwargs.get("num_new_tokens")
        return (
            f"{request(args, kwargs, result)} tokens={tokens} "
            f"delay_cache={kwargs.get('delay_cache_blocks', False)} "
            f"allocated={result is not None}"
        )

    _trace(sched, "_update_from_kv_xfer_finished", dp, received)
    _trace(sched, "_update_waiting_for_remote_kv", dp, request)
    _trace(sched.kv_cache_manager, "allocate_slots", dp, allocation)
    _trace(sched.connector, "update_state_after_alloc", dp, request)


def patch_engine(module):
    def wrap_loop(original):
        @wraps(original)
        def run(core, *args, **kwargs):
            _instrument_loop(core)
            return original(core, *args, **kwargs)

        return run

    for name in ("EngineCoreProc", "DPEngineCoreProc"):
        cls = getattr(module, name, None)
        if cls and "run_busy_loop" in vars(cls):
            cls.run_busy_loop = wrap_loop(cls.run_busy_loop)


def patch_worker(module):
    cls = module.UCMFAWAConnector
    submit = cls._submit_load_task
    start_load = cls.start_load_kv
    wait = cls._wait_load_task
    poll = cls.get_finished

    @wraps(submit)
    def submit_task(self, *args, **kwargs):
        start = monotonic_ns()
        task = submit(self, *args, **kwargs)
        end = monotonic_ns()
        _record(
            self._dp_rank, "submit", start, end, f"req={task.request_id!r} {task.label}"
        )
        return task

    @wraps(start_load)
    def start_load_kv(self, *args, **kwargs):
        start = monotonic_ns()
        result = start_load(self, *args, **kwargs)
        end = monotonic_ns()
        pending = getattr(self, "_deferred_fa", None)
        _record(
            self._dp_rank,
            "fawa_start",
            start,
            end,
            f"deferred_to={getattr(pending, 'boundary', None)}",
        )
        return result

    @wraps(wait)
    def wait_task(self, load_task):
        start = monotonic_ns()
        ok = wait(self, load_task)
        _record(
            self._dp_rank,
            "wait_load",
            start,
            monotonic_ns(),
            f"req={load_task.request_id!r} {load_task.label} ok={ok}",
        )
        return ok

    @wraps(poll)
    def get_finished(self, *args, **kwargs):
        start = monotonic_ns()
        result = poll(self, *args, **kwargs)
        end = monotonic_ns()
        previous = getattr(self, "_trace_last_poll_ns", None)
        self._trace_last_poll_ns = start
        gap = f"{(start - previous) / 1e6:.3f}" if previous else "-"
        _record(
            self._dp_rank,
            "get_finished",
            start,
            end,
            f"gap_ms={gap} recv={result[1]!r}",
        )
        return result

    cls._submit_load_task = submit_task
    cls.start_load_kv = start_load_kv
    cls._wait_load_task = wait_task
    cls.get_finished = get_finished


def patch_ascend(module):
    cls = getattr(module, "NPUWorker", None)
    if cls is None or not hasattr(cls, "execute_dummy_batch"):
        return
    original = cls.execute_dummy_batch

    @wraps(original)
    def execute_dummy_batch(self, *args, **kwargs):
        start = monotonic_ns()
        result = original(self, *args, **kwargs)
        end = monotonic_ns()
        _record(
            self.vllm_config.parallel_config.data_parallel_rank, "npu_dummy", start, end
        )
        return result

    cls.execute_dummy_batch = execute_dummy_batch


if _directory:
    from wrapt import register_post_import_hook

    os.makedirs(_directory, exist_ok=True)
    register_post_import_hook(patch_engine, "vllm.v1.engine.core")
    register_post_import_hook(patch_worker, "ucm.integration.vllm.hma_connector")
    register_post_import_hook(patch_ascend, "vllm_ascend.worker.worker")
