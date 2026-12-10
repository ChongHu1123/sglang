"""Delivery outcomes on the tokenizer's single-scheduler control channel."""

import asyncio
import sys
import unittest
from threading import Event
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=1, suite="base-a-test-cpu")

from sglang.srt.managers.io_struct import (
    CloseSessionReqInput,
    UMBPReplaceStatusReqInput,
    UMBPRetentionControlOutput,
)
from sglang.srt.managers.tokenizer_control_mixin import TokenizerControlMixin
from sglang.srt.managers.tokenizer_manager import TokenizerManager
from sglang.srt.mem_cache.storage.umbp.retention import (
    ReplaceWorker,
    UMBPRetentionBranch,
)


class TestControlDelivery(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.worker = ReplaceWorker()
        self.addCleanup(self.worker.close)
        self.manager = SimpleNamespace(
            auto_create_handle_loop=Mock(),
            umbp_control_futures={},
            _async_dispatch_to_scheduler=AsyncMock(),
        )

    def replace(self, branch, revision, keys, lease_ms):
        result = branch.submit(self.worker, revision, keys, lease_ms)
        if isinstance(result, str):
            return result
        result.future.result(timeout=5)
        result.result()
        return result.receipt["status"]

    def request(self, instance):
        return CloseSessionReqInput(
            session_id="s", umbp_retention_id=instance, umbp_retention_revision=3
        )

    def send(self, obj):
        return TokenizerControlMixin.umbp_session_control(self.manager, obj)

    async def test_dp_rejected_before_dispatch(self):
        parallel = SimpleNamespace(dp_size=2, tp_size=1, pp_size=1, attn_cp_size=1)
        with patch("sglang.srt.runtime_context.get_parallel", return_value=parallel):
            result = await self.send(self.request("x"))
        self.assertEqual(
            result, {"session_id": "s", "dispatched": False, "status": "UNSUPPORTED"}
        )
        self.manager._async_dispatch_to_scheduler.assert_not_awaited()

    @patch(
        "sglang.srt.mem_cache.storage.umbp.retention.supports_retention_control",
        return_value=True,
    )
    async def test_correlates_out_of_order_replies_by_control_rid(self, supported):
        queue = asyncio.Queue()
        self.manager._async_dispatch_to_scheduler.side_effect = queue.put
        first = self.request("old")
        second = UMBPReplaceStatusReqInput(
            session_id="s", umbp_retention_id="new", umbp_retention_revision=1
        )
        calls = [asyncio.create_task(self.send(obj)) for obj in (first, second)]
        await queue.get()
        await queue.get()
        self.assertNotEqual(first.rid, second.rid)
        for obj, status in ((second, "APPLIED"), (first, "DUPLICATE")):
            TokenizerManager._handle_umbp_control_output(
                self.manager,
                UMBPRetentionControlOutput(rid=obj.rid, session_id="s", status=status),
            )
        results = await asyncio.gather(*calls)
        self.assertEqual([r["status"] for r in results], ["DUPLICATE", "APPLIED"])
        self.assertTrue(all(r["dispatched"] for r in results))

    @patch(
        "sglang.srt.mem_cache.storage.umbp.retention.supports_retention_control",
        return_value=True,
    )
    async def test_uncertain_delivery_and_late_reply(self, supported):
        obj = self.request("x")
        self.manager._async_dispatch_to_scheduler.side_effect = OSError("send failed")
        self.assertEqual(
            await self.send(obj),
            {"session_id": "s", "dispatched": False, "status": "UNAVAILABLE"},
        )
        self.manager._async_dispatch_to_scheduler.side_effect = None
        with patch(
            "sglang.srt.managers.tokenizer_control_mixin._UMBP_CONTROL_TIMEOUT_S", 0.02
        ):
            self.assertEqual(
                await self.send(obj),
                {"session_id": "s", "dispatched": True, "status": "UNAVAILABLE"},
            )
            query = UMBPReplaceStatusReqInput(
                session_id="s", umbp_retention_id="x", umbp_retention_revision=1
            )
            self.assertEqual(
                await self.send(query),
                {"session_id": "s", "dispatched": True, "status": "QUERY_UNAVAILABLE"},
            )
        TokenizerManager._handle_umbp_control_output(
            self.manager,
            UMBPRetentionControlOutput(rid=obj.rid, session_id="s", status="APPLIED"),
        )
        self.assertFalse(self.manager.umbp_control_futures)

    def test_bad_turn_is_rejected_before_scheduler_ipc(self):
        from sglang.srt.managers.io_struct import SessionParams

        for instance, revision, lease in (
            (["x"], 1, 30),
            ("x", True, 30),
            ("x", 1, -1),
        ):
            with self.subTest(instance=instance, revision=revision, lease=lease):
                with self.assertRaisesRegex(ValueError, "UMBP generation"):
                    SessionParams(
                        umbp_retention_id=instance,
                        umbp_retention_revision=revision,
                        umbp_retention_lease_ms=lease,
                    )

    def test_scheduler_processes_plain_batch_while_replace_retry_is_pending(self):
        from sglang.srt.managers.scheduler import Scheduler

        entered, release = Event(), Event()
        calls = []
        owner = Mock()
        owner.end_context.return_value.name = "APPLIED"
        branch = UMBPRetentionBranch(None, owner, ("e" * 32, "a", "b"), 60000)

        def replace(context, keys, lease_ms):
            calls.append((context, tuple(keys), lease_ms))
            if len(calls) == 1:
                return SimpleNamespace(name="UNAVAILABLE")
            entered.set()
            if not release.wait(5):
                raise AssertionError("ordinary batch was blocked by the retry")
            return SimpleNamespace(name="DUPLICATE")

        owner.replace_context.side_effect = replace
        scheduler = Mock(gracefully_exit=False)
        scheduler.pause_state.paused = False
        scheduler.get_next_batch_to_run.side_effect = [
            SimpleNamespace(batch_to_run=batch, running_batch=batch)
            for batch in ("retained", "ordinary")
        ]

        def finish(batch, result):
            if batch == "retained":
                keys = ["prompt", "sampled-decode"]
                self.assertEqual(self.replace(branch, 1, keys, 30000), "RETRY_PENDING")
                keys.clear()
            else:
                self.assertTrue(entered.wait(5))
                self.assertEqual(branch.retry_status(1), "RETRY_PENDING")
                self.assertEqual(branch.end(2), "BUSY")
                self.assertEqual(self.replace(branch, 3, [], 500), "CLOSING")
                owner.end_context.assert_not_called()
                scheduler.gracefully_exit = True

        scheduler.process_batch_result.side_effect = finish
        binding = SimpleNamespace(ContextRevision=lambda *args: args)
        with patch.dict(sys.modules, {"mori.umbp": binding}):
            try:
                Scheduler.event_loop_normal(scheduler)
                self.assertEqual(scheduler.ingest_requests.call_count, 2)
            finally:
                release.set()
            branch.retry.result(timeout=5)
            self.assertEqual(branch.retry_status(1), "DUPLICATE")
            self.assertEqual(branch.end(2), "APPLIED")
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0], calls[1])

    def test_first_replace_defers_only_its_finished_response(self):
        for lost, cancel in ((False, False), (True, False), (False, True)):
            with self.subTest(lost=lost, cancel=cancel):
                self._first_replace_through_scheduler(lost, cancel)

    def _first_replace_through_scheduler(self, lost, cancel):
        from array import array

        from sglang.srt.managers.io_struct import AbortReq, unwrap_from_pickle
        from sglang.srt.managers.req import Req
        from sglang.srt.managers.req_types import FINISH_LENGTH
        from sglang.srt.managers.scheduler import Scheduler
        from sglang.srt.managers.scheduler_components.output_streamer import (
            SchedulerOutputStreamer,
        )
        from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
        from sglang.srt.sampling.sampling_params import SamplingParams
        from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
        from sglang.test.test_utils import published_topology

        entered, release = Event(), Event()
        owner, store, cache = Mock(), object(), Mock()
        branch = UMBPRetentionBranch(
            store, owner, ("e", "a", "b"), 60_000, generation=1
        )
        cache._umbp_branches = {("s", "i"): branch}
        cache._umbp_replace_worker = self.worker
        cache._umbp_retention_backend.return_value = (store, cache)
        cache.session_refs.session_id_for_req.return_value = "s"
        cache.session_refs.current_generation.return_value = 1
        cache.tree_core.collect_path_info.return_value = [[]]
        cache.retention_keys.return_value = ([], 1)
        cache.end_umbp_retention.side_effect = lambda *args: (
            UnifiedRadixCache.end_umbp_retention(cache, *args)
        )
        cache.umbp_replace_status.side_effect = lambda *args: (
            UnifiedRadixCache.umbp_replace_status(cache, *args)
        )

        def replace(context, keys, lease_ms):
            self.assertEqual(
                (context, keys, lease_ms), ((*branch.identity, 1), [], 1000)
            )
            entered.set()
            if not release.wait(5):
                raise AssertionError("first Replace blocked the scheduler")
            if lost:
                if owner.replace_context.call_count == 1:
                    raise TimeoutError("original reply lost")
                return SimpleNamespace(name="DUPLICATE")
            return SimpleNamespace(name="APPLIED")

        owner.replace_context.side_effect = replace
        owner.end_context.return_value.name = "APPLIED"
        outputs = []
        scheduler = Mock(
            gracefully_exit=False, tree_cache=cache, scheduler_stage_metrics=None
        )
        scheduler.pause_state.paused = False
        scheduler.session_controller.get.return_value = None
        scheduler.collect_inflight_reqs.return_value = ()
        binding = SimpleNamespace(ContextRevision=lambda *args: args)
        with published_topology(), patch.dict(sys.modules, {"mori.umbp": binding}):
            scheduler.output_streamer = SchedulerOutputStreamer(
                send_to_detokenizer=SimpleNamespace(send_output=outputs.append),
                tree_cache=cache,
                server_args=SimpleNamespace(enable_lmcache=False),
                spec_algorithm=SpeculativeAlgorithm.NONE,
                is_generation=True,
                skip_tokenizer_init=True,
                enable_hicache_storage=lambda: False,
            )
            scheduler.defer_response.side_effect = lambda req, c: (
                Scheduler.defer_response(scheduler, req, c)
            )
            Scheduler.init_request_retirer(scheduler)
            Scheduler.init_deferred_responses(scheduler)
            scheduler.request_lists.side_effect = (
                scheduler.deferred_responses.request_lists
            )
            reqs = [
                Req(rid, "", array("q", [1]), SamplingParams(), session_id="s")
                for rid in ("retained", "plain")
            ]
            for req in reqs:
                req.output_ids.append(2)
                req.finished_reason = FINISH_LENGTH(1)
                req.kv.req_pool_idx = 0
            reqs[0].umbp_retention = ("i", 1, 1000)
            reqs[0].session_generation = 1
            scheduler.process_batch_result.side_effect = lambda batch, result: (
                Scheduler.process_batch_result(scheduler, batch, result)
            )

            def checkpoint(req, tree, *, checkpoint):
                if req.umbp_retention:
                    UnifiedRadixCache._retain_umbp_prefix(
                        tree, req, 0, expected_pages=0
                    )
                req.kv.req_pool_idx = None

            def finish(batch, result):
                for req in batch.reqs:
                    scheduler.request_retirer.release(req, checkpoint=True)
                scheduler.output_streamer.stream_output(batch.reqs, False)

            scheduler.batch_result_processor.process_batch_result_decode.side_effect = (
                finish
            )
            batches = [Mock(reqs=[req]) for req in reqs] + [Mock(reqs=[])]
            scheduler.get_next_batch_to_run.side_effect = [
                SimpleNamespace(batch_to_run=b, running_batch=b) for b in batches
            ]

            def launch(batch):
                if batch is batches[1]:
                    self.assertTrue(entered.wait(5))
                    self.assertFalse(outputs)
                    close = CloseSessionReqInput(
                        session_id="s", umbp_retention_id="i", umbp_retention_revision=2
                    )
                    self.assertEqual(
                        Scheduler.close_session(scheduler, close).status, "BUSY"
                    )
                    owner.end_context.assert_not_called()
                elif batch is batches[2]:
                    self.assertEqual([out.rids for out in outputs], [["plain"]])
                    self.assertFalse(reqs[0].finished_output)
                    ((_, completion),) = scheduler.deferred_responses.held.items()
                    if cancel:
                        Scheduler.abort_request(scheduler, AbortReq(rid="retained"))
                        self.assertFalse(scheduler.deferred_responses.has_pending())
                        scheduler.send_abort_output.assert_called_once()
                        query = UMBPReplaceStatusReqInput(
                            session_id="s",
                            umbp_retention_id="i",
                            umbp_retention_revision=1,
                        )
                        self.assertEqual(
                            Scheduler.umbp_replace_status(scheduler, query).status,
                            "REPLACE_PENDING",
                        )
                    logged = Event()
                    completion.future.add_done_callback(lambda _: logged.set())
                    release.set()
                    self.assertTrue(logged.wait(5))
                    scheduler.gracefully_exit = True

            scheduler.run_batch.side_effect = launch
            try:
                with (
                    self.assertLogs(UnifiedRadixCache.__module__, "INFO") as logs,
                    patch(
                        "sglang.srt.managers.scheduler_components.request_retirer.release_kv_cache",
                        side_effect=checkpoint,
                    ),
                ):
                    Scheduler.event_loop_normal(scheduler)
            finally:
                release.set()
            status = "RETRY_PENDING" if lost else "APPLIED"
            self.assertEqual(
                [r.getMessage() for r in logs.records if "ReplaceContext" in r.msg],
                [f"UMBP ReplaceContext session=s revision=1 keys=0 status={status}"],
            )
            if cancel:
                self.assertEqual([out.rids for out in outputs], [["plain"]])
            else:
                self.assertEqual(
                    [out.rids for out in outputs], [["plain"], ["retained"]]
                )
                self.assertEqual(
                    unwrap_from_pickle(outputs[-1].customized_info)["umbp_retention"],
                    [
                        {
                            "status": status,
                            "key_count": 0,
                        }
                    ],
                )
            if lost:
                branch.retry.result(timeout=5)
                query = UMBPReplaceStatusReqInput(
                    session_id="s", umbp_retention_id="i", umbp_retention_revision=1
                )
                self.assertEqual(
                    Scheduler.umbp_replace_status(scheduler, query).status, "DUPLICATE"
                )
            self.assertEqual(branch.end(2), "APPLIED")
            owner.end_context.assert_called_once_with((*branch.identity, 2))

    def test_first_replace_fifo_capacity_cancellation_and_end_fence(self):
        lane = ReplaceWorker(capacity=4)
        self.addCleanup(lane.close)
        entered, release = Event(), Event()
        calls = []

        def replace(context, keys, lease):
            calls.append((context, keys, lease))
            if len(calls) == 1:
                entered.set()
                if not release.wait(5):
                    raise AssertionError("initial call never released")
            return SimpleNamespace(name="APPLIED")

        owner = SimpleNamespace(
            replace_context=replace,
            end_context=Mock(return_value=SimpleNamespace(name="APPLIED")),
        )
        a, b = [
            UMBPRetentionBranch(None, owner, ("e", "a", inst), 60_000)
            for inst in ("one", "two")
        ]
        with patch.dict(
            sys.modules,
            {"mori.umbp": SimpleNamespace(ContextRevision=lambda *args: args)},
        ):
            try:
                keys = ["frozen"]
                first = a.submit(lane, 1, keys, 999)
                self.assertTrue(entered.wait(5))
                second = a.submit(lane, 2, keys, 998)
                other = b.submit(lane, 1, keys, 997)
                dropped = b.submit(lane, 2, keys, 996)
                keys.clear()
                dropped.cancel()
                released = Event()
                dropped.future.add_done_callback(lambda _: released.set())
                self.assertEqual(b.submit(lane, 3, [], 100), "BUSY")
                self.assertEqual(a.end(1), "STALE_REVISION")
                self.assertEqual(a.end(2), "STALE_REVISION")
                self.assertEqual(a.end(3), "BUSY")
                self.assertEqual(a.submit(lane, 4, [], 100), "CLOSING")
                owner.end_context.assert_not_called()
            finally:
                release.set()
            self.assertTrue(released.wait(5))
            # Three completed, unconsumed receipts still occupy three slots.
            last = b.submit(lane, 3, [], 100)
            last.future.result(timeout=5)
            self.assertEqual(b.submit(lane, 4, [], 100), "BUSY")
            for op in (first, second, other, last):
                op.result()
                self.assertEqual(op.receipt["status"], "APPLIED")
            self.assertEqual(
                calls,
                [
                    ((*a.identity, 1), ["frozen"], 999),
                    ((*a.identity, 2), ["frozen"], 998),
                    ((*b.identity, 1), ["frozen"], 997),
                    ((*b.identity, 3), [], 100),
                ],
            )
            self.assertEqual(a.end(3), "APPLIED")

    def test_close_worker_cancels_queue_and_preserves_uncertain_first(self):
        entered, release = Event(), Event()
        owner = Mock()
        branch = UMBPRetentionBranch(None, owner, ("e", "a", "b"), 60000)

        def lose(*args):
            entered.set()
            if not release.wait(5):
                raise AssertionError("shutdown waited on the owner")
            raise TimeoutError("lost after dispatch")

        owner.replace_context.side_effect = lose
        with patch.dict(
            sys.modules,
            {"mori.umbp": SimpleNamespace(ContextRevision=lambda *args: args)},
        ):
            try:
                first = branch.submit(self.worker, 1, ["one"], 1000)
                self.assertTrue(entered.wait(5))
                queued = branch.submit(self.worker, 2, ["two"], 1000)
                self.worker.close()
                self.assertTrue(queued.future.cancelled())
                self.assertFalse(first.done())
                self.assertEqual(branch.end(3), "BUSY")
            finally:
                release.set()
            first.future.result(timeout=5)
            first.result()
            queued.result()
            self.assertEqual(first.receipt["status"], "UNAVAILABLE")
            self.assertEqual(queued.receipt["status"], "UNAVAILABLE")
            self.assertEqual(branch.retry_status(1), "NO_RETRY")
            owner.replace_context.assert_called_once()

    def test_cleanup_after_checkpoint_or_defer_failure(self):
        from sglang.srt.managers.req_types import FINISH_LENGTH
        from sglang.test.scheduler_test_utils import FakeReq, release_only_retirer

        for stage in ("checkpoint", "defer"):
            with self.subTest(stage=stage):
                lane = ReplaceWorker(capacity=1)
                self.addCleanup(lane.close)
                entered, release, freed = Event(), Event(), Event()
                owner = Mock()
                branch = UMBPRetentionBranch(None, owner, ("e", "a", "b"), 60000)
                req = FakeReq(
                    finished_reason=FINISH_LENGTH(1),
                    kv=SimpleNamespace(holds_kv=True, retraction_backup=None),
                )
                retirer = release_only_retirer()
                retirer.sampling_params_pool = Mock()
                retirer.defer_response = Mock(side_effect=RuntimeError("defer"))

                def replace(*args):
                    entered.set()
                    if not release.wait(5):
                        raise AssertionError("failed release stranded the scheduler")
                    return SimpleNamespace(name="APPLIED")

                owner.replace_context.side_effect = replace
                owner.end_context.return_value.name = "APPLIED"

                def checkpoint(req, *args, **kwargs):
                    nonlocal op
                    op = branch.submit(lane, 1, ["one"], 1000)
                    req.umbp_retention_completion = op
                    req.umbp_retention_result = op.receipt
                    self.assertTrue(entered.wait(5))
                    if stage == "checkpoint":
                        raise RuntimeError(stage)

                op = None
                with (
                    patch.dict(
                        sys.modules,
                        {
                            "mori.umbp": SimpleNamespace(
                                ContextRevision=lambda *args: args
                            )
                        },
                    ),
                    patch(
                        "sglang.srt.managers.scheduler_components.request_retirer.release_kv_cache",
                        side_effect=checkpoint,
                    ),
                ):
                    try:
                        with self.assertRaisesRegex(RuntimeError, stage):
                            retirer.release(req, checkpoint=True)
                        self.assertIsNone(req.umbp_retention_completion)
                        self.assertEqual(
                            req.umbp_retention_result,
                            {"status": "UNAVAILABLE", "key_count": 1},
                        )
                        self.assertTrue(op.cancelled.is_set())
                        self.assertEqual(branch.retry_status(1), "REPLACE_PENDING")
                        self.assertEqual(branch.end(2), "BUSY")
                        op.future.add_done_callback(lambda _: freed.set())
                    finally:
                        release.set()
                    self.assertTrue(freed.wait(5))
                    self.assertTrue(lane.responses.acquire(blocking=False))
                    lane.responses.release()
                    self.assertEqual(branch.retry_status(1), "NO_RETRY")
                    self.assertEqual(branch.end(2), "APPLIED")

    def test_exceptional_completion_releases_delivery_capacity(self):
        lane = ReplaceWorker(capacity=1)
        self.addCleanup(lane.close)
        branch = UMBPRetentionBranch(None, Mock(), ("e", "a", "b"), 60000)
        with (
            patch.dict(
                sys.modules,
                {"mori.umbp": SimpleNamespace(ContextRevision=lambda *args: args)},
            ),
            patch.object(
                branch, "_replace_admitted", side_effect=RuntimeError("worker error")
            ),
        ):
            first = branch.submit(lane, 1, [], 1000)
            self.assertIsInstance(first.future.exception(timeout=5), RuntimeError)
            with self.assertRaisesRegex(RuntimeError, "worker error"):
                first.result()
            self.assertEqual(first.receipt["status"], "UNAVAILABLE")
            self.assertTrue(lane.responses.acquire(blocking=False))
            lane.responses.release()

    def test_submission_failure_rolls_back_both_slots_and_end_fence(self):
        from sglang.srt.mem_cache.storage.umbp import retention

        for operation, error in (
            ("start", RuntimeError("cannot start new thread")),
            ("start", OSError("cannot allocate thread")),
            ("Future", MemoryError()),
            ("ReplaceCompletion", MemoryError()),
            ("put", MemoryError()),
        ):
            with self.subTest(operation=operation, error=type(error).__name__):
                worker = ReplaceWorker(capacity=1)
                self.addCleanup(worker.close)
                worker.queue = Mock(wraps=worker.queue)
                target = {"start": retention.Thread, "put": worker.queue}.get(
                    operation, retention
                )
                owner = Mock()
                owner.replace_context.return_value.name = "APPLIED"
                branch = UMBPRetentionBranch(None, owner, ("e", "a", "b"), 1000)
                binding = SimpleNamespace(ContextRevision=lambda *args: args)
                with patch.dict(sys.modules, {"mori.umbp": binding}):
                    with patch.object(target, operation, side_effect=error):
                        if isinstance(error, RuntimeError):
                            self.assertEqual(
                                branch.submit(worker, 1, ["key"], 50), "BUSY"
                            )
                        else:
                            with self.assertRaises(type(error)):
                                branch.submit(worker, 1, ["key"], 50)
                    owner.replace_context.assert_not_called()
                    self.assertFalse(branch.replace_in_flight())
                    self.assertEqual(branch.highest_revision, 0)
                    retried = branch.submit(worker, 1, ["key"], 50)
                    retried.future.result(timeout=5)
                    retried.result()
                    self.assertEqual(
                        retried.receipt, {"status": "APPLIED", "key_count": 1}
                    )
                    owner.replace_context.assert_called_once_with(
                        (*branch.identity, 1), ["key"], 50
                    )

    def test_queued_replace_keeps_original_owner_payload_and_replay_deadline(self):
        for rpc_seconds in (0.25, 1.5):
            with self.subTest(rpc_seconds=rpc_seconds):
                self._check_queued_replay_deadline(rpc_seconds)

    def _check_queued_replay_deadline(self, rpc_seconds):
        entered, go = Event(), Event()
        owner = Mock()
        branch = UMBPRetentionBranch(
            None, owner, ("e", "a", "b"), 60000, max_keys=1, max_bytes=5
        )
        blocker = UMBPRetentionBranch(None, owner, ("e", "a", "other"), 60000)
        now = 100.0

        def replace(context, keys, lease):
            nonlocal now
            if owner.replace_context.call_count == 1:
                entered.set()
                if not go.wait(5):
                    raise AssertionError("could not release first call")
                return SimpleNamespace(name="APPLIED")
            if owner.replace_context.call_count == 2:
                now += rpc_seconds
                raise TimeoutError("uncertain initial result")
            return SimpleNamespace(name="DUPLICATE")

        owner.replace_context.side_effect = replace
        with (
            patch.dict(
                sys.modules,
                {"mori.umbp": SimpleNamespace(ContextRevision=lambda *args: args)},
            ),
            patch(
                "sglang.srt.mem_cache.storage.umbp.retention.time",
                SimpleNamespace(monotonic=lambda: now),
            ),
        ):
            try:
                self.assertEqual(
                    branch.submit(self.worker, 1, ["a", "b"], 1000), "LIMIT"
                )
                self.assertEqual(branch.submit(self.worker, 1, ["ＡＡ"], 1000), "LIMIT")
                first = blocker.submit(self.worker, 1, ["one"], 1000)
                self.assertTrue(entered.wait(5))
                keys = ["two"]
                second = branch.submit(self.worker, 2, keys, 1000)
                keys.clear()
                branch.client = Mock()
                now += 2.0
            finally:
                go.set()
            for op in (first, second):
                op.future.result(timeout=5)
                op.result()
            self.assertEqual(first.receipt["status"], "APPLIED")
            if rpc_seconds < 1.0:
                self.assertEqual(second.receipt["status"], "RETRY_PENDING")
                branch.retry.result(timeout=5)
                self.assertEqual(branch.retry_status(2), "DUPLICATE")
                self.assertEqual(owner.replace_context.call_count, 3)
            else:
                self.assertEqual(second.receipt["status"], "UNAVAILABLE")
                self.assertEqual(branch.retry_status(2), "NO_RETRY")
                self.assertEqual(owner.replace_context.call_count, 2)
            for recorded in owner.replace_context.call_args_list[1:]:
                self.assertEqual(recorded.args, ((*branch.identity, 2), ["two"], 1000))
            branch.client.replace_context.assert_not_called()

    def test_failed_background_reply_leaves_end_routable(self):
        owner = Mock()
        owner.replace_context.side_effect = [
            SimpleNamespace(name="UNAVAILABLE"),
            OSError("lost connection during replay"),
        ]
        owner.end_context.return_value.name = "APPLIED"
        branch = UMBPRetentionBranch(None, owner, ("e" * 32, "a", "b"), 60000)
        binding = SimpleNamespace(ContextRevision=lambda *args: args)
        with patch.dict(sys.modules, {"mori.umbp": binding}):
            with self.assertLogs(
                "sglang.srt.mem_cache.storage.umbp.retention", "ERROR"
            ):
                self.assertEqual(
                    self.replace(branch, 1, ["key"], 30000), "RETRY_PENDING"
                )
                branch.retry.result(timeout=5)
            self.assertEqual(branch.retry_status(1), "UNAVAILABLE")
            self.assertEqual(branch.end(2), "APPLIED")

    def test_late_replay_acceptance_preserves_the_end_address(self):
        now = 100.0
        owner = Mock()
        branch = UMBPRetentionBranch(None, owner, ("e" * 32, "a", "b"), 60000)

        def replace(*args):
            nonlocal now
            if owner.replace_context.call_count == 1:
                return SimpleNamespace(name="UNAVAILABLE")
            now += 5.0
            return SimpleNamespace(name="APPLIED")

        owner.replace_context.side_effect = replace
        with (
            patch.dict(
                sys.modules,
                {"mori.umbp": SimpleNamespace(ContextRevision=lambda *args: args)},
            ),
            patch(
                "sglang.srt.mem_cache.storage.umbp.retention.time",
                SimpleNamespace(monotonic=lambda: now),
            ),
        ):
            self.assertEqual(self.replace(branch, 1, ["key"], 10000), "RETRY_PENDING")
            branch.retry.result(timeout=5)
            now = 111.0
            self.assertEqual(branch.retry_status(1), "APPLIED")
            self.assertEqual(branch.route_expires_at, 115.0)
            now += 1
            self.assertEqual(branch.poll_retry(), "APPLIED")
            self.assertEqual(branch.route_expires_at, 115.0)

    def test_uncertain_owner_end_retries_original_identity(self):
        try:
            from mori.umbp import ContextResult
        except ImportError:
            self.skipTest("requires native MoRI identity type")
        client = Mock()
        client.end_context.side_effect = [
            RuntimeError("lost reply"),
            ContextResult.DUPLICATE,
            RuntimeError("retry timed out"),
        ]
        branch = UMBPRetentionBranch(
            object(), client, ("a" * 32, "adapter", "instance"), 60000
        )
        self.assertEqual(branch.end(3), "UNAVAILABLE")
        self.assertEqual(self.replace(branch, 2, ["x"], 1000), "CLOSING")
        self.assertEqual(branch.end(4), "CONFLICT")
        self.assertEqual(branch.end(3), "DUPLICATE")
        self.assertEqual(branch.end(3), "UNAVAILABLE")
        self.assertEqual(self.replace(branch, 2, ["x"], 1000), "ENDED")
        for call in client.end_context.call_args_list:
            rev = call.args[0]
            self.assertEqual(
                (rev.owner_epoch, rev.adapter_epoch, rev.branch, rev.revision),
                (*branch.identity, 3),
            )


if __name__ == "__main__":
    unittest.main()
