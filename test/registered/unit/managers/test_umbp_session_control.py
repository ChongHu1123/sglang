"""Delivery outcomes on the tokenizer's single-scheduler control channel."""

import asyncio
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=1, suite="base-a-test-cpu")

from sglang.srt.managers.io_struct import (
    CloseSessionReqInput,
    UMBPRetentionControlOutput,
)
from sglang.srt.managers.tokenizer_control_mixin import TokenizerControlMixin
from sglang.srt.managers.tokenizer_manager import TokenizerManager
from sglang.srt.mem_cache.storage.umbp.retention import UMBPRetentionBranch


class TestControlDelivery(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.manager = SimpleNamespace(
            auto_create_handle_loop=Mock(),
            umbp_control_futures={},
            _async_dispatch_to_scheduler=AsyncMock(),
        )

    def request(self, instance):
        return CloseSessionReqInput(
            session_id="s", umbp_retention_id=instance, umbp_retention_revision=3
        )

    def send(self, obj):
        return TokenizerControlMixin._umbp_session_control(self.manager, obj)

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
        first, second = self.request("old"), self.request("new")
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
        self.assertEqual(branch.replace(2, ["x"], 1000), "CLOSING")
        self.assertEqual(branch.end(4), "CONFLICT")
        self.assertEqual(branch.end(3), "DUPLICATE")
        self.assertEqual(branch.end(3), "UNAVAILABLE")
        self.assertEqual(branch.replace(2, ["x"], 1000), "ENDED")
        for call in client.end_context.call_args_list:
            rev = call.args[0]
            self.assertEqual(
                (rev.owner_epoch, rev.adapter_epoch, rev.branch, rev.revision),
                (*branch.identity, 3),
            )


if __name__ == "__main__":
    unittest.main()
