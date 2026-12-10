"""Tests for session references on UnifiedRadixCache."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

import ctypes
import os
import sys
import time
import unittest
from array import array
from concurrent.futures import Future
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.managers.req import Req
from sglang.srt.managers.req_types import FINISH_LENGTH
from sglang.srt.mem_cache.allocator import TokenToKVPoolAllocator
from sglang.srt.mem_cache.base_prefix_cache import (
    EvictParams,
    InsertParams,
    MatchPrefixParams,
)
from sglang.srt.mem_cache.cache_init_params import CacheInitParams
from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool, ReqToTokenPool
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.static_kv_storage import acquire_rows
from sglang.srt.mem_cache.unified_cache.components import ComponentType
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
from sglang.srt.mem_cache.utils import get_hash_str
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.test.test_utils import CustomTestCase
from sglang.test.tree_slots import tree_slots_of


def make_params(enable_session: bool) -> CacheInitParams:
    dtype = torch.float16
    kv_pool = MHATokenToKVPool(
        size=64,
        page_size=1,
        dtype=dtype,
        head_num=2,
        head_dim=8,
        layer_num=1,
        device="cpu",
        enable_memory_saver=False,
    )
    allocator = TokenToKVPoolAllocator(
        size=64,
        dtype=dtype,
        device="cpu",
        kvcache=kv_pool,
        need_sort=False,
    )
    req_pool = ReqToTokenPool(
        size=8,
        row_width=128,
        device="cpu",
        enable_memory_saver=False,
    )
    return CacheInitParams(
        disable=False,
        req_to_token_pool=req_pool,
        token_to_kv_pool_allocator=allocator,
        page_size=1,
        eviction_policy="lru",
        enable_session_radix_cache=enable_session,
        tree_slots=tree_slots_of((ComponentType.FULL,)),
    )


def insert(cache, token_ids):
    """Insert and return the tail node; the cache boundary hands back a NodeId."""
    indices = cache.token_to_kv_pool_allocator.alloc(len(token_ids))
    node_id = cache.insert(
        InsertParams(
            key=RadixKey(array("q", token_ids)),
            value=indices.to(torch.int64),
        )
    ).last_device_node
    return cache.tree_core.node_by_id(node_id)


def match_len(cache, token_ids) -> int:
    return cache.match_prefix(
        MatchPrefixParams(key=RadixKey(array("q", token_ids)))
    ).device_prefix_len


def register(cache, token_ids, session_id, generation=None):
    if generation is None:
        generation = cache.ensure_session_generation(session_id)
    leaf = cache.match_prefix(
        MatchPrefixParams(key=RadixKey(array("q", token_ids)))
    ).last_device_node
    cache.session_refs.register_session_ref(
        SimpleNamespace(
            session_id=session_id,
            session_generation=generation,
            session=None,
            origin_input_ids=array("q", token_ids),
            output_ids=array("q"),
            extra_key=None,
        ),
        leaf=leaf,
    )


class TestSessionUnifiedRadixCache(CustomTestCase):
    def setUp(self):
        self.cache = UnifiedRadixCache(make_params(enable_session=True))
        self.full = self.cache.components[ComponentType.FULL]
        self.addCleanup(self.cache.shutdown)

    def test_reopen_rejects_stale_generation(self):
        leaf = insert(self.cache, [1, 2, 3, 4])
        old_generation = self.cache.open_radix_session("s1")
        self.cache.release_radix_session("s1")
        self.cache.open_radix_session("s1")

        register(self.cache, [1, 2, 3, 4], "s1", old_generation)

        self.assertEqual(self.full.session_ref(leaf), 0)

    def test_unsupported_retention_registers_only_in_its_local_generation(self):
        from sglang.srt.managers.io_struct import SessionParams
        from sglang.srt.managers.scheduler import Scheduler

        cache = self.cache
        scheduler = SimpleNamespace(tree_cache=cache, enable_session_radix_cache=True)
        tokens = array("q", [1, 2, 3, 4])
        leaf = insert(cache, tokens)
        params = SessionParams(
            umbp_retention_id="old",
            umbp_retention_revision=1,
            umbp_retention_lease_ms=1000,
        )

        def create(params):
            req = Scheduler._create_generation_req(
                scheduler,
                SimpleNamespace(session_params=params),
                "r",
                "",
                tokens,
                SamplingParams(),
                session_id="s",
            )
            Scheduler._bind_session_generation(scheduler, req, "s")
            return req

        parallel = SimpleNamespace(dp_size=2, tp_size=1, pp_size=1, attn_cp_size=1)
        with patch("sglang.srt.runtime_context.get_parallel", return_value=parallel):
            plain = create(None)
            opted_in = create(params)
        self.assertEqual(opted_in.umbp_retention_result, {"status": "UNSUPPORTED"})
        self.assertIsNone(opted_in.umbp_retention)
        self.assertEqual(opted_in.session_generation, plain.session_generation)
        self.assertEqual(
            cache.session_refs.register_session_ref(opted_in, leaf.id), leaf.id
        )
        self.assertEqual(self.full.session_ref(leaf), 1)

        cache.release_radix_session("s")
        fresh = cache.open_radix_session("s")
        self.assertNotEqual(fresh, opted_in.session_generation)
        self.assertIsNone(cache.session_refs.register_session_ref(opted_in, leaf.id))
        with patch(
            "sglang.srt.mem_cache.storage.umbp.retention.supports_retention_control",
            return_value=True,
        ):
            stale = create(params)
        self.assertEqual(stale.umbp_retention_result, {"status": "UNKNOWN_INSTANCE"})
        self.assertIsNone(stale.session_generation)
        self.assertIsNone(cache.session_refs.register_session_ref(stale, leaf.id))
        self.assertEqual(self.full.session_ref(leaf), 0)

    def test_busy_end_starts_confirmation_window_on_owner_reply(self):
        cache = self.cache
        now = 100.0
        clock = SimpleNamespace(monotonic=lambda: now)
        owner = Mock()
        owner.get_lifetime_capabilities.return_value = SimpleNamespace(
            version=1, owner_epoch="e" * 32, max_lease_ms=60000
        )
        store = SimpleNamespace(client=owner)
        with (
            patch.dict(
                sys.modules,
                {"mori.umbp": SimpleNamespace(ContextRevision=lambda *args: args)},
            ),
            patch.object(cache, "_umbp_retention_backend", return_value=(store, store)),
            patch("sglang.srt.mem_cache.storage.umbp.retention.time", clock),
            patch("sglang.srt.mem_cache.unified_radix_cache.time", clock),
        ):
            for first in ("APPLIED", "UNAVAILABLE"):
                with self.subTest(first=first):
                    now = 100.0
                    owner.end_context.reset_mock()
                    owner.end_context.side_effect = [
                        RuntimeError("lost reply")
                        if first == "UNAVAILABLE"
                        else SimpleNamespace(name=first),
                        SimpleNamespace(name="DUPLICATE"),
                    ]
                    self.assertEqual(cache.open_umbp_retention("s", first), "ADMITTED")
                    branch = cache._umbp_branches["s", first]
                    branch.retry = Future()

                    def end(revision=2):
                        return cache.end_umbp_retention("s", first, revision)

                    self.assertEqual(end(), "BUSY")
                    now = 135.0
                    self.assertEqual(end(), "BUSY")
                    self.assertEqual(end(3), "CONFLICT")
                    self.assertEqual(branch.route_expires_at, 160.0)
                    owner.end_context.assert_not_called()
                    branch.retry.set_result(("DUPLICATE", 114.0))
                    now = 159.0
                    self.assertEqual(end(), first)
                    self.assertEqual(branch.route_expires_at, 219.0)
                    cache.release_radix_session("s")
                    now = 161.0
                    cache.open_umbp_retention("other", "unused", retry=True)
                    self.assertEqual(end(), "DUPLICATE")
                    self.assertEqual(branch.route_expires_at, 219.0)
                    now = 219.0
                    cache.open_umbp_retention("other", "unused", retry=True)
                    self.assertEqual(end(), "UNKNOWN_INSTANCE")
                    self.assertEqual(
                        [call.args[0] for call in owner.end_context.call_args_list],
                        [(*branch.identity, 2)] * 2,
                    )

    def test_eviction_prefers_unreferenced_full_kv(self):
        referenced = insert(self.cache, [1, 2, 3, 4])
        insert(self.cache, [7, 8, 9])
        register(self.cache, [1, 2, 3, 4], "s1")

        self.cache.evict(EvictParams(num_tokens=3))

        self.assertEqual(match_len(self.cache, [7, 8, 9]), 0)
        self.assertEqual(match_len(self.cache, [1, 2, 3, 4]), 4)
        self.assertEqual(self.full.session_ref(referenced), 1)

    def test_umbp_retention_requires_capability(self):
        from sglang.srt.mem_cache.storage.umbp.retention import UMBPRetentionBranch

        old_store = SimpleNamespace(client=object())
        self.assertIsNone(UMBPRetentionBranch.open(old_store, "adapter"))

    def test_late_duplicate_end_routing_and_collection(self):
        cache = self.cache
        now = 100.0
        clock = SimpleNamespace(monotonic=lambda: now)
        owner = Mock()
        owner.get_lifetime_capabilities.return_value = SimpleNamespace(
            version=1, owner_epoch="e" * 32, max_lease_ms=10000
        )
        store = SimpleNamespace(client=owner)
        binding = SimpleNamespace(ContextRevision=lambda *args: args)
        with (
            patch.dict(sys.modules, {"mori.umbp": binding}),
            patch.object(cache, "_umbp_retention_backend", return_value=(store, store)),
            patch("sglang.srt.mem_cache.storage.umbp.retention.time", clock),
            patch("sglang.srt.mem_cache.unified_radix_cache.time", clock),
        ):
            for close in (False, True):
                with self.subTest(close=close):
                    now = 100.0
                    owner_deadline = None
                    calls = []

                    def replace(context, keys, lease_ms):
                        nonlocal now, owner_deadline
                        calls.append((context, tuple(keys), lease_ms))
                        if len(calls) == 1:
                            return SimpleNamespace(name="UNAVAILABLE")
                        # The original commits at 104. Its replay replies at 105.
                        now = 104.0
                        owner_deadline = now + lease_ms / 1000
                        now = 105.0
                        return SimpleNamespace(name="DUPLICATE")

                    owner.replace_context.side_effect = replace
                    instance = str(close)
                    self.assertEqual(
                        cache.open_umbp_retention("s", instance), "ADMITTED"
                    )
                    branch = cache._umbp_branches["s", instance]
                    completion = branch.submit(
                        cache._umbp_replace_worker, 1, ["k"], 10000
                    )
                    completion.future.result(timeout=5)
                    completion.result()
                    self.assertEqual(completion.receipt["status"], "RETRY_PENDING")
                    branch.retry.result(timeout=5)
                    self.assertEqual(len(calls), 2)
                    self.assertEqual(calls[0], calls[1])
                    cache.release_radix_session("s")
                    now = 111.0

                    def collect():
                        cache.open_umbp_retention("other", "unused", retry=True)

                    collect()  # Can run before any caller polls this receipt.
                    self.assertLess(now, owner_deadline)
                    self.assertEqual(
                        cache.umbp_replace_status("s", instance, 1), "DUPLICATE"
                    )
                    self.assertEqual(branch.route_expires_at, 115.0)
                    if close:
                        owner.end_context.return_value.name = "APPLIED"
                        self.assertEqual(
                            cache.end_umbp_retention("s", instance, 2), "APPLIED"
                        )
                        owner.end_context.assert_called_once_with((*branch.identity, 2))
                        now = 121.0  # The separate End retry window has passed.
                    else:
                        now = 114.0
                        self.assertEqual(owner_deadline, now)
                        collect()
                        self.assertEqual(
                            cache.umbp_replace_status("s", instance, 1), "DUPLICATE"
                        )
                        now = 115.0
                    collect()
                    self.assertEqual(
                        cache.end_umbp_retention("s", instance, 2), "UNKNOWN_INSTANCE"
                    )

    def test_timeout_releases_local_refs_and_leaves_the_owner_lease(self):
        from sglang.srt.managers.io_struct import OpenSessionReqInput
        from sglang.srt.session.session_controller import SessionController

        try:
            from mori.umbp import ContextRevision
        except ImportError:
            self.skipTest("requires native MoRI retention")
        from sglang.srt.mem_cache.storage.umbp.umbp_store import UMBPStore

        env = {k: v for k, v in os.environ.items() if not k.startswith("UMBP_")}
        env.update(
            UMBP_SOFT_RETENTION="1",
            UMBP_DRAM_CAPACITY=str(16 * 65536),
            UMBP_EMBEDDED_DRAM_PAGE_SIZE="65536",
            UMBP_LOOKUP_LEASE_MS="0",
            UMBP_DRAM_HIGH_WM="0.75",
            UMBP_DRAM_LOW_WM="0.5",
        )
        with patch.dict(os.environ, env, clear=True):
            store = UMBPStore(None)
        self.addCleanup(store.close)
        cache = self.cache
        cache.cache_controller = SimpleNamespace(storage_backend=store)
        cache.tree_core.enable_storage = True
        owner = store.client
        self.assertEqual(cache.open_umbp_retention("s", "id"), "ADMITTED")
        controller = SessionController(cache)
        controller.open(
            OpenSessionReqInput(
                session_id="s", capacity_of_str_len=0, timeout=0, umbp_retention_id="id"
            )
        )
        branch = cache._umbp_branches[("s", "id")]
        leaf = insert(cache, [1, 2])
        register(cache, [1, 2], "s", branch.generation)
        self.assertEqual(self.full.session_ref(leaf), 1)
        data = ctypes.create_string_buffer(b"kv")

        def write(key):
            self.assertTrue(owner.put_from_ptr(key, ctypes.addressof(data), len(data)))

        write("parent")
        lease_ms = 1200
        completion = branch.submit(cache._umbp_replace_worker, 1, ["parent"], lease_ms)
        completion.future.result(timeout=5)
        completion.result()
        self.assertEqual(completion.receipt["status"], "APPLIED")
        controller.maybe_reap(time.monotonic(), interval=0)
        self.assertIsNone(controller.get("s"))
        self.assertEqual(self.full.session_ref(leaf), 0)
        self.assertIsNone(branch.end_revision)
        self.assertEqual(
            owner.replace_context(
                ContextRevision(*branch.identity, 1), ["parent"], lease_ms
            ).name,
            "DUPLICATE",
        )

        def pressure(start):
            for i in range(start, start + 40):
                write(f"bg-{i}")
                time.sleep(0.004)

        pressure(0)
        self.assertLess(time.monotonic(), branch.route_expires_at)
        self.assertTrue(owner.exists("parent"))
        time.sleep(max(0, branch.route_expires_at - time.monotonic()) + 0.02)
        pressure(40)
        self.assertFalse(owner.exists("parent"))

    def test_umbp_retention_of_gpu_and_host_prefix(self):
        try:
            from mori.umbp import ContextResult, ContextRevision
        except ImportError:
            self.skipTest("requires a native MoRI build with branch retention")
        from sglang.srt.mem_cache.storage.umbp.umbp_store import UMBPStore

        backend_env = {
            name: value
            for name, value in os.environ.items()
            if not name.startswith("UMBP_")
        }
        backend_env.update(UMBP_SOFT_RETENTION="1", UMBP_DRAM_CAPACITY="67108864")
        with patch.dict(os.environ, backend_env, clear=True):
            store = UMBPStore(None)
        self.addCleanup(store.close)
        client = store.client
        self.assertEqual(client.get_lifetime_capabilities().version, 1)
        cache = self.cache
        cache.tree_core.enable_storage = True
        cache.tree_core.enable_hicache = True
        cache.tree_core.is_write_back = True
        head = insert(cache, [1, 2])
        hash3 = get_hash_str([3], head.hash_value[-1])
        hash4 = get_hash_str([4], hash3)
        inserted = cache.tree_core.insert_host(
            head.id,
            RadixKey(array("q", [3, 4])),
            torch.tensor([21, 22]),
            [hash3, hash4],
        )
        self.assertIsNotNone(inserted.inserted_host_node)
        tokens = array("q", [1, 2, 3, 4])
        hit = cache.match_prefix(MatchPrefixParams(key=RadixKey(tokens)))
        self.assertEqual((hit.device_prefix_len, hit.host_hit_length), (2, 2))
        # The normal L2 load-back has filled the suffix before generation finishes.
        indices = torch.cat(
            (
                head.component_data[ComponentType.FULL].value,
                cache.token_to_kv_pool_allocator.alloc(2),
            )
        )
        cache.cache_controller = SimpleNamespace(storage_backend=store)
        self.assertEqual(cache.open_umbp_retention("branch", "first"), "ADMITTED")
        branch = cache._umbp_branches[("branch", "first")]
        generation = branch.generation
        req = Req(
            rid="turn",
            origin_input_text="",
            origin_input_ids=tokens,
            sampling_params=SamplingParams(max_new_tokens=1),
            session_id="branch",
        )
        pool = cache.req_to_token_pool
        acquire_rows(pool, pool.state, [req])
        pool.write((req.kv.req_pool_idx, slice(0, len(tokens))), indices)
        req.last_node = head.id
        req.lock = cache.lock(head.id)
        req.kv.cache_protected_len = 2
        req.kv.kv_committed_len = len(tokens)
        req.full_untruncated_fill_ids = tokens
        req.session_generation = generation
        req.umbp_retention = ("first", 1, 10000)
        req.finished_reason = FINISH_LENGTH(length=1)
        # Drop the reply after the real owner commits this checkpoint.
        calls = []
        clock = SimpleNamespace(now=time.monotonic())

        def drop_first_reply(context, object_keys, lease_ms):
            calls.append((context, tuple(object_keys), lease_ms))
            reply = client.replace_context(context, object_keys, lease_ms)
            if len(calls) == 1:
                self.assertEqual(reply, ContextResult.APPLIED)
                clock.now += 5  # Standalone gRPC deadline.
                return ContextResult.UNAVAILABLE
            return reply

        with (
            patch(
                "sglang.srt.mem_cache.storage.umbp.retention.time",
                SimpleNamespace(monotonic=lambda: clock.now),
            ),
            patch.object(
                branch, "client", SimpleNamespace(replace_context=drop_first_reply)
            ),
        ):
            cache.checkpoint(req, up_to=len(tokens))
            req.umbp_retention_completion.future.result(timeout=5)
            req.umbp_retention_completion.result()
            branch.retry.result(timeout=5)
        self.assertEqual(
            req.umbp_retention_result, {"status": "RETRY_PENDING", "key_count": 8}
        )
        self.assertEqual(cache.umbp_replace_status("branch", "first", 1), "DUPLICATE")
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0], calls[1])
        cache.unlock(req.lock)
        self.assertFalse(cache.ongoing_backup)

        keys = [
            f"{page}_0_{component}"
            for page in [*head.hash_value, hash3, hash4]
            for component in ("k", "v")
        ]
        self.assertEqual(list(client.batch_exists(keys)), [False] * len(keys))
        first = ContextRevision(*branch.identity, 1)
        second = ContextRevision(*branch.identity, 2)
        self.assertEqual(
            client.replace_context(first, keys, 10000), ContextResult.DUPLICATE
        )
        leaf = cache.match_prefix(
            MatchPrefixParams(key=RadixKey(tokens))
        ).last_device_node
        req.umbp_retention = ("first", 2, 20000)
        get_hashes = cache.tree_core.get_hash_values
        with patch.object(
            cache.tree_core,
            "get_hash_values",
            side_effect=lambda node: [] if node == leaf else get_hashes(node),
        ):
            cache._retain_umbp_prefix(req, leaf, expected_pages=4)
        self.assertEqual(req.umbp_retention_result, {"status": "INCOMPLETE"})
        self.assertEqual(
            client.replace_context(first, keys, 10000), ContextResult.DUPLICATE
        )
        cache._retain_umbp_prefix(req, leaf, expected_pages=4)
        req.umbp_retention_completion.result()
        self.assertEqual(
            req.umbp_retention_result, {"status": "APPLIED", "key_count": 8}
        )
        expiry = branch.route_expires_at
        cache._retain_umbp_prefix(req, leaf, expected_pages=4)
        req.umbp_retention_completion.result()
        self.assertEqual(req.umbp_retention_result["status"], "DUPLICATE")
        self.assertEqual(branch.route_expires_at, expiry)
        req.umbp_retention = ("first", 3, branch.max_lease_ms + 1)
        cache._retain_umbp_prefix(req, leaf, expected_pages=4)
        self.assertEqual(req.umbp_retention_result["status"], "LIMIT")
        self.assertEqual(branch.route_expires_at, expiry)
        self.assertEqual(
            client.replace_context(second, keys, 20000), ContextResult.DUPLICATE
        )
        end = ContextRevision(*branch.identity, 3)
        self.assertEqual(cache.end_umbp_retention("branch", "first", 3), "APPLIED")
        cache.release_radix_session("branch")
        self.assertEqual(client.end_context(end), ContextResult.DUPLICATE)
        self.assertEqual(
            client.replace_context(first, keys, 10000), ContextResult.STALE_REVISION
        )
        self.assertEqual(cache.open_umbp_retention("branch", "second"), "ADMITTED")
        self.assertEqual(cache.end_umbp_retention("branch", "first", 3), "DUPLICATE")
        reopened = cache._umbp_branches[("branch", "second")]
        late = SimpleNamespace(
            umbp_retention=("first", 4, 1000), session_generation=None
        )
        cache.bind_umbp_generation(late, "branch")
        self.assertIsNone(late.session_generation)
        self.assertEqual(late.umbp_retention_result, {"status": "UNKNOWN_INSTANCE"})
        new_generation = reopened.generation
        req.umbp_retention = ("second", 1, 10000)
        cache._retain_umbp_prefix(req, leaf, expected_pages=4)
        self.assertEqual(reopened.highest_revision, 0)
        req.session_generation = new_generation
        cache._retain_umbp_prefix(req, leaf, expected_pages=4)
        req.umbp_retention_completion.result()
        self.assertEqual(
            client.replace_context(ContextRevision(*reopened.identity, 1), keys, 10000),
            ContextResult.DUPLICATE,
        )
        self.assertEqual(cache.end_umbp_retention("branch", "second", 2), "APPLIED")
        self.assertTrue(client.clear())
        self.assertEqual(cache.end_umbp_retention("branch", "second", 2), "STALE_EPOCH")


if __name__ == "__main__":
    unittest.main()
