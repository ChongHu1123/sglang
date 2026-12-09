"""Owner-bound soft retention for completed FULL radix prefixes."""

import logging
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from threading import BoundedSemaphore
from typing import Any, TypeGuard
from uuid import uuid4

# The supported process has one scheduler. Do not queue behind a stalled owner.
_retry_worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="umbp-replace")
_retry_slot = BoundedSemaphore()
logger = logging.getLogger(__name__)


def _replace(client, context, keys, lease_ms) -> str:
    try:
        return client.replace_context(context, keys, lease_ms).name
    except (RuntimeError, TimeoutError):
        return "UNAVAILABLE"


def _submit_retry(client, context, keys, lease_ms, deadline) -> Future | None:
    if time.monotonic() >= deadline or not _retry_slot.acquire(blocking=False):
        return None
    snapshot = tuple(keys)

    def run():
        try:
            if time.monotonic() >= deadline:
                return "UNAVAILABLE", 0.0
            try:
                status = _replace(client, context, list(snapshot), lease_ms)
            except Exception:
                # A transport or binding failure after dispatch may have committed.
                logger.exception("UMBP background Replace failed")
                status = "UNAVAILABLE"
            # A duplicate can acknowledge an original Replace that committed
            # after its caller timed out. Keep its End address for a full lease.
            # Only the scheduler thread updates the branch from this receipt.
            until = (
                time.monotonic() + lease_ms / 1000
                if status in ("APPLIED", "DUPLICATE", "UNAVAILABLE")
                else 0.0
            )
            return status, until
        finally:
            _retry_slot.release()

    try:
        return _retry_worker.submit(run)
    except RuntimeError:
        _retry_slot.release()
        return None


def supports_retention_control() -> bool:
    from sglang.srt.environ import envs
    from sglang.srt.runtime_context import get_disagg, get_parallel, get_serving

    parallel = get_parallel()
    return (
        (parallel.dp_size, parallel.tp_size, parallel.pp_size, parallel.attn_cp_size)
        == (1, 1, 1, 1)
        and not envs.SGLANG_RUST_SERVER.get()
        and get_serving().tokenizer_worker_num == 1
        and get_disagg().disaggregation_mode == "null"
    )


def valid_instance(instance: object) -> TypeGuard[str]:
    return isinstance(instance, str) and 0 < len(instance) <= 256


def valid_revision(revision: object) -> TypeGuard[int]:
    return type(revision) is int and 0 < revision < 2**64


@dataclass
class UMBPRetentionBranch:
    store: Any
    client: Any
    identity: tuple[str, str, str]
    max_lease_ms: int
    generation: int | None = None
    highest_revision: int = 0
    end_revision: int | None = None
    end_status: str | None = None
    route_expires_at: float = 0
    retry_revision: int | None = None
    retry: Future | None = None

    @classmethod
    def open(cls, store, adapter_epoch: str):
        client = store.client
        if not all(
            callable(getattr(client, method, None))
            for method in (
                "get_lifetime_capabilities",
                "replace_context",
                "end_context",
            )
        ):
            return None
        caps = client.get_lifetime_capabilities()
        if caps.version != 1:
            return None
        return cls(
            store,
            client,
            (caps.owner_epoch, adapter_epoch, uuid4().hex),
            caps.max_lease_ms,
        )

    @property
    def closed_status(self) -> str:
        return "CLOSING" if self.end_status in ("BUSY", "UNAVAILABLE") else "ENDED"

    def poll_retry(self) -> str:
        if self.retry is None:
            return "NO_RETRY"
        if self.retry.cancelled():
            return "UNAVAILABLE"
        if not self.retry.done():
            return "RETRY_PENDING"
        status, until = self.retry.result()
        self.route_expires_at = max(self.route_expires_at, until)
        return status

    def retry_status(self, revision: int) -> str:
        if self.retry is None or revision != self.retry_revision:
            return "NO_RETRY"
        return self.poll_retry()

    def replace(self, revision: int, keys: list[str], lease_ms: int) -> str:
        from mori.umbp import ContextRevision

        if self.end_revision is not None:
            return self.closed_status
        if self.poll_retry() == "RETRY_PENDING":
            return "BUSY"
        if lease_ms > self.max_lease_ms:
            return "LIMIT"
        context = ContextRevision(*self.identity, revision)
        started = time.monotonic()
        status = _replace(self.client, context, keys, lease_ms)
        if status in ("APPLIED", "DUPLICATE", "UNAVAILABLE"):
            self.highest_revision = max(self.highest_revision, revision)
        if status in ("APPLIED", "UNAVAILABLE"):
            # This deadline keeps an End address; only the owner grants a lease.
            # A failed replacement may have left the previous, longer lease intact.
            self.route_expires_at = max(
                self.route_expires_at, time.monotonic() + lease_ms / 1000
            )
        if status == "UNAVAILABLE":
            self.retry_revision = revision
            self.retry = _submit_retry(
                self.client,
                context,
                keys,
                lease_ms,
                started + min(30.0, lease_ms / 1000),
            )
            if self.retry is not None:
                return "RETRY_PENDING"
        return status

    def end(self, revision: int) -> str:
        from mori.umbp import ContextRevision

        if self.end_revision is not None and self.end_revision != revision:
            return "CONFLICT"
        if revision <= self.highest_revision:
            return "STALE_REVISION"
        if self.poll_retry() == "RETRY_PENDING":
            # Fence later turns immediately. The orchestrator retries this End
            # after the earlier Replace has left the original owner's client.
            if self.end_revision is None:
                self.route_expires_at = time.monotonic() + self.max_lease_ms / 1000
            self.end_revision = revision
            self.end_status = "BUSY"
            return "BUSY"
        try:
            status = self.client.end_context(
                ContextRevision(*self.identity, revision)
            ).name
        except RuntimeError:
            status = "UNAVAILABLE"
        if status in ("APPLIED", "DUPLICATE", "ENDED", "STALE_EPOCH", "UNAVAILABLE"):
            # BUSY only fenced the revision locally. Start the confirmation
            # window when the first owner-facing End returns.
            if self.end_status in (None, "BUSY"):
                self.route_expires_at = time.monotonic() + self.max_lease_ms / 1000
            self.end_revision = revision
            if status != "UNAVAILABLE" or self.end_status in (None, "BUSY"):
                self.end_status = status
        return status
