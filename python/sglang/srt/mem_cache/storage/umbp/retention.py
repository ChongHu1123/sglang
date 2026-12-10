"""Owner-bound soft retention for completed FULL radix prefixes."""

import logging
import time
from concurrent.futures import Future
from dataclasses import dataclass, field
from queue import Empty, SimpleQueue
from threading import BoundedSemaphore, Event, Lock, Thread
from typing import Any, Callable, TypeGuard
from uuid import uuid4

logger = logging.getLogger(__name__)
MAX_BRANCHES = 1024


class ReplaceWorker:
    """A bounded FIFO for one scheduler's owner calls, including the running call."""

    def __init__(self, capacity: int = MAX_BRANCHES):
        self.slots = BoundedSemaphore(capacity)
        # A completed RPC may still be holding a terminal response. Keep that
        # capacity charged until the scheduler delivers or abandons the receipt.
        self.responses = BoundedSemaphore(capacity)
        self.queue = SimpleQueue()
        self.thread = None
        self.closed = False
        self.lock = Lock()

    def submit(self, future: Future, fn, *args) -> bool:
        with self.lock:
            if self.closed:
                return False
            if self.thread is None:
                try:
                    thread = Thread(target=self._run, name="umbp-replace", daemon=True)
                    thread.start()
                except RuntimeError:
                    return False
                self.thread = thread
            if not self.slots.acquire(blocking=False):
                return False
            try:
                self.queue.put((future, fn, args))
            except BaseException:
                self.slots.release()
                raise
            return True

    def _run(self):
        while (item := self.queue.get()) is not None:
            future, fn, args = item
            if future.set_running_or_notify_cancel():
                try:
                    value = fn(*args)
                except Exception as exc:
                    self.slots.release()
                    future.set_exception(exc)
                else:
                    self.slots.release()
                    future.set_result(value)
            else:
                self.slots.release()
            # Do not keep the last owner's snapshot alive while the lane is idle.
            del item, future, fn, args

    def close(self):
        with self.lock:
            if self.closed:
                return
            self.closed = True
            while True:
                try:
                    future, _, _ = self.queue.get_nowait()
                except Empty:
                    break
                future.cancel()
                self.slots.release()
            self.queue.put(None)


# A replay must never queue behind a stalled owner. Only the initial calls queue.
_retry_worker = ReplaceWorker(capacity=1)


def _replace(client, context, keys, lease_ms) -> str:
    try:
        return client.replace_context(context, keys, lease_ms).name
    except (RuntimeError, TimeoutError):
        return "UNAVAILABLE"


def _submit_retry(client, context, keys, lease_ms, deadline) -> Future | None:
    if time.monotonic() >= deadline:
        return None

    def run():
        if time.monotonic() >= deadline:
            return "UNAVAILABLE", 0.0
        try:
            status = _replace(client, context, list(keys), lease_ms)
        except Exception:
            logger.exception("UMBP background Replace failed")
            status = "UNAVAILABLE"
        # A duplicate can acknowledge an original Replace that committed late.
        until = (
            time.monotonic() + lease_ms / 1000
            if status in ("APPLIED", "DUPLICATE", "UNAVAILABLE")
            else 0.0
        )
        return status, until

    future = Future()
    return future if _retry_worker.submit(future, run) else None


@dataclass
class ReplaceCompletion:
    future: Future
    receipt: dict
    cancelled: Event
    release_response: Callable[[], None] | None

    def _release(self):
        if self.release_response is not None:
            self.release_response()
            self.release_response = None

    def done(self) -> bool:
        return self.future.done()

    def result(self) -> None:
        try:
            self.receipt["status"] = (
                "UNAVAILABLE" if self.future.cancelled() else self.future.result()
            )
        finally:
            self._release()

    def cancel(self) -> bool:
        # A queued item keeps its capacity until the worker discards it.
        # An issued RPC still orders End after the response is abandoned.
        self.cancelled.set()
        if self.release_response is not None:
            release, self.release_response = self.release_response, None
            self.future.add_done_callback(lambda _: release())
        return not self.future.running()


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
    max_keys: int | None = None
    max_bytes: int | None = None
    # The scheduler owns admission and fencing. The worker publishes only
    # the owner's result and replay address under the lock, after the RPC.
    _pending: dict[Future, int] = field(default_factory=dict, init=False)
    _lock: Any = field(default_factory=Lock, init=False)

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
            max_keys=getattr(caps, "max_keys", None),
            max_bytes=getattr(caps, "max_bytes", None),
        )

    @property
    def closed_status(self) -> str:
        return "CLOSING" if self.end_status in ("BUSY", "UNAVAILABLE") else "ENDED"

    def poll_retry(self) -> str:
        with self._lock:
            return self._poll_retry()

    def _poll_retry(self) -> str:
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
        self._prune()
        if revision in self._pending.values():
            return "REPLACE_PENDING"
        with self._lock:
            if self.retry is None or revision != self.retry_revision:
                return "NO_RETRY"
            return self._poll_retry()

    def _prune(self):
        self._pending = {f: rev for f, rev in self._pending.items() if not f.done()}

    def replace_in_flight(self) -> bool:
        self._prune()
        return bool(self._pending) or self.poll_retry() == "RETRY_PENDING"

    def submit(
        self, worker: ReplaceWorker, revision: int, keys: list[str], lease_ms: int
    ) -> str | ReplaceCompletion:
        from mori.umbp import ContextRevision

        if self.end_revision is not None:
            return self.closed_status
        if worker.closed:
            return "UNAVAILABLE"
        if self.poll_retry() == "RETRY_PENDING":
            return "BUSY"
        if (
            lease_ms > self.max_lease_ms
            or (self.max_keys is not None and len(keys) > self.max_keys)
            or (
                self.max_bytes is not None
                and sum(len(key.encode("utf-8")) for key in keys) > self.max_bytes
            )
        ):
            return "LIMIT"
        self._prune()
        context = ContextRevision(*self.identity, revision)
        snapshot = tuple(keys)
        cancelled = Event()
        future = Future()
        completion = ReplaceCompletion(
            future,
            {"status": "UNAVAILABLE", "key_count": len(snapshot)},
            cancelled,
            worker.responses.release,
        )
        if not worker.responses.acquire(blocking=False):
            return "BUSY"
        submitted = False
        try:
            # Register the End fence before the worker can send the RPC.
            self._pending[future] = revision
            submitted = worker.submit(
                future,
                self._replace_admitted,
                self.client,
                context,
                revision,
                snapshot,
                lease_ms,
                worker,
                cancelled,
            )
        finally:
            if not submitted:
                self._pending.pop(future, None)
                worker.responses.release()
        if not submitted:
            return "UNAVAILABLE" if worker.closed else "BUSY"
        return completion

    def _replace_admitted(
        self, client, context, revision, keys, lease_ms, worker, cancelled
    ) -> str:
        if worker.closed or cancelled.is_set():
            return "UNAVAILABLE"
        if self.poll_retry() == "RETRY_PENDING":
            return "BUSY"
        # Waiting behind another checkpoint does not spend this RPC's replay window.
        deadline = time.monotonic() + min(30.0, lease_ms / 1000)
        try:
            status = _replace(client, context, list(keys), lease_ms)
        except Exception:
            logger.exception("UMBP initial Replace failed")
            status = "UNAVAILABLE"
        with self._lock:
            if status in ("APPLIED", "DUPLICATE", "UNAVAILABLE"):
                self.highest_revision = max(self.highest_revision, revision)
            if status in ("APPLIED", "UNAVAILABLE"):
                self.route_expires_at = max(
                    self.route_expires_at, time.monotonic() + lease_ms / 1000
                )
            if status == "UNAVAILABLE":
                self.retry_revision = revision
                self.retry = None
                with worker.lock:
                    if not worker.closed and not cancelled.is_set():
                        self.retry = _submit_retry(
                            client,
                            context,
                            keys,
                            lease_ms,
                            deadline,
                        )
                if self.retry is not None:
                    return "RETRY_PENDING"
        return status

    def end(self, revision: int) -> str:
        from mori.umbp import ContextRevision

        self._prune()
        with self._lock:
            if self.end_revision is not None and self.end_revision != revision:
                return "CONFLICT"
            if (
                revision <= max(self._pending.values(), default=0)
                or revision <= self.highest_revision
            ):
                return "STALE_REVISION"
            if self._pending or self._poll_retry() == "RETRY_PENDING":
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
