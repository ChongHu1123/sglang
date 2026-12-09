"""Owner-bound soft retention for completed FULL radix prefixes."""

import time
from dataclasses import dataclass
from typing import Any, TypeGuard
from uuid import uuid4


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
        return "CLOSING" if self.end_status == "UNAVAILABLE" else "ENDED"

    def replace(self, revision: int, keys: list[str], lease_ms: int) -> str:
        from mori.umbp import ContextRevision

        if self.end_revision is not None:
            return self.closed_status
        if lease_ms > self.max_lease_ms:
            return "LIMIT"
        context = ContextRevision(*self.identity, revision)
        started = time.monotonic()
        uncertain = False
        for _ in range(2):
            try:
                status = self.client.replace_context(context, keys, lease_ms).name
            except (RuntimeError, TimeoutError):
                status = "UNAVAILABLE"
            if status != "UNAVAILABLE":
                break
            # Retry this completed leaf on its bound owner, before returning to
            # the scheduler. Never rebuild the snapshot from another generation.
            uncertain = True
            if time.monotonic() - started >= min(30.0, lease_ms / 1000):
                break
        if uncertain or status in ("APPLIED", "DUPLICATE"):
            self.highest_revision = max(self.highest_revision, revision)
        if status == "APPLIED" or uncertain:
            # This deadline keeps an End address; only the owner grants a lease.
            # A failed replacement may have left the previous, longer lease intact.
            self.route_expires_at = max(
                self.route_expires_at, time.monotonic() + lease_ms / 1000
            )
        return status

    def end(self, revision: int) -> str:
        from mori.umbp import ContextRevision

        if self.end_revision is not None and self.end_revision != revision:
            return "CONFLICT"
        if revision <= self.highest_revision:
            return "STALE_REVISION"
        try:
            status = self.client.end_context(
                ContextRevision(*self.identity, revision)
            ).name
        except RuntimeError:
            status = "UNAVAILABLE"
        if status in ("APPLIED", "DUPLICATE", "ENDED", "STALE_EPOCH", "UNAVAILABLE"):
            if self.end_revision is None:
                self.route_expires_at = time.monotonic() + self.max_lease_ms / 1000
            self.end_revision = revision
            if status != "UNAVAILABLE" or self.end_status is None:
                self.end_status = status
        return status
