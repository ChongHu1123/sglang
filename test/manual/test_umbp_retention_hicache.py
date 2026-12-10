"""Single-GPU ROCm model-server smoke test for UMBP branch retention."""

import json
import os
import random
import time
import uuid

import requests
from prometheus_client.parser import text_string_to_metric_families

from sglang.test.test_utils import (
    DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
    find_available_port,
    popen_launch_server,
    terminate_and_kill_process_tree,
)

PAGE = 64
GPU_CAPACITY = 4096
PREFIX_LEN = 4 * PAGE
FILLER_LEN = 8 * PAGE


def _until(probe, message):
    deadline = time.monotonic() + 60
    while True:
        result = probe()
        if result:
            return result
        assert time.monotonic() < deadline, message
        time.sleep(0.05)


def test_umbp_retention_after_hicache_load_back(tmp_path, monkeypatch):
    for name in tuple(os.environ):
        if name.startswith("UMBP_"):
            monkeypatch.delenv(name)
    base_url = f"http://127.0.0.1:{find_available_port(23337)}"
    model = os.getenv("SGLANG_UMBP_TEST_MODEL", "Qwen/Qwen3-0.6B")
    log_path = tmp_path / "server.log"
    with log_path.open("w") as log:
        process = popen_launch_server(
            model,
            base_url,
            timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
            other_args=[
                "--tp-size",
                "1",
                "--page-size",
                str(PAGE),
                "--max-total-tokens",
                str(GPU_CAPACITY),
                "--context-length",
                "2048",
                "--max-running-requests",
                "1",
                "--chunked-prefill-size",
                "2048",
                "--disable-decode-cuda-graph",
                "--disable-prefill-cuda-graph",
                "--attention-backend",
                "triton",
                "--enable-session-radix-cache",
                "--enable-hierarchical-cache",
                "--hicache-ratio",
                "8",
                "--hicache-write-policy",
                "write_through",
                "--hicache-io-backend",
                "direct",
                "--hicache-mem-layout",
                "page_first_direct",
                "--hicache-storage-backend",
                "mori",
                "--hicache-storage-backend-extra-config",
                json.dumps({"dram_capacity_bytes": 4 << 30, "ssd_enabled": False}),
                "--enable-cache-report",
                "--enable-metrics",
            ],
            env={"UMBP_SOFT_RETENTION": "1", "SGLANG_HICACHE_HOST_HUGEPAGE": "0"},
            return_stdout_stderr=(log, log),
        )
        try:
            _exercise(base_url, log_path)
        finally:
            terminate_and_kill_process_tree(process, wait_timeout=60)


def _exercise(base_url, log_path):
    rng = random.Random(1164)
    prefix = [rng.randrange(1000, 30000) for _ in range(PREFIX_LEN)]
    target = prefix + [rng.randrange(1000, 30000) for _ in range(12 * PAGE + 1)]

    def post(path, *, expected_status=200, **payload):
        response = requests.post(f"{base_url}{path}", json=payload, timeout=120)
        assert response.status_code == expected_status, (
            path,
            response.status_code,
            response.text,
        )
        return response

    def generate(tokens, **payload):
        return post(
            "/generate",
            input_ids=tokens,
            sampling_params={"temperature": 0, "max_new_tokens": 1, "ignore_eos": True},
            **payload,
        ).json()["meta_info"]

    def metrics():
        response = requests.get(f"{base_url}/metrics", timeout=10)
        response.raise_for_status()
        names = (
            "sglang:hicache_backup_tokens_total",
            "sglang:hicache_backup_bytes_total",
            "sglang:load_back_tokens_total",
            "sglang:backuped_tokens_total",
            "sglang:hicache_backup_storage_duration_seconds_count",
            "sglang:prefetched_tokens_total",
        )
        return {
            name: sum(
                sample.value
                for family in text_string_to_metric_families(response.text)
                for sample in family.samples
                if sample.name == name
            )
            for name in names
        }

    before_warm = metrics()
    assert generate(target)["cached_tokens"] == 0
    backup_metric = "sglang:backuped_tokens_total"
    expected = before_warm[backup_metric] + len(target) - 1
    _until(lambda: metrics()[backup_metric] >= expected, "target never backed up to L3")
    # Keep the target's shared head hot while distinct suffixes evict its tail.
    # Wait for every filler backup so the measured replay starts with no writes pending.
    for index in range(GPU_CAPACITY // FILLER_LEN + 2):
        filler = [30001 + index] + [
            rng.randrange(1000, 30000) for _ in range(FILLER_LEN)
        ]
        generate(prefix + filler)
        expected += FILLER_LEN
        _until(
            lambda minimum=expected: metrics()[backup_metric] >= minimum,
            f"filler {index} never backed up to L3",
        )

    session = uuid.uuid4().hex
    instance = uuid.uuid4().hex
    assert post(
        "/open_session",
        session_id=session,
        capacity_of_str_len=0,
        streaming=False,
        umbp_retention_id=instance,
    ).json() == {"session_id": session, "dispatched": True, "status": "ADMITTED"}

    for prompts, n in (([target, list(reversed(target))], 1), (target, 2)):
        response = post(
            "/generate",
            expected_status=400,
            input_ids=prompts,
            session_id=session,
            sampling_params={"n": n, "max_new_tokens": PAGE + 1, "temperature": 0.8},
            session_params={
                "umbp_retention_id": instance,
                "umbp_retention_revision": 1,
                "umbp_retention_lease_ms": 60_000,
            },
        )
        assert "one prompt and one sample" in response.text

    before = metrics()
    for name in (
        "sglang:hicache_backup_tokens_total",
        "sglang:hicache_backup_bytes_total",
        "sglang:hicache_backup_storage_duration_seconds_count",
    ):
        assert before[name] > before_warm[name], before
    hot = generate(
        target,
        session_id=session,
        session_params={
            "umbp_retention_id": instance,
            "umbp_retention_revision": 1,
            "umbp_retention_lease_ms": 60_000,
        },
    )
    hits = hot["cached_tokens_details"]
    assert hits["device"] == PREFIX_LEN, hits
    assert hits["host"] == len(target) - 1 - PREFIX_LEN, hits
    assert hits.get("storage", 0) == 0, hits
    key_count = 2 * ((len(target) - 1) // PAGE)
    assert hot["umbp_retention"] == {"status": "APPLIED", "key_count": key_count}, hot
    assert (
        post(
            "/umbp_retention_status",
            expected_status=404,
            session_id=session,
            umbp_retention_id=instance,
            umbp_retention_revision=1,
        ).json()["status"]
        == "NO_RETRY"
    )
    replace_ack = (
        f"UMBP ReplaceContext session={session} revision=1 "
        f"keys={key_count} status=APPLIED"
    )
    _until(
        lambda: replace_ack in log_path.read_text(encoding="utf-8"),
        "MoRI did not acknowledge the complete snapshot",
    )

    def close(identity, revision, code=200):
        receipt = post(
            "/close_session",
            expected_status=code,
            session_id=session,
            umbp_retention_id=identity,
            umbp_retention_revision=revision,
        ).json()
        assert receipt["dispatched"] and receipt["session_id"] == session
        return receipt["status"]

    repeated = generate(
        target,
        session_id=session,
        session_params={
            "umbp_retention_id": instance,
            "umbp_retention_revision": 1,
            "umbp_retention_lease_ms": 60_000,
        },
    )
    assert repeated["umbp_retention"] == {"status": "DUPLICATE", "key_count": key_count}
    assert close(instance, 0, 400) == "INVALID"
    assert close(instance, 1, 409) == "STALE_REVISION"
    assert close(instance, 2) == "APPLIED"
    assert close(instance, 2) == "DUPLICATE"
    next_instance = uuid.uuid4().hex
    opening = dict(
        session_id=session, umbp_retention_id=next_instance, capacity_of_str_len=0
    )
    assert post("/open_session", **opening).json()["status"] == "ADMITTED"
    assert post("/open_session", **opening).json()["status"] == "ADMITTED"
    assert close(instance, 2) == "DUPLICATE"
    assert close(next_instance, 1) == "APPLIED"
    _until(
        lambda: (
            f"UMBP EndContext session={session} revision=2 status=APPLIED"
            in log_path.read_text(encoding="utf-8")
        ),
        "MoRI did not acknowledge the independent close",
    )
    # The flush waits for HiCache transfers. Metrics remain cumulative.
    post("/flush_cache?timeout=30")
    after = metrics()
    deltas = {name: after[name] - count for name, count in before.items()}
    assert deltas.pop("sglang:load_back_tokens_total") == hits["host"], deltas
    assert all(delta == 0 for delta in deltas.values()), deltas
    print(
        f"{hits=} {deltas=} Replace=APPLIED retry=DUPLICATE End=APPLIED retry=DUPLICATE"
    )

    # A successful short turn has a complete, empty FULL snapshot.
    empty_instance = uuid.uuid4().hex
    empty_open = {**opening, "umbp_retention_id": empty_instance}
    assert post("/open_session", **empty_open).json()["status"] == "ADMITTED"
    empty = generate(
        [101, 102],
        session_id=session,
        session_params={
            "umbp_retention_id": empty_instance,
            "umbp_retention_revision": 1,
            "umbp_retention_lease_ms": 1000,
        },
    )
    assert empty["umbp_retention"] == {"status": "APPLIED", "key_count": 0}, empty
    late = generate(
        [101, 102],
        session_id=session,
        session_params={
            "umbp_retention_id": instance,
            "umbp_retention_revision": 3,
            "umbp_retention_lease_ms": 1000,
        },
    )
    assert late["umbp_retention"]["status"] == "UNKNOWN_INSTANCE", late
    # Decode crosses a FULL boundary. Retire must attach the owner acknowledgement
    # before the final stream frame leaves the scheduler.
    streamed = post(
        "/generate",
        input_ids=list(range(101, 101 + PAGE - 2)),
        session_id=session,
        stream=True,
        sampling_params={"temperature": 0, "max_new_tokens": 4, "ignore_eos": True},
        session_params={
            "umbp_retention_id": empty_instance,
            "umbp_retention_revision": 2,
            "umbp_retention_lease_ms": 1000,
        },
    )
    chunks = [
        json.loads(line.removeprefix("data: "))["meta_info"]
        for line in streamed.iter_lines(decode_unicode=True)
        if line.startswith("data: ") and line != "data: [DONE]"
    ]
    assert chunks and chunks[-1]["umbp_retention"] == {
        "status": "APPLIED",
        "key_count": 2,
    }
    assert all("umbp_retention" not in chunk for chunk in chunks[:-1])
    assert close(empty_instance, 3) == "APPLIED"

    post(
        "/generate",
        expected_status=400,
        input_ids=[101, 102],
        session_id=session,
        sampling_params={"max_new_tokens": 1},
        session_params={
            "umbp_retention_id": ["malformed"],
            "umbp_retention_revision": 1,
            "umbp_retention_lease_ms": 1000,
        },
    )
    plain = uuid.uuid4().hex
    assert "umbp_retention" not in generate([101, 102], session_id=plain)
    assert post("/close_session", session_id=plain).content == b""
