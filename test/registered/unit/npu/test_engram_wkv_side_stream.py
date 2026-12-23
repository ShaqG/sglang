"""CPU stream-ordering tests for the Engram WKV side stream."""

import contextlib
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.environ import envs
from sglang.srt.hardware_backend.npu.modules import engram_offload
from sglang.srt.layers import engram as engram_mod
from sglang.srt.layers.engram import Engram
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

_HEAD_DIM = 16
_HASH_COLS = 4
_EMBEDDINGS = 8
_HASH_SHAPE = (2, _HASH_COLS)


class _Event:
    def __init__(self, label, tail):
        self.label = label
        self.tail = tail


class _Stream:
    def __init__(self, npu, name):
        self.npu = npu
        self.name = name
        self.tail = f"{name}:start"

    def wait_event(self, event):
        self.npu.submit(self, f"wait-event:{event.label}", deps=[event.tail])

    def wait_stream(self, other):
        self.npu.submit(self, f"wait-stream:{other.name}", deps=[other.tail])

    def record_event(self):
        return self.npu.record_event(self)


class _FakeNpu:
    """Track stream ops as a dependency DAG without a real device."""

    def __init__(self):
        self.main = _Stream(self, "main")
        self.main.tail = "main:start"
        self.current = self.main
        self.created = []
        self.ops = []  # (stream_name, op, deps)
        self.records = []  # (tensor_name, stream_name)
        self._counter = 0

    def Stream(self, device=None):
        stream = _Stream(self, f"side-{len(self.created)}")
        self.created.append(stream)
        return stream

    def current_stream(self, device=None):
        return self.current

    @contextlib.contextmanager
    def stream(self, stream):
        previous, self.current = self.current, stream
        try:
            yield
        finally:
            self.current = previous

    def record_event(self, stream):
        self._counter += 1
        return _Event(f"event-{self._counter}", stream.tail)

    def submit(self, stream, op, deps=()):
        self._counter += 1
        label = f"op-{self._counter}:{op}"
        for dep in deps:
            self.ops.append((stream.name, op, dep))
        stream.tail = label
        return label


class _FakeTensor:
    """Duck-typed tensor for the fields the side-stream path touches."""

    def __init__(self, npu, name, shape=()):
        self.npu = npu
        self.name = name
        self.device = "npu:0"
        self.shape = shape

    def record_stream(self, stream):
        self.npu.records.append((self.name, stream.name))

    def flatten(self, *args):
        return self


class _StreamPatches(contextlib.ExitStack):
    def __init__(self, npu):
        super().__init__()
        self.enter_context(patch.object(engram_mod.torch, "npu", npu, create=True))
        self.enter_context(patch.object(engram_mod, "is_npu", return_value=True))
        self.enter_context(
            patch.object(
                engram_mod,
                "current_device_stream",
                side_effect=lambda device: npu.main,
            )
        )
        self.enter_context(
            patch.object(engram_mod, "is_device_stream_capturing", return_value=False)
        )


def _make_engram(npu):
    """An Engram layer with a fake embedding backend and projection."""
    engram = Engram.__new__(Engram)
    streams = SimpleNamespace(gather=None, compute=None)

    def prefetch_stream():
        if streams.gather is None:
            streams.gather = npu.Stream()
        return streams.gather

    def compute_stream():
        if streams.compute is None:
            streams.compute = npu.Stream()
        return streams.compute

    engram.embed = SimpleNamespace(
        pending_prefetch=lambda: engram.embed._pending,
        prefetch_stream=prefetch_stream,
        compute_stream=compute_stream,
        record_prefetch_for_stream=lambda stream: npu.records.append(
            ("gather", stream.name)
        ),
        staged_by_scheduler=False,
    )
    engram.embed._pending = None
    engram._kv_pending = None
    engram.project_wkv = lambda emb: _FakeTensor(npu, "kv", shape=emb.shape)
    return engram


class TestEngramWkvSideStream(CustomTestCase):
    def test_deferred_wkv_waits_for_gather_and_joins_before_forward(self):
        npu = _FakeNpu()
        engram = _make_engram(npu)
        gather_event = npu.record_event(npu.main)
        engram.embed._pending = (
            _FakeTensor(npu, "gather", _HASH_SHAPE),
            gather_event,
            _HASH_SHAPE,
        )
        with _StreamPatches(npu):
            with envs.SGLANG_NPU_ENGRAM_WKV_SIDE_STREAM.override(True):
                self.assertTrue(engram.prefetch_wkv())

        # The projection runs on one new compute stream behind the recorded
        # gather event, and the gather output is recorded for that stream.
        self.assertEqual(len(npu.created), 1)
        compute = npu.created[0]
        self.assertIn(("side-0", "wait-event:event-1", gather_event.tail), npu.ops)
        self.assertIn(("gather", compute.name), npu.records)
        kv, kv_event, shape = engram._kv_pending
        self.assertEqual(shape, _HASH_SHAPE)
        self.assertEqual(kv_event.tail, compute.tail)
        self.assertNotEqual(kv_event.tail, "side-0:start")

        # forward joins the main stream to the WKV event before consuming it.
        kv = engram.take_prefetched_kv(_HASH_SHAPE)
        self.assertEqual(kv.shape, _HASH_SHAPE)
        self.assertIn(("kv", "wait-event:event-2", kv_event.tail), npu.ops)
        self.assertIn(("kv", npu.main.name), npu.records)
        self.assertIsNone(engram._kv_pending)

    def test_shared_stream_puts_wkv_behind_the_gather_stream(self):
        npu = _FakeNpu()
        engram = _make_engram(npu)
        engram.embed._pending = (
            _FakeTensor(npu, "gather", _HASH_SHAPE),
            None,
            _HASH_SHAPE,
        )
        with _StreamPatches(npu):
            with (
                envs.SGLANG_NPU_ENGRAM_WKV_SIDE_STREAM.override(True),
                envs.SGLANG_NPU_ENGRAM_WKV_SHARE_GATHER_STREAM.override(True),
            ):
                self.assertTrue(engram.prefetch_wkv())

        # Shared mode reuses the gather stream and serializes behind main.
        self.assertEqual(len(npu.created), 1)
        self.assertEqual(npu.created[0].name, "side-0")
        self.assertIn(("side-0", "wait-stream:main", "main:start"), npu.ops)
        self.assertIn(("gather", "side-0"), npu.records)
        kv, kv_event, _ = engram._kv_pending
        self.assertEqual(kv_event.tail, npu.created[0].tail)

    def test_missing_prefetch_keeps_the_projection_inline(self):
        npu = _FakeNpu()
        engram = _make_engram(npu)
        with _StreamPatches(npu):
            with envs.SGLANG_NPU_ENGRAM_WKV_SIDE_STREAM.override(True):
                self.assertFalse(engram.prefetch_wkv())
        self.assertEqual(npu.created, [])
        self.assertIsNone(engram._kv_pending)

    def test_staged_rows_disable_deferred_wkv(self):
        npu = _FakeNpu()
        engram = _make_engram(npu)
        engram.embed._pending = (
            _FakeTensor(npu, "gather", _HASH_SHAPE),
            None,
            _HASH_SHAPE,
        )
        forward_batch = SimpleNamespace(engram_staged_rows=object())
        with _StreamPatches(npu):
            with envs.SGLANG_NPU_ENGRAM_WKV_SIDE_STREAM.override(True):
                self.assertFalse(engram.prefetch_wkv(forward_batch))
        self.assertIsNone(engram._kv_pending)

    def test_take_prefetched_kv_consumes_a_shape_mismatch(self):
        npu = _FakeNpu()
        engram = _make_engram(npu)
        engram.embed._pending = (
            _FakeTensor(npu, "gather", _HASH_SHAPE),
            None,
            _HASH_SHAPE,
        )
        with _StreamPatches(npu):
            with envs.SGLANG_NPU_ENGRAM_WKV_SIDE_STREAM.override(True):
                self.assertTrue(engram.prefetch_wkv())
        self.assertIsNone(engram.take_prefetched_kv((3, _HASH_COLS)))
        # A rejected pending value is consumed so a later matching forward is
        # inline and cannot silently reuse stale rows.
        self.assertIsNone(engram._kv_pending)

    def test_side_stream_wkv_is_disabled_by_default(self):
        npu = _FakeNpu()
        engram = _make_engram(npu)
        engram.embed._pending = (
            _FakeTensor(npu, "gather", _HASH_SHAPE),
            None,
            _HASH_SHAPE,
        )
        with _StreamPatches(npu):
            self.assertFalse(engram.prefetch_wkv())
        self.assertEqual(npu.created, [])
        self.assertIsNone(engram._kv_pending)


class TestOffloadWkvStreamHandles(CustomTestCase):
    def _manager(self):
        table = engram_offload.EngramOffloadTable(
            num_embeddings=_EMBEDDINGS,
            pool_weight=torch.zeros(_EMBEDDINGS, _HEAD_DIM, dtype=torch.uint8),
            rows=_EMBEDDINGS,
            block_offset=0,
            entry_bytes=_HEAD_DIM,
        )
        return engram_offload.EngramOffloadManager(
            SimpleNamespace(entry_gather=lambda *args: 0),
            1,
            0,
            128,
            [table],
            [0],
            aicpu=False,
        )

    def test_manager_exposes_two_reusable_streams(self):
        npu = _FakeNpu()
        manager = self._manager()
        with patch.object(engram_offload.torch, "npu", npu, create=True):
            gather = manager.prefetch_stream()
            compute = manager.compute_stream()
            self.assertIsNot(gather, compute)
            self.assertIs(manager.prefetch_stream(), gather)
            self.assertIs(manager.compute_stream(), compute)
        self.assertEqual([stream.name for stream in npu.created], ["side-0", "side-1"])

    def test_prefetch_records_pending_rows_and_gather_joins_the_event(self):
        npu = _FakeNpu()
        manager = self._manager()
        backend = engram_offload.NpuEngramOffloadBackend.__new__(
            engram_offload.NpuEngramOffloadBackend
        )
        backend._manager = manager
        backend._table = manager.table(0)
        backend._dim = _HEAD_DIM
        backend._finalized = True
        backend._mapped_bases = None
        backend._pending = None
        backend._code_dtype = torch.float8_e4m3fn
        backend._scale = torch.zeros(_EMBEDDINGS, 1, dtype=torch.uint8)
        backend._buffers = engram_offload._OffloadForwardBuffers(
            64, _HEAD_DIM, torch.device("cpu")
        )
        ids = torch.zeros((2, _HASH_COLS), dtype=torch.int64)
        out = _FakeTensor(npu, "gather", tuple(ids.shape))
        with (
            patch.object(engram_offload.torch, "npu", npu, create=True),
            patch.object(
                engram_offload, "is_device_stream_capturing", return_value=False
            ),
            patch.object(backend, "_gather_now", return_value=out),
        ):
            self.assertTrue(backend.prefetch(ids))
            rows, event, shape = backend.pending_prefetch()
            self.assertIs(rows, out)
            self.assertEqual(shape, tuple(ids.shape))
            self.assertEqual(event.tail, npu.created[0].tail)

            consumed = backend.gather(ids)
            self.assertIs(consumed, out)
            self.assertIn(("main", f"wait-event:{event.label}", event.tail), npu.ops)
            self.assertIn(("gather", "main"), npu.records)
            self.assertIsNone(backend.pending_prefetch())


if __name__ == "__main__":
    unittest.main()
