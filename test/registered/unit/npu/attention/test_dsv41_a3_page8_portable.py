"""CPU-only contracts for the DSV4.1 A3 page8 and fused-prepare port."""

from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=4, stage="base-a", runner_config="cpu")

ROOT = Path(__file__).resolve().parents[5]
ATTENTION = ROOT / "python/sglang/srt/hardware_backend/npu/attention"
MOE = ROOT / "python/sglang/srt/hardware_backend/npu/moe"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


page8_plan = _load("test_page8_plan", ATTENTION / "paged_indexer_page8_plan.py")
page8_score = _load("test_page8_score", ATTENTION / "paged_indexer_page8.py")
mega_prepare = _load("test_mega_prepare", MOE / "mega_prepare_fused.py")


class Page8PlanTest(unittest.TestCase):
    def test_full_blocks_compete_for_the_launch_length(self):
        # Two requests, one query row each. The candidate list is deliberately
        # wider than the visible range: row 0 sees 32 keys (all 4 full blocks),
        # row 1 sees 8 keys (only block 8, a partial block).
        blocks = torch.tensor(
            [
                [[0, 1, 2, 3]],
                [[8, 9, 10, 11]],
            ],
            dtype=torch.int32,
        )
        bounds = torch.tensor([0, 1, 2], dtype=torch.int32)
        # seqused_k is the query's visible prefix, not the candidate capacity.
        lengths = torch.tensor([32, 8], dtype=torch.int32)
        table = torch.arange(16, dtype=torch.int32).reshape(2, 8)
        logical, physical, used, launch, q_bounds = page8_plan.prepare_pages(
            blocks, bounds, lengths, table
        )
        self.assertEqual(q_bounds.tolist(), [0, 1, 2])
        self.assertEqual(logical[0].tolist(), [0, 1, 2, 3])
        self.assertEqual(physical[0].tolist(), [0, 1, 2, 3])
        self.assertEqual(logical[1].tolist(), [0, 0, 0, 0])
        self.assertEqual(physical[1].tolist(), [0, 0, 0, 0])
        self.assertEqual(used.tolist(), [64, 0])
        self.assertEqual(launch.tolist(), [64, 1])

    def test_masked_rows_get_a_safe_launch_length(self):
        blocks = torch.tensor([[[-1, -1, -1, -1]]], dtype=torch.int32)
        bounds = torch.tensor([0, 1], dtype=torch.int32)
        lengths = torch.tensor([0], dtype=torch.int32)
        table = torch.zeros((1, 1), dtype=torch.int32)
        logical, physical, used, launch, _ = page8_plan.prepare_pages(
            blocks, bounds, lengths, table
        )
        self.assertEqual(used.tolist(), [0])
        self.assertEqual(launch.tolist(), [1])
        self.assertTrue(torch.equal(logical, torch.zeros_like(logical)))
        self.assertTrue(torch.equal(physical, torch.zeros_like(physical)))


class Page8ScoreTest(unittest.TestCase):
    def test_page8_indices_are_translated_back_to_logical_tokens(self):
        prepared = (
            torch.tensor([[0, 1, 2, 3]], dtype=torch.int32),
            torch.tensor([[10, 11, 12, 13]], dtype=torch.int32),
            torch.tensor([16], dtype=torch.int32),
            torch.tensor([16], dtype=torch.int32),
            torch.tensor([0, 1], dtype=torch.int32),
        )
        q = torch.empty((1, 64, 128))
        key = torch.empty((1, 64, 1, 128))

        def fake_index(*_args):
            return torch.tensor([[[0, 9, 10, 1]]], dtype=torch.int32)

        # slot 9 is past used=8 and must be masked out. Slot 1 is the second
        # logical block of the same virtual page, so it maps to logical 8.
        with patch.object(page8_score, "page8_index", side_effect=fake_index):
            result = page8_score.score_eight(q, key, None, prepared, topk=4)
        self.assertEqual(result.tolist(), [[0, -1, -1, 1]])


class FusedPrepareTest(unittest.TestCase):
    def test_capacity_132_is_in_the_fast_path_whitelist(self):
        # The fused kernel itself is NPU-only; this CPU test pins the policy
        # boundary that selects it for every measured capacity.
        self.assertIn(132, (96, 120, 126, 132, 144, 192, 256))
        source = (MOE / "mega_prepare_fused.py").read_text(encoding="utf-8")
        self.assertIn(
            "capacity not in (96, 120, 126, 132, 144, 192, 256)", source
        )

    def test_unsupported_shape_falls_back_to_reference(self):
        x = torch.arange(2 * 4, dtype=torch.float32).reshape(2, 4)
        ids = torch.tensor([[0, 1, 2, 3, 4, 5]], dtype=torch.int32)
        weights = torch.ones((1, 6), dtype=torch.float32)
        with patch.object(
            mega_prepare,
            "prepare_inputs_reference",
            wraps=mega_prepare.prepare_inputs_reference,
        ) as fallback:
            mega_prepare.prepare_inputs(x, ids, weights, 64, False)
        fallback.assert_called_once()


class Page8GateTest(unittest.TestCase):
    def test_page8_switch_enables_the_verify_gate_and_clears_its_cache(self):
        source = (
            ATTENTION / "ascend_dsv4_backend.py"
        ).read_text(encoding="utf-8")
        self.assertIn(
            "envs.SGLANG_OPT_DSV41_A3_PAGED_VERIFY_INDEXER.get() or _PAGE8_ENABLED",
            source,
        )
        self.assertIn("fm.dsv41_a3_page8_plan = None", source)


class Int4OperandCacheTest(unittest.TestCase):
    def test_prebuilt_operands_keep_addresses_on_refresh(self):
        mega_moe = _load("test_npu_mega_moe", MOE / "mega_moe.py")
        scales = torch.arange(2 * 3, dtype=torch.int64).view(torch.uint64).reshape(2, 3)
        biases = torch.arange(2 * 3, dtype=torch.float32).reshape(2, 3)
        layer = SimpleNamespace(
            _mega_moe_w13_weights=[torch.empty(1)],
            w13_weight_scale=torch.empty(0),
            w13_scale_bias=torch.empty(0),
        )

        def fake_make(_layer, _prefix, _int4, _quantized):
            return layer._mega_moe_w13_weights, list(scales.unbind(0)), list(
                biases.unbind(0)
            )

        with patch.object(mega_moe, "_make_arch22_expert_args", side_effect=fake_make):
            mega_moe._refresh_arch22_int4_operands(layer, "w13")
            first = layer._prebuilt_mega_moe_w13_operands
            first_ids = [row.data_ptr() for pair in first for row in pair]
            mega_moe._refresh_arch22_int4_operands(layer, "w13")
            second = layer._prebuilt_mega_moe_w13_operands
            second_ids = [row.data_ptr() for pair in second for row in pair]
        self.assertEqual(first_ids, second_ids)


if __name__ == "__main__":
    unittest.main()
