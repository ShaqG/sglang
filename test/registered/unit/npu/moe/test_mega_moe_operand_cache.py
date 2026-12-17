"""CPU contract test for the arch22 W4A8 MegaMoE operand cache."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=4, suite="extra-a-test-npu")


class TestArch22OperandCache(CustomTestCase):
    def test_prebuilt_operands_keep_addresses_on_refresh(self):
        from sglang.srt.hardware_backend.npu.moe import mega_moe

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

        with patch.object(
            mega_moe, "_make_arch22_expert_args", side_effect=fake_make
        ):
            mega_moe._refresh_arch22_int4_operands(layer, "w13")
            first = layer._prebuilt_mega_moe_w13_operands
            first_ids = [row.data_ptr() for pair in first for row in pair]
            mega_moe._refresh_arch22_int4_operands(layer, "w13")
            second = layer._prebuilt_mega_moe_w13_operands
            second_ids = [row.data_ptr() for pair in second for row in pair]
        self.assertEqual(first_ids, second_ids)


if __name__ == "__main__":
    unittest.main()
