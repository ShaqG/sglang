"""AISBench adapter for exact-length SGLang completion requests."""

import os
import random

from ais_bench.benchmark.models import VLLMCustomAPI


def tokens(seed, count):
    rng = random.Random(seed)
    return rng.choices(range(256, 100_000), k=count)


class ExactTokensAPI(VLLMCustomAPI):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.input_len = int(os.environ["INPUT_LEN"])
        self.prefix_len = int(os.environ["PREFIX_LEN"])
        self.suffix_seed = int(os.getenv("BENCH_SUFFIX_SEED", "20261209"))
        self.prefix = tokens(20261208, self.prefix_len)

    async def get_request_body(self, input_data, max_out_len, output, **kwargs):
        body = await super().get_request_body(input_data, max_out_len, output, **kwargs)
        index = int(output.data_id)
        body["prompt"] = self.prefix + tokens(self.suffix_seed + index, self.input_len - self.prefix_len)
        return body

    async def parse_stream_response(self, api_response, output):
        await super().parse_stream_response(api_response, output)
        usage = api_response.get("usage") or {}
        details = usage.get("prompt_tokens_details") or {}
        if "prompt_tokens" in usage:
            output.extra_details_data["cached_prompt_tokens"] = details.get("cached_tokens", 0)
