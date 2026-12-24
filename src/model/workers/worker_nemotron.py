# /// script
# requires-python = "==3.12.*"
# dependencies = [
#   "accelerate==1.16.0",
#   "torch==2.13.0",
#   "transformers==5.27.1",
# ]
#
# [tool.uv]
# exclude-newer = "2026-12-15T00:00:00Z"  # pins what the packages above bring along
#
# [[tool.uv.index]]
# name = "pytorch"
# url = "https://download.pytorch.org/whl/cu126"  # lemmata puts the wheels for this machine here
# explicit = true
#
# [tool.uv.sources]
# torch = { index = "pytorch" }
# ///
"""Serves nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16. Check: python3 worker_nemotron.py --self-test"""

from functools import partial

from lemmata_worker import STUB_LIMIT, ItemError, StubSystemOne, main, system_one


def load(model_dir, device):
    import torch
    from transformers import AutoModel

    model = AutoModel.from_pretrained(
        model_dir, trust_remote_code=True, local_files_only=True, dtype=torch.bfloat16, device_map={"": device}
    )
    return partial(decide, model), model.decision_config.max_input_tokens


def decide(model, state, questions):
    try:
        return system_one(model, state, questions)
    except ValueError as e:
        # "<question>: <n> tokens exceed max_input_tokens=<limit>; input is not truncated"
        if "max_input_tokens" in str(e):
            raise ItemError("max_length_exceeded", str(e)) from None
        raise


class Stub(StubSystemOne):
    """For an input over its limit, this model raises, where the others return an error per question."""

    def system_one(self, state, questions):
        out = super().system_one(state, questions)
        tokens = out["usage"]["input_tokens"]
        if tokens > STUB_LIMIT:
            raise ValueError(f"team: {tokens} tokens exceed max_input_tokens={STUB_LIMIT}; input is not truncated")
        return out


main("nemotron", load, lambda: (partial(decide, Stub()), STUB_LIMIT))
