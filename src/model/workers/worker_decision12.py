# /// script
# requires-python = "==3.12.*"
# dependencies = [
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
"""Serves vllm-sr/Decision-1.0-* and vllm-sr/Decision-2.0-*. Check: python3 worker_decision12.py --self-test"""

from functools import partial

from lemmata_worker import main, stub_system_one, system_one


def load(model_dir, device):
    from transformers import AutoModel

    model = AutoModel.from_pretrained(model_dir, trust_remote_code=True, local_files_only=True, device=device)
    return partial(system_one, model), model.max_input_tokens


main("decision12", load, stub_system_one)
