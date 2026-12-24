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
"""Serves vllm-sr/d3-* and vllm-sr/d3.1-*. Check: python3 worker_d3.py --self-test"""

from functools import partial

from lemmata_worker import main, stub_system_one, system_one


def load(model_dir, device):
    from transformers import AutoModel

    model = AutoModel.from_pretrained(model_dir, trust_remote_code=True, local_files_only=True, device=device)
    return partial(system_one, model), model.max_input_tokens


main("d3", load, stub_system_one)
