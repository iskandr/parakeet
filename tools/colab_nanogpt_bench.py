"""Launch ``benchmarks/nanogpt_bench.py`` on a Colab GPU via ``runplz``.

Usage::

    PARAKEET_COLAB_GPU=A100 runplz colab tools/colab_nanogpt_bench.py
    PARAKEET_COLAB_GPU=L4   runplz --detach --outputs-dir /tmp/parakeet-nanogpt colab tools/colab_nanogpt_bench.py
"""

import os
import pathlib
import subprocess
import sys

from runplz import App, Image

try:
  from runplz import Retries

  _RETRY_KW: dict[str, object] = {"retries": Retries(2, delay=10)}
except ImportError:
  _RETRY_KW = {}

GPU = os.environ.get("PARAKEET_COLAB_GPU", "L4")
NANOGPT_ARGS = os.environ.get("PARAKEET_NANOGPT_ARGS", "")
app = App("parakeet-nanogpt-bench")
image = Image.from_registry("python:3.12")


@app.function(image=image, gpu=GPU, timeout=30 * 60, **_RETRY_KW)
def run_bench(extra_args: str = ""):
  repo = pathlib.Path(__file__).resolve().parents[1]
  py = sys.executable
  subprocess.run(["bash", "-c", "nvidia-smi; nproc; python --version"], check=False)
  subprocess.run([py, "-m", "pip", "install", "-q", "-e", "."], cwd=repo, check=True)
  extra = extra_args.split()
  env = dict(os.environ, PYTHONPATH=str(repo))
  subprocess.run([py, "-m", "benchmarks.nanogpt_bench", "--device", "cuda", *extra], cwd=repo, env=env, check=True)


@app.local_entrypoint()
def main():
  run_bench.remote(extra_args=NANOGPT_ARGS)
