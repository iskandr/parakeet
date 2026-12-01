import sys

import numpy as np
import pytest

import parakeet as par
from parakeet.lib.adverbs import _vjp_apply_staged


@par.jit
def aggregate(values, keep):
  numerator = np.sum(np.where(keep, values, 0))
  denominator = np.sum(keep)
  return np.asarray(numerator / denominator)


@par.jit
def shared_scalar(values):
  total = np.sum(values)
  return np.asarray(total), np.asarray(total + 1), total


def mean_tensor(x):
  return (np.sum(x.reshape((1, -1)), axis=1) / len(x)).reshape(())


@par.jit
def mean_pullback(x, cotangent):
  _, gradients = _vjp_apply_staged(mean_tensor, (x,), cotangent)
  return gradients[0]


def _check():
  from parakeet.backends.cuda import CudaDevice

  x = np.linspace(-1, 3, 137)
  k = x > 0
  with par.options(backend="cuda", device_threshold=1, verify=True):
    dev = CudaDevice.get()
    dx, dk = par.to_device(x), par.to_device(k)
    before = dev.uploads, dev.downloads
    result = aggregate(dx, dk)
    assert result.shape == ()
    assert result.on_device
    assert before == (dev.uploads, dev.downloads)
    np.testing.assert_allclose(np.asarray(result), x[k].mean())
    cotangent = par.to_device(np.array(2.0))
    assert cotangent.shape == ()
    before = dev.uploads, dev.downloads
    gradient = mean_pullback(dx, cotangent)
    assert before == (dev.uploads, dev.downloads)
    np.testing.assert_allclose(np.asarray(gradient), 2 / len(x))
    actual = shared_scalar(dx)
    np.testing.assert_allclose([np.asarray(v) for v in actual], [x.sum(), x.sum() + 1, x.sum()])


@pytest.mark.skipif(sys.platform == "win32", reason="CUDA simulator requires POSIX")
def test_fold_results_stay_on_device_and_shared_scalars_keep_their_value(tmp_path):
  from tests.test_backends import run_script

  proc = run_script(
    tmp_path, "from tests.test_device_scalar_results import _check\n_check()", PARAKEET_CUDA_SIMULATE="1"
  )
  assert proc.returncode == 0, proc.stdout + proc.stderr
