import numpy as np

from parakeet.backends.device import SYNTHETIC_BASE, DeviceBase, _Resident, merge_regions


def test_synthetic_keys_do_not_overlap_host_ranges_or_neighboring_slots():
  a, b = SYNTHETIC_BASE + 1, SYNTHETIC_BASE + 2
  regions, locations = merge_regions([(10, 5), (12, 6), (b, 256), (a, 512), (b, 256)])
  assert regions == [(10, 8), (a, 512), (b, 256)]
  assert locations == [(0, 0), (0, 2), (2, 0), (1, 0), (2, 0)]


def test_host_barrier_preserves_device_only_values_until_rekey():
  class Device(DeviceBase):
    def download(self, data, address, size):
      np.copyto(host, data[:size])

  dev = Device()
  host = np.zeros(3, dtype=np.uint8)
  data = np.array([17, 23, 37], dtype=np.uint8)
  key = SYNTHETIC_BASE + 5
  entry = _Resident(key, 3, data)
  entry.dirty = True
  dev._state.cache[key] = entry
  dev.flush()
  assert key in dev._state.cache
  dev.rekey_host(key, host.ctypes.data, host.nbytes)
  np.testing.assert_array_equal(host, data)
  dev.flush(mid_call=False)
  assert not dev._state.cache
