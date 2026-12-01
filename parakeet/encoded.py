"""Integer codes with an explicit domain and optional row validity."""

from dataclasses import dataclass
from typing import Any

import numpy as np

from .ragged import RaggedArray


def _ragged_matches(domain, label):
  if isinstance(label, str):
    label = label.encode("utf-8")
  result = np.zeros(len(domain.offsets) - 1, dtype=np.bool_)
  for i in range(len(result)):
    start, end = domain.offsets[i], domain.offsets[i + 1]
    if end - start == len(label):
      match = True
      for j in range(len(label)):
        if domain.values[start + j] != label[j]:
          match = False
      result[i] = match
  return result


@dataclass(frozen=True, eq=False)
class EncodedArray:
  """A dictionary column. String tuples are static, array dictionaries are runtime inputs."""

  __parakeet_record__ = True

  codes: Any
  domain: Any
  valid: Any = None
  value_format: str = ""
  ordered: bool = False

  def __len__(self):
    return len(self.codes)

  def __eq__(self, label):
    if self.value_format in ("z", "Z") and isinstance(label, str):
      return np.zeros(self.codes.shape, dtype=np.bool_)
    if isinstance(self.domain, tuple):
      hits = np.zeros(self.codes.shape, dtype=np.bool_)
      for i, symbol in enumerate(self.domain):
        if symbol == label:
          hits = hits | (self.codes == i)
    else:
      matches = _ragged_matches(self.domain, label) if isinstance(self.domain, RaggedArray) else self.domain == label
      if len(matches) == 0:
        return np.zeros(self.codes.shape, dtype=np.bool_)
      index = self.codes if self.valid is None else np.where(self.valid, self.codes, 0)
      hits = matches[index]
    return hits if self.valid is None else hits & self.valid

  def __ne__(self, label):
    return np.logical_not(self == label)

  def __getitem__(self, index):
    if isinstance(index, slice) or isinstance(index, np.ndarray):
      valid = None if self.valid is None else self.valid[index]
      return EncodedArray(self.codes[index], self.domain, valid, self.value_format, self.ordered)
    if self.valid is not None and not self.valid[index]:
      return None
    return self.domain[self.codes[index]]

  def isna(self):
    return np.zeros(self.codes.shape, dtype=np.bool_) if self.valid is None else np.logical_not(self.valid)

  def static_strings(self):
    """Specialize on the UTF-8 dictionary and keep the original index buffers."""
    if self.value_format not in ("u", "U"):
      raise TypeError("static_strings requires a UTF-8 dictionary")
    domain = self.domain
    if not isinstance(domain, tuple):
      domain = tuple(bytes(domain[i]).decode("utf-8") for i in range(len(domain)))
    return EncodedArray(self.codes, domain, self.valid, self.value_format, self.ordered)

  def __arrow_c_array__(self, requested_schema=None):
    from .arrow import to_arrow

    return to_arrow(self, requested_schema=requested_schema)
