"""Timestamp labels and checked integer conversions for named coordinates."""

from dataclasses import dataclass

import numpy as np

from ..errors import UnsupportedError
from ..syntax import ops

# Fixed-duration NumPy datetime units in nanoseconds. Xarray's supported
# coordinate resolutions are seconds, milliseconds, microseconds and nanoseconds.
TICKS = {
  "W": 604800000000000,
  "D": 86400000000000,
  "h": 3600000000000,
  "m": 60000000000,
  "s": 1000000000,
  "ms": 1000000,
  "us": 1000,
  "ns": 1,
}
RESOLUTION = {
  "year": "Y",
  "month": "M",
  "day": "D",
  "hour": "h",
  "minute": "m",
  "second": "s",
  "millisecond": "ms",
  "microsecond": "us",
  "nanosecond": "ns",
}


@dataclass(eq=False)
class TimestampLabel:
  __parakeet_record__ = True
  ticks: np.int64
  unit: str

  def __parakeet_result__(self):
    return np.datetime64(int(self.ticks), self.unit)


def timestamp(value):
  unit, count = np.datetime_data(value.dtype)
  if count != 1 or np.isnat(value):
    raise UnsupportedError("timestamp selection requires a finite scalar with a standard resolution")
  if unit not in TICKS:
    raise UnsupportedError("timestamp selection supports resolutions through nanoseconds")
  return TimestampLabel(value.view(np.int64), unit)


def calendar_label(text):
  # ISO timestamps are unambiguous. Relative dates and local timezones are
  # deliberately excluded because a cached specialization must be repeatable.
  if (
    not text or not (text[0].isdigit() or text[0] in "+-") or text.endswith("Z") or "+" in text[1:] or "-" in text[10:]
  ):
    raise UnsupportedError("sel requires an ISO timestamp without a timezone")
  value = np.datetime64(text)
  unit, count = np.datetime_data(value.dtype)
  if count != 1 or unit not in (*TICKS, "Y", "M"):
    raise UnsupportedError("unsupported ISO timestamp precision")
  return value, unit


def tick_parts(el, label, coord_unit):
  if isinstance(label, np.datetime64):
    if np.datetime_data(label.dtype)[0] in ("Y", "M"):
      label = label.astype("datetime64[D]")
    parsed = timestamp(label)
    label = TimestampLabel(el.lift(parsed.ticks), parsed.unit)
  if not isinstance(label, TimestampLabel):
    raise UnsupportedError("datetime indexes require an ISO label or numpy.datetime64")
  ticks = label.ticks
  source, target = TICKS[label.unit], TICKS[coord_unit]
  if source < target:
    divisor = target // source
    return ops.idiv(ticks, divisor), ops.imod(ticks, divisor), divisor
  factor = source // target
  if factor > 1:
    limit = (2**63 - 1) // factor
    el.check(
      ops.land(ops.cmp("ge", ticks, -limit), ops.cmp("le", ticks, limit)),
      "ValueError",
      "timestamp exceeds coordinate range",
    )
  return ops.imul(ticks, factor), ops.ZERO, 1
