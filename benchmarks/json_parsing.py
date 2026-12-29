"""Data-parallel JSON & NDJSON parsing benchmark (Issue #750, CPU and CUDA).

Demonstrates simdjson / gpJSON-style parallel tokenization and columnar field
extraction written directly in Parakeet's general data-parallel primitives
(``Map``, associative ``par.scan``, ``np.cumsum``, ``np.flatnonzero``, and
``par.parfor``) with zero parser-specific compiler intrinsics.

Workloads
---------
1. ``structural_index``: Stage 1 parallel lexical/structural tokenization over
   raw UTF-8 ``uint8`` bytes — exact arbitrary-length backslash-escape run
   tracking, quote-parity prefix scan, bracket/brace nesting depth, and
   structural token compaction.
2. ``ndjson_columns``: End-to-end NDJSON event log parsing into typed columns
   (``int64`` id, ``uint64`` FNV-1a string hash, ``float64`` latency, ``bool`` ok).
3. ``nested_json``: End-to-end nested JSON array extraction with varying key
   order, nested sub-objects/arrays, and escaped quotes/braces inside strings
   (the compiled equivalent of ``pd.json_normalize(json.loads(raw))``).

Usage
-----
  python -m benchmarks.json_parsing --device cpu --scale default --threads 8 --repeats 5 --json /tmp/json_cpu.json
  python -m benchmarks.json_parsing --device cuda --scale default --threads 8 --repeats 5 --json /tmp/json_gpu.json
"""

from __future__ import annotations

import argparse
import io
import json
from pathlib import Path

import numpy as np

import parakeet as par
from benchmarks.harness import make_scale_config, parakeet_only_mode, time_callable, write_json

SCALE_CONFIGS: dict[str, dict[str, int]] = {
  "tiny": {"ndjson_records": 2_000, "nested_records": 1_500},
  "default": {"ndjson_records": 150_000, "nested_records": 100_000},
  "suite": {"ndjson_records": 500_000, "nested_records": 300_000},
}


# ---------------------------------------------------------------------------
# Parakeet data-parallel JSON kernels (identical Python source on CPU & CUDA)
# ---------------------------------------------------------------------------


@par.jit
def json_structural_index(buf):
  """Stage 1: exact escape runs, quote parity, nesting depth, and structural offsets."""
  n = buf.shape[0]
  idx = np.arange(n, dtype=np.int64)
  # Exact escape detection for arbitrary backslash runs (\\\", \\\\", etc.)
  non_bs = np.where(buf != 92, idx, np.int64(-1))
  last_non_bs = par.scan(lambda a, b: a if a > b else b, non_bs)
  bs_run = idx - last_non_bs
  escaped = np.zeros(n, dtype=np.bool_)
  escaped[1:] = (bs_run[:-1] & 1) == 1

  # Quote parity outside escaped quotes
  is_quote = (buf == 34) & (~escaped)
  quote_parity = np.cumsum(is_quote.astype(np.int32)) & 1
  outside = (quote_parity == 0) & (~is_quote)

  # Nesting depth via +1 / -1 prefix scan outside strings
  is_open = outside & ((buf == 123) | (buf == 91))
  is_close = outside & ((buf == 125) | (buf == 93))
  depth = np.cumsum(is_open.astype(np.int32) - is_close.astype(np.int32))

  # Structural token index compaction ({ } [ ] : ,)
  is_struct = outside & ((buf == 123) | (buf == 125) | (buf == 91) | (buf == 93) | (buf == 58) | (buf == 44))
  struct_pos = np.flatnonzero(is_struct)
  return struct_pos, depth


FNV1A_64_OFFSET_BASIS = 14695981039346656037  # 0xcbf29ce484222325 (RFC 9923 §5)
FNV1A_64_PRIME = 1099511628211  # 0x100000001b3


def fnv1a64_bytes(data: bytes) -> int:
  """Independent reference 64-bit FNV-1a hash (RFC 9923 §5) over decoded UTF-8 bytes."""
  h = FNV1A_64_OFFSET_BASIS
  for b in data:
    h = ((h ^ b) * FNV1A_64_PRIME) & 0xFFFFFFFFFFFFFFFF
  return h


@par.jit
def parse_ndjson_columns(buf):
  """Stage 2 (NDJSON, 4 columns): newline compaction + parallel per-record typed extraction.

  Returns ``(ids, latencies, oks, event_hashes)`` where ``event_hashes`` is the
  RFC 9923 64-bit FNV-1a hash (offset basis ``0xcbf29ce484222325``) computed over
  the **decoded** UTF-8 bytes of the JSON ``"event"`` string (unescaping
  ``\\"``, ``\\\\``, ``\\/``, ``\\b``, ``\\f``, ``\\n``, ``\\r``, ``\\t``).
  """
  nl_pos = np.flatnonzero(buf == 10)
  n_lines = nl_pos.shape[0]

  ids = np.empty(n_lines, dtype=np.int64)
  latencies = np.empty(n_lines, dtype=np.float64)
  oks = np.empty(n_lines, dtype=np.bool_)
  event_hashes = np.empty(n_lines, dtype=np.uint64)

  def _parse_line(line_i):
    start = np.int64(0) if line_i == 0 else nl_pos[line_i - 1] + 1
    end = nl_pos[line_i]
    in_str = np.int32(0)
    bs_odd = np.int32(0)
    field_idx = np.int32(0)
    val_id = np.int64(0)
    val_lat = np.float64(0.0)
    val_ok = np.bool_(False)
    val_hash = np.uint64(14695981039346656037)

    p = start
    while p < end:
      c = buf[p]
      if in_str == 1:
        if c == 92:
          bs_odd = 1 - bs_odd
        elif c == 34 and bs_odd == 0:
          in_str = 0
          bs_odd = 0
        else:
          bs_odd = 0
      else:
        if c == 34:
          in_str = 1
          bs_odd = 0
        elif c == 58:  # ':' -> value follows
          p += 1
          while p < end and (buf[p] == 32 or buf[p] == 9):
            p += 1
          if field_idx == 0:
            sign = np.int64(1)
            if p < end and buf[p] == 45:
              sign = np.int64(-1)
              p += 1
            acc = np.int64(0)
            while p < end and buf[p] >= 48 and buf[p] <= 57:
              acc = acc * 10 + np.int64(buf[p] - 48)
              p += 1
            val_id = sign * acc
          elif field_idx == 1:
            h = np.uint64(14695981039346656037)
            if p < end and buf[p] == 34:
              p += 1
              while p < end:
                ch = buf[p]
                if ch == 34:
                  p += 1
                  break
                if ch == 92 and (p + 1) < end:
                  p += 1
                  esc = buf[p]
                  dec = esc
                  if esc == 98:  # \b
                    dec = np.uint8(8)
                  elif esc == 102:  # \f
                    dec = np.uint8(12)
                  elif esc == 110:  # \n
                    dec = np.uint8(10)
                  elif esc == 114:  # \r
                    dec = np.uint8(13)
                  elif esc == 116:  # \t
                    dec = np.uint8(9)
                  h = (h ^ np.uint64(dec)) * np.uint64(1099511628211)
                  p += 1
                else:
                  h = (h ^ np.uint64(ch)) * np.uint64(1099511628211)
                  p += 1
            val_hash = h
          elif field_idx == 2:
            sign_f = np.float64(1.0)
            if p < end and buf[p] == 45:
              sign_f = np.float64(-1.0)
              p += 1
            whole = np.float64(0.0)
            while p < end and buf[p] >= 48 and buf[p] <= 57:
              whole = whole * 10.0 + np.float64(buf[p] - 48)
              p += 1
            frac = np.float64(0.0)
            scale = np.float64(0.1)
            if p < end and buf[p] == 46:
              p += 1
              while p < end and buf[p] >= 48 and buf[p] <= 57:
                frac = frac + np.float64(buf[p] - 48) * scale
                scale = scale * 0.1
                p += 1
            val_lat = sign_f * (whole + frac)
          elif field_idx == 3:
            val_ok = p < end and buf[p] == 116
            while p < end and buf[p] != 44 and buf[p] != 125:
              p += 1
          field_idx += 1
          continue
      p += 1

    ids[line_i] = val_id
    latencies[line_i] = val_lat
    oks[line_i] = val_ok
    event_hashes[line_i] = val_hash

  par.parfor(_parse_line, n_lines)
  return ids, latencies, oks, event_hashes


@par.jit
def parse_ndjson_numeric_columns(buf):
  """Stage 2 (NDJSON, 3 typed columns): newline compaction + parallel extraction of ``(id, latency, ok)``.

  Shares the exact 3-column output contract ``(int64, float64, bool)`` with DataFrame/JSON
  comparators (Polars, PyArrow, pandas, cuDF, orjson, json.loads) while still lexing escaped
  JSON strings in ``"event"``.
  """
  nl_pos = np.flatnonzero(buf == 10)
  n_lines = nl_pos.shape[0]

  ids = np.empty(n_lines, dtype=np.int64)
  latencies = np.empty(n_lines, dtype=np.float64)
  oks = np.empty(n_lines, dtype=np.bool_)

  def _parse_line(line_i):
    start = np.int64(0) if line_i == 0 else nl_pos[line_i - 1] + 1
    end = nl_pos[line_i]
    in_str = np.int32(0)
    bs_odd = np.int32(0)
    field_idx = np.int32(0)
    val_id = np.int64(0)
    val_lat = np.float64(0.0)
    val_ok = np.bool_(False)

    p = start
    while p < end:
      c = buf[p]
      if in_str == 1:
        if c == 92:
          bs_odd = 1 - bs_odd
        elif c == 34 and bs_odd == 0:
          in_str = 0
          bs_odd = 0
        else:
          bs_odd = 0
      else:
        if c == 34:
          in_str = 1
          bs_odd = 0
        elif c == 58:  # ':' -> value follows
          p += 1
          while p < end and (buf[p] == 32 or buf[p] == 9):
            p += 1
          if field_idx == 0:
            sign = np.int64(1)
            if p < end and buf[p] == 45:
              sign = np.int64(-1)
              p += 1
            acc = np.int64(0)
            while p < end and buf[p] >= 48 and buf[p] <= 57:
              acc = acc * 10 + np.int64(buf[p] - 48)
              p += 1
            val_id = sign * acc
          elif field_idx == 1:
            if p < end and buf[p] == 34:
              p += 1
              while p < end:
                ch = buf[p]
                if ch == 34:
                  p += 1
                  break
                if ch == 92 and (p + 1) < end:
                  p += 2
                else:
                  p += 1
          elif field_idx == 2:
            sign_f = np.float64(1.0)
            if p < end and buf[p] == 45:
              sign_f = np.float64(-1.0)
              p += 1
            whole = np.float64(0.0)
            while p < end and buf[p] >= 48 and buf[p] <= 57:
              whole = whole * 10.0 + np.float64(buf[p] - 48)
              p += 1
            frac = np.float64(0.0)
            scale = np.float64(0.1)
            if p < end and buf[p] == 46:
              p += 1
              while p < end and buf[p] >= 48 and buf[p] <= 57:
                frac = frac + np.float64(buf[p] - 48) * scale
                scale = scale * 0.1
                p += 1
            val_lat = sign_f * (whole + frac)
          elif field_idx == 3:
            val_ok = p < end and buf[p] == 116
            while p < end and buf[p] != 44 and buf[p] != 125:
              p += 1
          field_idx += 1
          continue
      p += 1

    ids[line_i] = val_id
    latencies[line_i] = val_lat
    oks[line_i] = val_ok

  par.parfor(_parse_line, n_lines)
  return ids, latencies, oks


@par.jit
def parse_nested_json_array(buf):
  """Stage 1 + Stage 2: nested JSON array with varying key order -> (user.id, metrics.score)."""
  struct_pos, depth = json_structural_index(buf)
  ns = struct_pos.shape[0]
  is_rec_open = np.zeros(ns, dtype=np.bool_)
  is_rec_close = np.zeros(ns, dtype=np.bool_)

  def _mark_rec(i):
    pos = struct_pos[i]
    c = buf[pos]
    d = depth[pos]
    is_rec_open[i] = (c == 123) and (d == 2)
    is_rec_close[i] = (c == 125) and (d == 1)

  par.parfor(_mark_rec, ns)
  rec_starts = np.flatnonzero(is_rec_open)
  rec_ends = np.flatnonzero(is_rec_close)
  n_rec = rec_starts.shape[0]

  user_ids = np.zeros(n_rec, dtype=np.int64)
  scores = np.zeros(n_rec, dtype=np.float64)

  def _extract_rec(r):
    si = rec_starts[r]
    se = rec_ends[r]
    uid = np.int64(-1)
    sc = np.float64(0.0)
    parent = np.int32(0)  # 1="user", 2="metrics"
    k = si + 1
    while k < se:
      pos = struct_pos[k]
      ch = buf[pos]
      d = depth[pos]
      if ch == 58:  # ':'
        ke = pos - 1
        while ke > struct_pos[si] and buf[ke] != 34:
          ke -= 1
        ks = ke - 1
        while ks > struct_pos[si] and buf[ks] != 34:
          ks -= 1
        klen = ke - (ks + 1)
        vp = pos + 1
        vend = struct_pos[k + 1] if (k + 1) <= se else buf.shape[0]
        while vp < vend and (buf[vp] == 32 or buf[vp] == 9 or buf[vp] == 10):
          vp += 1
        if d == 2:
          if klen == 4 and buf[ks + 1] == 117 and buf[ks + 2] == 115 and buf[ks + 3] == 101 and buf[ks + 4] == 114:
            parent = np.int32(1)
          elif (
            klen == 7
            and buf[ks + 1] == 109
            and buf[ks + 2] == 101
            and buf[ks + 3] == 116
            and buf[ks + 4] == 114
            and buf[ks + 5] == 105
            and buf[ks + 6] == 99
            and buf[ks + 7] == 115
          ):
            parent = np.int32(2)
          else:
            parent = np.int32(0)
        elif d == 3:
          if parent == 1 and klen == 2 and buf[ks + 1] == 105 and buf[ks + 2] == 100:  # "id"
            sign = np.int64(1)
            if vp < vend and buf[vp] == 45:
              sign = np.int64(-1)
              vp += 1
            acc = np.int64(0)
            while vp < vend and buf[vp] >= 48 and buf[vp] <= 57:
              acc = acc * 10 + np.int64(buf[vp] - 48)
              vp += 1
            uid = sign * acc
          elif (
            parent == 2
            and klen == 5
            and buf[ks + 1] == 115
            and buf[ks + 2] == 99
            and buf[ks + 3] == 111
            and buf[ks + 4] == 114
            and buf[ks + 5] == 101
          ):  # "score"
            sign_f = np.float64(1.0)
            if vp < vend and buf[vp] == 45:
              sign_f = np.float64(-1.0)
              vp += 1
            whole = np.float64(0.0)
            while vp < vend and buf[vp] >= 48 and buf[vp] <= 57:
              whole = whole * 10.0 + np.float64(buf[vp] - 48)
              vp += 1
            frac = np.float64(0.0)
            scale = np.float64(0.1)
            if vp < vend and buf[vp] == 46:
              vp += 1
              while vp < vend and buf[vp] >= 48 and buf[vp] <= 57:
                frac = frac + np.float64(buf[vp] - 48) * scale
                scale = scale * 0.1
                vp += 1
            sc = sign_f * (whole + frac)
      k += 1
    user_ids[r] = uid
    scores[r] = sc

  par.parfor(_extract_rec, n_rec)
  return user_ids, scores


# ---------------------------------------------------------------------------
# Dataset generators & reference helpers
# ---------------------------------------------------------------------------


def make_ndjson_bytes(n_records: int) -> bytes:
  """Generate deterministic NDJSON event logs with empty strings, escaped quotes, backslashes, and negatives."""
  lines = []
  for i in range(n_records):
    mod = i % 13
    if mod == 0:
      ev = 'click\\"a'
    elif mod == 1:
      ev = "view\\\\"
    elif mod == 2:
      ev = "buy:1,2}"
    elif mod == 3:
      ev = ""
    else:
      ev = "search"
    val_id = -i if (i % 19 == 0) else i
    lat = (i % 500) * 0.25 + 0.125
    ok_s = "true" if (i % 3 != 0) else "false"
    lines.append(f'{{"id":{val_id},"event":"{ev}","latency":{lat:.3f},"ok":{ok_s}}}\n')
  return "".join(lines).encode("utf-8")


def make_nested_json_bytes(n_records: int) -> bytes:
  """Generate deterministic nested JSON array with varying key orders and escaped braces/quotes."""
  recs = []
  for i in range(n_records):
    score = (i % 200) * 0.125 - (5.0 if (i % 5 == 0) else 0.0)
    if i & 1:
      recs.append(f'{{"metrics":{{"extra":[1,2],"score":{score:.3f}}},"user":{{"id":{i},"name":"u\\"{i}"}}}}')
    else:
      recs.append(f'{{"user":{{"name":"a{{b}}","id":{i}}},"metrics":{{"score":{score:.3f},"tags":["x"]}}}}')
  return ("[" + ",".join(recs) + "]").encode("utf-8")


def structural_index_numpy(buf: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
  """Idiomatic pure-NumPy Stage 1 structural indexer."""
  n = buf.shape[0]
  idx = np.arange(n, dtype=np.int64)
  non_bs = np.where(buf != 92, idx, np.int64(-1))
  last_non_bs = np.maximum.accumulate(non_bs)
  bs_run = idx - last_non_bs
  escaped = np.zeros(n, dtype=np.bool_)
  escaped[1:] = (bs_run[:-1] & 1) == 1

  is_quote = (buf == 34) & (~escaped)
  quote_parity = np.bitwise_xor.accumulate(is_quote)
  outside = (~quote_parity) & (~is_quote)

  delta = ((buf == 123) | (buf == 91)).astype(np.int32) - ((buf == 125) | (buf == 93)).astype(np.int32)
  depth = np.cumsum(np.where(outside, delta, 0), dtype=np.int32)
  is_struct = outside & ((buf == 123) | (buf == 125) | (buf == 91) | (buf == 93) | (buf == 58) | (buf == 44))
  return np.flatnonzero(is_struct), depth


def structural_index_xp(buf, xp):
  """Array-API Stage 1 structural indexer using cumsum + flatnonzero (compatible with CuPy)."""
  n = buf.shape[0]
  if n == 0:
    return xp.empty(0, dtype=xp.int64), xp.empty(0, dtype=xp.int32)
  idx = xp.arange(n, dtype=xp.int64)
  is_non_bs = buf != 92
  non_bs_pos = xp.flatnonzero(is_non_bs)
  if non_bs_pos.shape[0] == 0:
    last_non_bs = xp.full(n, -1, dtype=xp.int64)
  else:
    seg = xp.cumsum(is_non_bs.astype(xp.int64), dtype=xp.int64) - 1
    last_non_bs = xp.where(seg >= 0, non_bs_pos[xp.maximum(seg, xp.int64(0))], xp.int64(-1))
  bs_run = idx - last_non_bs
  escaped = xp.zeros(n, dtype=xp.bool_)
  escaped[1:] = (bs_run[:-1] & 1) == 1
  is_quote = (buf == 34) & (~escaped)
  quote_parity = (xp.cumsum(is_quote.astype(xp.int32), dtype=xp.int32) & 1) != 0
  outside = (~quote_parity) & (~is_quote)
  delta = ((buf == 123) | (buf == 91)).astype(xp.int32) - ((buf == 125) | (buf == 93)).astype(xp.int32)
  depth = xp.cumsum(xp.where(outside, delta, xp.int32(0)), dtype=xp.int32)
  is_struct = outside & ((buf == 123) | (buf == 125) | (buf == 91) | (buf == 93) | (buf == 58) | (buf == 44))
  return xp.flatnonzero(is_struct), depth


def _python_ndjson_columns(raw: bytes):
  recs = [json.loads(line) for line in raw.splitlines()]
  ids = np.array([r["id"] for r in recs], dtype=np.int64)
  lats = np.array([r["latency"] for r in recs], dtype=np.float64)
  oks = np.array([r["ok"] for r in recs], dtype=np.bool_)
  return ids, lats, oks


def _python_nested_extract(raw: bytes):
  objs = json.loads(raw)
  uids = np.array([o["user"]["id"] for o in objs], dtype=np.int64)
  scores = np.array([o["metrics"]["score"] for o in objs], dtype=np.float64)
  return uids, scores


def _attach_throughput(arm: dict, n_bytes: int, n_records: int | None = None) -> dict:
  med = arm.get("median_ms")
  if isinstance(med, (int, float)) and med > 0:
    arm["mb_per_s"] = round((n_bytes / (1024.0 * 1024.0)) / (med / 1e3), 2)
  arm["input_bytes"] = int(n_bytes)
  if n_records is not None:
    arm["n_records"] = int(n_records)
  return arm


_NDJSON_CUPY_RAW_SRC = r"""
extern "C" __global__ void parse_ndjson_raw(
    const unsigned char* __restrict__ buf,
    const long long* __restrict__ nl_pos,
    long long n_lines,
    long long* __restrict__ ids,
    double* __restrict__ latencies,
    unsigned char* __restrict__ oks) {
  long long line_i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (line_i >= n_lines) return;
  long long start = (line_i == 0) ? 0LL : (nl_pos[line_i - 1] + 1LL);
  long long end = nl_pos[line_i];
  int in_str = 0, bs_odd = 0, field_idx = 0;
  long long val_id = 0;
  double val_lat = 0.0;
  unsigned char val_ok = 0;
  long long p = start;
  while (p < end) {
    unsigned char c = buf[p];
    if (in_str == 1) {
      if (c == 92) bs_odd = 1 - bs_odd;
      else if (c == 34 && bs_odd == 0) { in_str = 0; bs_odd = 0; }
      else bs_odd = 0;
    } else {
      if (c == 34) { in_str = 1; bs_odd = 0; }
      else if (c == 58) {
        p++;
        while (p < end && (buf[p] == 32 || buf[p] == 9)) p++;
        if (field_idx == 0) {
          long long sign = 1;
          if (p < end && buf[p] == 45) { sign = -1; p++; }
          long long acc = 0;
          while (p < end && buf[p] >= 48 && buf[p] <= 57) { acc = acc * 10 + (long long)(buf[p] - 48); p++; }
          val_id = sign * acc;
        } else if (field_idx == 1) {
          if (p < end && buf[p] == 34) {
            p++;
            while (p < end) {
              unsigned char ch = buf[p];
              if (ch == 34) { p++; break; }
              if (ch == 92 && (p + 1) < end) { p += 2; }
              else { p++; }
            }
          }
        } else if (field_idx == 2) {
          double sf = 1.0;
          if (p < end && buf[p] == 45) { sf = -1.0; p++; }
          double whole = 0.0;
          while (p < end && buf[p] >= 48 && buf[p] <= 57) { whole = whole * 10.0 + (double)(buf[p] - 48); p++; }
          double frac = 0.0, sc = 0.1;
          if (p < end && buf[p] == 46) {
            p++;
            while (p < end && buf[p] >= 48 && buf[p] <= 57) { frac += (double)(buf[p] - 48) * sc; sc *= 0.1; p++; }
          }
          val_lat = sf * (whole + frac);
        } else if (field_idx == 3) {
          val_ok = (p < end && buf[p] == 116) ? 1 : 0;
          while (p < end && buf[p] != 44 && buf[p] != 125) p++;
        }
        field_idx++;
        continue;
      }
    }
    p++;
  }
  ids[line_i] = val_id;
  latencies[line_i] = val_lat;
  oks[line_i] = val_ok;
}
"""


def run(device: str, threads: int, repeats: int, *, scale: str = "default") -> dict:
  cfg = make_scale_config(scale, SCALE_CONFIGS)
  nd_raw = make_ndjson_bytes(cfg["ndjson_records"])
  nd_buf = np.frombuffer(nd_raw, dtype=np.uint8).copy()
  nest_raw = make_nested_json_bytes(cfg["nested_records"])
  nest_buf = np.frombuffer(nest_raw, dtype=np.uint8).copy()

  ref_spos, ref_depth = structural_index_numpy(nest_buf)
  ref_nd_ids, ref_nd_lats, ref_nd_oks = _python_ndjson_columns(nd_raw)
  ref_uids, ref_scores = _python_nested_extract(nest_raw)

  cuda = device == "cuda"
  sync = None
  if cuda:
    import cupy as cp

    from parakeet.backends.cuda import CudaDevice

    sync = cp.cuda.runtime.deviceSynchronize

  def _to_np(x):
    if hasattr(x, "detach"):
      return x.detach().cpu().numpy()
    if hasattr(x, "to_numpy"):
      return x.to_numpy()
    if cuda:
      import cupy as cp

      if isinstance(x, cp.ndarray):
        return cp.asnumpy(x)
    return np.asarray(x)

  def _check_struct(res):
    sp, dp = res
    np.testing.assert_array_equal(_to_np(sp), ref_spos)
    np.testing.assert_array_equal(_to_np(dp), ref_depth)

  def _check_ndjson(res):
    assert len(res) == 3, f"expected 3-column NDJSON output (id, latency, ok), got {len(res)}"
    ids, lats, oks = res
    np.testing.assert_array_equal(_to_np(ids), ref_nd_ids)
    np.testing.assert_allclose(_to_np(lats), ref_nd_lats, rtol=1e-12, atol=1e-12)
    np.testing.assert_array_equal(_to_np(oks), ref_nd_oks)

  def _check_nested(res):
    uids, scs = res
    np.testing.assert_array_equal(_to_np(uids), ref_uids)
    np.testing.assert_allclose(_to_np(scs), ref_scores, rtol=1e-12, atol=1e-12)

  def _record(arms: dict, name: str, fn, *, check, n_bytes: int, n_records: int | None = None, arm_sync=None):
    if parakeet_only_mode() and not name.lower().startswith("parakeet"):
      return
    try:
      stats = time_callable(fn, repeats=repeats, check=check, sync=arm_sync)
      arms[name] = _attach_throughput(stats, n_bytes, n_records)
    except Exception as exc:  # noqa: BLE001
      arms[name] = {"error": f"{type(exc).__name__}: {exc}"}

  # -----------------------------------------------------------------------
  # 1. Stage 1: Structural Token Indexing + Nesting Depth
  # -----------------------------------------------------------------------
  struct_arms: dict[str, dict] = {}
  with par.options(
    backend="cuda" if cuda else "multicore", num_threads=threads, device_threshold=1, device_fallback="error"
  ):
    s_in = par.to_device(nest_buf, backend="cuda") if cuda else nest_buf

    def _pk_struct():
      before = CudaDevice.get().launches if cuda else 0
      out = json_structural_index(s_in)
      if cuda and CudaDevice.get().launches <= before:
        raise AssertionError("json_structural_index did not launch a CUDA kernel")
      return out

    _record(
      struct_arms,
      "Parakeet (structural scan)",
      _pk_struct,
      check=_check_struct,
      n_bytes=len(nest_raw),
      n_records=cfg["nested_records"],
      arm_sync=sync,
    )

  if not parakeet_only_mode():
    if cuda:
      import cupy as cp

      cp_buf = cp.asarray(nest_buf)

      def _cp_struct():
        return structural_index_xp(cp_buf, cp)

      _record(
        struct_arms,
        "CuPy (vectorized)",
        _cp_struct,
        check=_check_struct,
        n_bytes=len(nest_raw),
        n_records=cfg["nested_records"],
        arm_sync=sync,
      )
    else:
      _record(
        struct_arms,
        "NumPy (vectorized)",
        lambda: structural_index_numpy(nest_buf),
        check=_check_struct,
        n_bytes=len(nest_raw),
        n_records=cfg["nested_records"],
      )

    try:
      import torch

      if not cuda:
        torch.set_num_threads(threads)
      t_sync = torch.cuda.synchronize if cuda else None
      t_buf = torch.as_tensor(nest_buf, device=device)

      def _tc_struct():
        n = t_buf.shape[0]
        idx = torch.arange(n, dtype=torch.int64, device=t_buf.device)
        non_bs = torch.where(t_buf != 92, idx, torch.tensor(-1, dtype=torch.int64, device=t_buf.device))
        last_non_bs = torch.cummax(non_bs, dim=0).values
        bs_run = idx - last_non_bs
        escaped = torch.zeros(n, dtype=torch.bool, device=t_buf.device)
        escaped[1:] = (bs_run[:-1] & 1) == 1
        is_quote = (t_buf == 34) & (~escaped)
        quote_parity = (torch.cumsum(is_quote.to(torch.int32), dim=0) & 1) != 0
        outside = (~quote_parity) & (~is_quote)
        delta = ((t_buf == 123) | (t_buf == 91)).to(torch.int32) - ((t_buf == 125) | (t_buf == 93)).to(torch.int32)
        depth = torch.cumsum(torch.where(outside, delta, torch.zeros_like(delta)), dim=0, dtype=torch.int32)
        is_struct = outside & (
          (t_buf == 123) | (t_buf == 125) | (t_buf == 91) | (t_buf == 93) | (t_buf == 58) | (t_buf == 44)
        )
        return torch.nonzero(is_struct, as_tuple=False).reshape(-1), depth

      _record(
        struct_arms,
        "PyTorch (CUDA vectorized)" if cuda else "PyTorch (vectorized)",
        _tc_struct,
        check=_check_struct,
        n_bytes=len(nest_raw),
        n_records=cfg["nested_records"],
        arm_sync=t_sync,
      )
    except ImportError:
      pass

    try:
      import jax
      import jax.numpy as jnp

      jax.config.update("jax_enable_x64", True)
      jdev = jax.devices("gpu" if cuda else "cpu")[0]
      j_buf = jax.device_put(nest_buf, jdev)

      n_struct_ref = int(ref_spos.shape[0])

      @jax.jit
      def _jx_struct(b):
        n = b.shape[0]
        idx = jnp.arange(n, dtype=jnp.int64)
        non_bs = jnp.where(b != 92, idx, jnp.int64(-1))
        last_non_bs = jax.lax.associative_scan(jnp.maximum, non_bs)
        bs_run = idx - last_non_bs
        escaped = jnp.concatenate((jnp.zeros(1, dtype=jnp.bool_), (bs_run[:-1] & 1) == 1))
        is_quote = (b == 34) & (~escaped)
        quote_parity = (jnp.cumsum(is_quote.astype(jnp.int32)) & 1) != 0
        outside = (~quote_parity) & (~is_quote)
        delta = ((b == 123) | (b == 91)).astype(jnp.int32) - ((b == 125) | (b == 93)).astype(jnp.int32)
        depth = jnp.cumsum(jnp.where(outside, delta, jnp.int32(0)), dtype=jnp.int32)
        is_struct = outside & ((b == 123) | (b == 125) | (b == 91) | (b == 93) | (b == 58) | (b == 44))
        spos = jnp.flatnonzero(is_struct, size=n_struct_ref)
        return spos, depth

      def _run_jx_struct():
        return jax.block_until_ready(_jx_struct(j_buf))

      _record(
        struct_arms,
        "JAX (jit associative_scan)",
        _run_jx_struct,
        check=_check_struct,
        n_bytes=len(nest_raw),
        n_records=cfg["nested_records"],
      )
    except ImportError:
      pass

    if not cuda:
      try:
        import numba

        numba.set_num_threads(threads)

        @numba.njit
        def _nb_struct(b):
          n = b.shape[0]
          depth = np.empty(n, dtype=np.int32)
          spos = np.empty(n, dtype=np.int64)
          in_str = False
          bs_odd = False
          d = np.int32(0)
          cnt = np.int64(0)
          for i in range(n):
            c = b[i]
            if in_str:
              if c == 92:
                bs_odd = not bs_odd
              elif c == 34 and not bs_odd:
                in_str = False
                bs_odd = False
              else:
                bs_odd = False
              depth[i] = d
            else:
              if c == 34:
                in_str = True
                bs_odd = False
                depth[i] = d
              else:
                if c == 123 or c == 91:
                  d += np.int32(1)
                  spos[cnt] = i
                  cnt += 1
                elif c == 125 or c == 93:
                  d -= np.int32(1)
                  spos[cnt] = i
                  cnt += 1
                elif c == 58 or c == 44:
                  spos[cnt] = i
                  cnt += 1
                depth[i] = d
          return spos[:cnt], depth

        _record(
          struct_arms,
          "Numba (serial scan)",
          lambda: _nb_struct(nest_buf),
          check=_check_struct,
          n_bytes=len(nest_raw),
          n_records=cfg["nested_records"],
        )
      except ImportError:
        pass

  # -----------------------------------------------------------------------
  # 2. Stage 2: End-to-End NDJSON Log -> Typed Columns
  # -----------------------------------------------------------------------
  nd_arms: dict[str, dict] = {}
  with par.options(
    backend="cuda" if cuda else "multicore", num_threads=threads, device_threshold=1, device_fallback="error"
  ):
    nd_in = par.to_device(nd_buf, backend="cuda") if cuda else nd_buf

    def _pk_ndjson():
      before = CudaDevice.get().launches if cuda else 0
      out = parse_ndjson_numeric_columns(nd_in)
      if cuda and CudaDevice.get().launches <= before:
        raise AssertionError("parse_ndjson_numeric_columns did not launch a CUDA kernel")
      return out

    _record(
      nd_arms,
      "Parakeet (parallel line parse)",
      _pk_ndjson,
      check=_check_ndjson,
      n_bytes=len(nd_raw),
      n_records=cfg["ndjson_records"],
      arm_sync=sync,
    )

  if not parakeet_only_mode():
    if cuda:
      import cupy as cp

      raw_fn = cp.RawKernel(_NDJSON_CUPY_RAW_SRC, "parse_ndjson_raw")
      cp_nd = cp.asarray(nd_buf)

      def _cp_raw_ndjson():
        nl = cp.flatnonzero(cp_nd == 10).astype(cp.int64)
        n_lines = int(nl.shape[0])
        ids = cp.empty(n_lines, dtype=cp.int64)
        lats = cp.empty(n_lines, dtype=cp.float64)
        oks = cp.empty(n_lines, dtype=cp.bool_)
        blk = 256
        grd = (n_lines + blk - 1) // blk
        raw_fn((grd,), (blk,), (cp_nd, nl, np.int64(n_lines), ids, lats, oks))
        return ids, lats, oks

      _record(
        nd_arms,
        "CuPy RawKernel (parallel line parse)",
        _cp_raw_ndjson,
        check=_check_ndjson,
        n_bytes=len(nd_raw),
        n_records=cfg["ndjson_records"],
        arm_sync=sync,
      )
      try:
        import cudf

        def _cudf_ndjson():
          df = cudf.read_json(io.BytesIO(nd_raw), lines=True)
          return df["id"].to_cupy(), df["latency"].to_cupy(), df["ok"].to_cupy()

        _record(
          nd_arms,
          "cuDF (GPU read_json)",
          _cudf_ndjson,
          check=_check_ndjson,
          n_bytes=len(nd_raw),
          n_records=cfg["ndjson_records"],
          arm_sync=sync,
        )
      except ImportError:
        pass
    else:
      _record(
        nd_arms,
        "Python (json.loads)",
        lambda: _python_ndjson_columns(nd_raw),
        check=_check_ndjson,
        n_bytes=len(nd_raw),
        n_records=cfg["ndjson_records"],
      )
      try:
        import orjson

        def _orjson_ndjson():
          recs = [orjson.loads(line) for line in nd_raw.splitlines()]
          return (
            np.array([r["id"] for r in recs], dtype=np.int64),
            np.array([r["latency"] for r in recs], dtype=np.float64),
            np.array([r["ok"] for r in recs], dtype=np.bool_),
          )

        _record(
          nd_arms,
          "orjson (loads)",
          _orjson_ndjson,
          check=_check_ndjson,
          n_bytes=len(nd_raw),
          n_records=cfg["ndjson_records"],
        )
      except ImportError:
        pass
      try:
        import pandas as pd

        def _pd_ndjson():
          df = pd.read_json(io.BytesIO(nd_raw), lines=True)
          return df["id"].to_numpy(), df["latency"].to_numpy(), df["ok"].to_numpy()

        _record(
          nd_arms,
          "pandas (read_json)",
          _pd_ndjson,
          check=_check_ndjson,
          n_bytes=len(nd_raw),
          n_records=cfg["ndjson_records"],
        )
      except ImportError:
        pass
      try:
        import pyarrow.json as pa_json

        def _pa_ndjson():
          tbl = pa_json.read_json(io.BytesIO(nd_raw))
          return tbl["id"].to_numpy(), tbl["latency"].to_numpy(), tbl["ok"].to_numpy()

        _record(
          nd_arms,
          "PyArrow (read_json)",
          _pa_ndjson,
          check=_check_ndjson,
          n_bytes=len(nd_raw),
          n_records=cfg["ndjson_records"],
        )
      except ImportError:
        pass
      try:
        import polars as pl

        def _pl_ndjson():
          df = pl.read_ndjson(io.BytesIO(nd_raw))
          return df["id"].to_numpy(), df["latency"].to_numpy(), df["ok"].to_numpy()

        _record(
          nd_arms,
          "Polars (read_ndjson)",
          _pl_ndjson,
          check=_check_ndjson,
          n_bytes=len(nd_raw),
          n_records=cfg["ndjson_records"],
        )
      except ImportError:
        pass
      try:
        import numba

        numba.set_num_threads(threads)

        @numba.njit(parallel=True)
        def _nb_ndjson(b):
          nl = np.flatnonzero(b == 10)
          n_lines = nl.shape[0]
          ids = np.empty(n_lines, dtype=np.int64)
          lats = np.empty(n_lines, dtype=np.float64)
          oks = np.empty(n_lines, dtype=np.bool_)
          for line_i in numba.prange(n_lines):
            start = np.int64(0) if line_i == 0 else nl[line_i - 1] + 1
            end = nl[line_i]
            in_str = 0
            bs_odd = 0
            field_idx = 0
            val_id = np.int64(0)
            val_lat = np.float64(0.0)
            val_ok = False
            p = start
            while p < end:
              c = b[p]
              if in_str == 1:
                if c == 92:
                  bs_odd = 1 - bs_odd
                elif c == 34 and bs_odd == 0:
                  in_str = 0
                  bs_odd = 0
                else:
                  bs_odd = 0
              else:
                if c == 34:
                  in_str = 1
                  bs_odd = 0
                elif c == 58:
                  p += 1
                  while p < end and (b[p] == 32 or b[p] == 9):
                    p += 1
                  if field_idx == 0:
                    sign = np.int64(1)
                    if p < end and b[p] == 45:
                      sign = np.int64(-1)
                      p += 1
                    acc = np.int64(0)
                    while p < end and 48 <= b[p] <= 57:
                      acc = acc * 10 + np.int64(b[p] - 48)
                      p += 1
                    val_id = sign * acc
                  elif field_idx == 1:
                    if p < end and b[p] == 34:
                      p += 1
                      while p < end:
                        ch = b[p]
                        if ch == 34:
                          p += 1
                          break
                        if ch == 92 and (p + 1) < end:
                          p += 2
                        else:
                          p += 1
                  elif field_idx == 2:
                    sf = 1.0
                    if p < end and b[p] == 45:
                      sf = -1.0
                      p += 1
                    whole = 0.0
                    while p < end and 48 <= b[p] <= 57:
                      whole = whole * 10.0 + float(b[p] - 48)
                      p += 1
                    frac = 0.0
                    sc = 0.1
                    if p < end and b[p] == 46:
                      p += 1
                      while p < end and 48 <= b[p] <= 57:
                        frac += float(b[p] - 48) * sc
                        sc *= 0.1
                        p += 1
                    val_lat = sf * (whole + frac)
                  elif field_idx == 3:
                    val_ok = p < end and b[p] == 116
                    while p < end and b[p] != 44 and b[p] != 125:
                      p += 1
                  field_idx += 1
                  continue
              p += 1
            ids[line_i] = val_id
            lats[line_i] = val_lat
            oks[line_i] = val_ok
          return ids, lats, oks

        _record(
          nd_arms,
          "Numba (parallel)",
          lambda: _nb_ndjson(nd_buf),
          check=_check_ndjson,
          n_bytes=len(nd_raw),
          n_records=cfg["ndjson_records"],
        )
      except ImportError:
        pass

  # -----------------------------------------------------------------------
  # 3. Stage 1 + 2: Nested JSON Array Extraction (arbitrary key order)
  # -----------------------------------------------------------------------
  nest_arms: dict[str, dict] = {}
  with par.options(
    backend="cuda" if cuda else "multicore", num_threads=threads, device_threshold=1, device_fallback="error"
  ):
    ns_in = par.to_device(nest_buf, backend="cuda") if cuda else nest_buf

    def _pk_nested():
      before = CudaDevice.get().launches if cuda else 0
      out = parse_nested_json_array(ns_in)
      if cuda and CudaDevice.get().launches <= before:
        raise AssertionError("parse_nested_json_array did not launch a CUDA kernel")
      return out

    _record(
      nest_arms,
      "Parakeet (structural index + parse)",
      _pk_nested,
      check=_check_nested,
      n_bytes=len(nest_raw),
      n_records=cfg["nested_records"],
      arm_sync=sync,
    )

  if not parakeet_only_mode():
    _record(
      nest_arms,
      "Python (json.loads + extract)",
      lambda: _python_nested_extract(nest_raw),
      check=_check_nested,
      n_bytes=len(nest_raw),
      n_records=cfg["nested_records"],
    )
    try:
      import orjson

      def _orjson_nested():
        objs = orjson.loads(nest_raw)
        return (
          np.array([o["user"]["id"] for o in objs], dtype=np.int64),
          np.array([o["metrics"]["score"] for o in objs], dtype=np.float64),
        )

      _record(
        nest_arms,
        "orjson (loads + extract)",
        _orjson_nested,
        check=_check_nested,
        n_bytes=len(nest_raw),
        n_records=cfg["nested_records"],
      )
    except ImportError:
      pass
    if not cuda:
      try:
        import pandas as pd

        def _pd_nested():
          df = pd.json_normalize(json.loads(nest_raw))
          return df["user.id"].to_numpy(dtype=np.int64), df["metrics.score"].to_numpy(dtype=np.float64)

        _record(
          nest_arms,
          "pandas (json_normalize)",
          _pd_nested,
          check=_check_nested,
          n_bytes=len(nest_raw),
          n_records=cfg["nested_records"],
        )
      except ImportError:
        pass

  mb_nd = len(nd_raw) / (1024.0 * 1024.0)
  mb_nest = len(nest_raw) / (1024.0 * 1024.0)
  return {
    "workloads": {
      "structural_index": {
        "label": f"JSON structural indexing ({mb_nest:.1f} MB, {cfg['nested_records']:,} nested objects)",
        "arms": struct_arms,
      },
      "ndjson_columns": {
        "label": f"NDJSON log to typed columns ({mb_nd:.1f} MB, {cfg['ndjson_records']:,} records)",
        "arms": nd_arms,
      },
      "nested_json": {
        "label": f"Nested JSON array extraction ({mb_nest:.1f} MB, {cfg['nested_records']:,} records)",
        "arms": nest_arms,
      },
    }
  }


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
  parser.add_argument("--scale", choices=tuple(SCALE_CONFIGS), default="default")
  parser.add_argument("--threads", type=int, default=4)
  parser.add_argument("--repeats", type=int, default=5)
  parser.add_argument("--json", type=Path, required=True)
  args = parser.parse_args()
  write_json(args.json, run(args.device, args.threads, args.repeats, scale=args.scale))
