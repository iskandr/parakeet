"""Benchmark 100k-read CIGAR geometry, multi-locus projection, base decoding, and BAM aux tag extraction (#869).

Compares Parakeet (compiled ``multicore`` default & ``blas=False``, plus 1T ``c``)
against matched Numba (``@njit(parallel=True)`` and ``@njit``) and pure-Python
reference implementations performing the exact same computations and producing
verified bit-identical outputs.

Usage::

    python -m benchmarks.cigar_walk --reads 100000 --loci 32 --threads 8 --json out.json
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import struct
import time
from pathlib import Path
from typing import Any

import numpy as np

import parakeet as par
from benchmarks.harness import parakeet_only_mode, time_first_call
from parakeet.alignment import (
  AlignmentBatch,
  cigar_geometry,
  decode_bases,
  float_tag,
  integer_tag,
  project_loci,
  string_tag,
)
from parakeet.ragged import RaggedArray

_BASES = "=ACMGRSVTWYHKDBN"
_CODE_TO_ASCII = np.frombuffer(_BASES.encode("ascii"), dtype=np.uint8).copy()


def _time_fn(fn, repeats: int) -> dict[str, Any]:
  out, first_s, compilation = time_first_call(fn)
  if first_s <= 2.0:
    fn()
  eff_rep = max(1, int(repeats))
  samples: list[float] = []
  while len(samples) < eff_rep:
    t0 = time.perf_counter()
    fn()
    dt = time.perf_counter() - t0
    samples.append(dt * 1e3)
    if len(samples) == 1:
      if dt > 10.0:
        eff_rep = 1
      elif dt > 2.0:
        eff_rep = min(eff_rep, 2)
  samples.sort()
  med = statistics.median(samples)
  q1 = samples[len(samples) // 4]
  q3 = samples[(3 * len(samples)) // 4]
  return {
    "first_call_compilation": compilation,
    "first_call_s": round(first_s, 4),
    "min_ms": round(samples[0], 4),
    "median_ms": round(med, 4),
    "iqr_ms": round(q3 - q1, 4),
    "samples_ms": [round(x, 4) for x in samples],
    "_out": out,
  }


def make_synthetic_cigar_dataset(
  n_reads: int = 100_000,
  n_loci: int = 32,
  seed: int = 42,
) -> tuple[AlignmentBatch, np.ndarray, np.ndarray, np.ndarray]:
  """Build a deterministic realistic spliced/indel alignment batch + multi-locus query table."""
  rng = np.random.default_rng(seed)
  # 4 realistic CIGAR templates (all consume 100 bp of query, mixing S/M/I/D/N ops):
  # T0: 5S 45M 1I 44M 5S               (ref span 89)
  # T1: 30M 1D 20M 500N 50M            (ref span 601)
  # T2: 100M                           (ref span 100)
  # T3: 4S 20M 2I 30M 2D 40M 4S        (ref span 92)
  templates = [
    [(4, 5), (0, 45), (1, 1), (0, 44), (4, 5)],
    [(0, 30), (2, 1), (0, 20), (3, 500), (0, 50)],
    [(0, 100)],
    [(4, 4), (0, 20), (1, 2), (0, 30), (2, 2), (0, 40), (4, 4)],
  ]
  tpl_words = [np.array([(w << 4) | op for op, w in t], dtype=np.uint32) for t in templates]
  tpl_lens = np.array([len(w) for w in tpl_words], dtype=np.int64)

  choice = rng.integers(0, len(templates), size=n_reads)
  cigar_counts = tpl_lens[choice]
  cigar_offs = np.empty(n_reads + 1, dtype=np.int64)
  cigar_offs[0] = 0
  np.cumsum(cigar_counts, out=cigar_offs[1:])
  cigar_vals = np.empty(int(cigar_offs[-1]), dtype=np.uint32)
  for t_idx, words in enumerate(tpl_words):
    mask = np.nonzero(choice == t_idx)[0]
    if mask.size == 0:
      continue
    starts = cigar_offs[mask]
    for j, w in enumerate(words):
      cigar_vals[starts + j] = w

  # 100 bp reads -> 50 packed bytes per read (valid 4-bit ACGT codes {1, 2, 4, 8})
  read_len = 100
  packed_per_read = read_len // 2
  acgt = np.array([1, 2, 4, 8], dtype=np.uint8)
  hi = acgt[rng.integers(0, 4, size=n_reads * packed_per_read)]
  lo = acgt[rng.integers(0, 4, size=n_reads * packed_per_read)]
  seq_vals = ((hi << np.uint8(4)) | lo).astype(np.uint8)
  seq_offs = np.arange(n_reads + 1, dtype=np.int64) * packed_per_read
  lengths = np.full(n_reads, read_len, dtype=np.int64)
  qual_vals = rng.integers(20, 41, size=n_reads * read_len, dtype=np.uint8)
  qual_offs = np.arange(n_reads + 1, dtype=np.int64) * read_len

  # Distribute reads over 4 windows across 2 chromosomes so loci hit ~5-15% of reads
  chrom_id = rng.integers(0, 2, size=n_reads, dtype=np.int32)
  pos = rng.integers(1000, 3000, size=n_reads, dtype=np.int64)
  mapq = rng.integers(20, 61, size=n_reads, dtype=np.uint8)
  flag = np.zeros(n_reads, dtype=np.uint16)

  # Build compact BAM v1 binary auxiliary records (NM:C, AS:f, RG:Z:libK) across all reads
  aux_templates: list[bytes] = []
  for k in range(16):
    rec = (
      b"NMC"
      + struct.pack("<B", k % 6)
      + b"ASf"
      + struct.pack("<f", 95.0 - 0.5 * k)
      + b"RGZ"
      + f"lib{k % 4}\x00".encode("ascii")
    )
    aux_templates.append(rec)
  aux_choice = rng.integers(0, len(aux_templates), size=n_reads)
  aux_lens = np.array([len(aux_templates[k]) for k in range(len(aux_templates))], dtype=np.int64)[aux_choice]
  aux_offs = np.empty(n_reads + 1, dtype=np.int64)
  aux_offs[0] = 0
  np.cumsum(aux_lens, out=aux_offs[1:])
  # Same-length templates allow vectorized construction; handle general lengths cleanly
  aux_buf = bytearray(int(aux_offs[-1]))
  mv = memoryview(aux_buf)
  for k, rec in enumerate(aux_templates):
    idxs = np.nonzero(aux_choice == k)[0]
    rlen = len(rec)
    for r in idxs:
      s0 = int(aux_offs[r])
      mv[s0 : s0 + rlen] = rec
  mv.release()
  aux_vals = np.frombuffer(aux_buf, dtype=np.uint8).copy()

  batch = AlignmentBatch(
    chrom_id=chrom_id,
    pos=pos,
    mapq=mapq,
    flag=flag,
    tlen=np.zeros(n_reads, dtype=np.int64),
    rnext=np.full(n_reads, -1, dtype=np.int32),
    pnext=np.full(n_reads, -1, dtype=np.int64),
    cigar=RaggedArray(cigar_vals, cigar_offs),
    seq=RaggedArray(seq_vals, seq_offs),
    lengths=lengths,
    qual=RaggedArray(qual_vals, qual_offs),
    references=("chr1", "chr2"),
    has_seq=np.ones(n_reads, dtype=np.bool_),
    has_qual=np.ones(n_reads, dtype=np.bool_),
    aux=RaggedArray(aux_vals, aux_offs),
  )

  # Loci: mix of SNV (width 1), 3bp deletion (width 3), and zero-width insertion (width 0)
  loc_chrom = (np.arange(n_loci, dtype=np.int32) % 2).astype(np.int32)
  loc_start = np.linspace(1050, 2950, n_loci, dtype=np.int64)
  widths = np.array([1, 0, 3, 1], dtype=np.int64)[np.arange(n_loci) % 4]
  loc_end = loc_start + widths
  return batch, loc_chrom, loc_start, loc_end


def run_cigar_parakeet(
  batch: AlignmentBatch,
  loc_chrom: np.ndarray,
  loc_start: np.ndarray,
  loc_end: np.ndarray,
) -> tuple[np.ndarray, ...]:
  geom = cigar_geometry(batch.geometry)
  proj = project_loci(geom, loc_chrom, loc_start, loc_end)
  bases = decode_bases(batch.geometry, proj.read_idx, proj.query_start, proj.query_end)
  return (
    proj.locus_idx,
    proj.read_idx,
    proj.query_start,
    proj.query_end,
    proj.has_left_anchor,
    proj.has_right_anchor,
    proj.spans_deletion,
    proj.spans_splice,
    proj.overlaps_only_splice,
    proj.has_insertion,
    bases.values,
  )


def run_aux_parakeet(batch: AlignmentBatch) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
  nm, nm_v = integer_tag(batch, "NM")
  as_val, as_v = float_tag(batch, "AS")
  rg, rg_v = string_tag(batch, "RG")
  return np.where(nm_v, nm, -1), np.where(as_v, as_val, np.nan), rg.offsets, rg.values


def _run_cigar_python(
  batch: AlignmentBatch,
  loc_chrom: np.ndarray,
  loc_start: np.ndarray,
  loc_end: np.ndarray,
) -> tuple[np.ndarray, ...]:
  """Pure-Python reference computing the exact same CIGAR geometry, multi-locus projection, and base decoding."""
  cigar_v = batch.cigar.values
  cigar_o = batch.cigar.offsets
  seq_v = batch.seq.values
  seq_o = batch.seq.offsets
  chrom = batch.chrom_id
  pos = batch.pos
  flag = batch.flag
  lengths = batch.lengths
  n = len(batch)
  nl = len(loc_start)
  out_loc: list[int] = []
  out_read: list[int] = []
  out_qs: list[int] = []
  out_qe: list[int] = []
  out_hla: list[bool] = []
  out_hra: list[bool] = []
  out_sdel: list[bool] = []
  out_sjnc: list[bool] = []
  out_only_jnc: list[bool] = []
  out_hins: list[bool] = []
  out_bases = bytearray()
  for row in range(n):
    if (int(flag[row]) & 4) != 0 or int(chrom[row]) < 0 or int(pos[row]) < 0:
      continue
    s, e = int(cigar_o[row]), int(cigar_o[row + 1])
    if s >= e:
      continue
    ref = int(pos[row])
    q = 0
    first_aq = -1
    last_aq = 0
    blks: list[tuple[int, int, int, int]] = []
    jncs: list[tuple[int, int, int]] = []
    dels: list[tuple[int, int, int]] = []
    inss: list[tuple[int, int, int]] = []
    for idx in range(s, e):
      word = int(cigar_v[idx])
      op = word & 15
      w = word >> 4
      if op in (0, 7, 8):
        if first_aq < 0:
          first_aq = q
        blks.append((ref, ref + w, q, q + w))
        ref += w
        q += w
        last_aq = q
      elif op == 1:
        if first_aq < 0:
          first_aq = q
        inss.append((ref, q, q + w))
        q += w
        last_aq = q
      elif op == 2:
        dels.append((ref, ref + w, q))
        ref += w
      elif op == 3:
        jncs.append((ref, ref + w, q))
        ref += w
      elif op == 4:
        q += w
    if first_aq < 0:
      first_aq = 0
    rs, re = int(pos[row]), ref
    if not (re > rs or blks or inss):
      continue
    rc = int(chrom[row])
    rlen = int(lengths[row])
    so = int(seq_o[row])
    for li in range(nl):
      if int(loc_chrom[li]) != rc:
        continue
      ls, le = int(loc_start[li]), int(loc_end[li])
      if ls == le:
        if not (rs <= ls <= re):
          continue
        hla = hra = blk_hit = False
        q_pos = -1
        for brs, bre, bqs, _ in blks:
          if brs < ls:
            hla = True
          if bre > ls:
            hra = True
          if brs <= ls <= bre:
            q_pos = bqs + (ls - brs)
            blk_hit = True
        sdel = False
        for drs, dre, dq in dels:
          if drs < ls < dre:
            sdel = True
            if q_pos < 0:
              q_pos = dq
        sjnc = strictly_in_jnc = False
        for jrs, jre, jq in jncs:
          if jrs <= ls <= jre:
            sjnc = True
            if jrs < ls < jre:
              strictly_in_jnc = True
              if q_pos < 0:
                q_pos = jq
        hins = False
        qs = qe = q_pos
        for rp, iqs, iqe in inss:
          if rp == ls:
            hins = True
            qs, qe = iqs, iqe
            break
        only_jnc = strictly_in_jnc and (not blk_hit) and (not sdel) and (not hins)
      else:
        if not (rs < le and re > ls):
          continue
        hla = rs <= ls
        hra = re >= le
        qs, qe = first_aq, last_aq
        fs = fe = any_blk = False
        for brs, bre, bqs, _ in blks:
          if brs < le and bre > ls:
            any_blk = True
          if brs <= ls < bre:
            qs = bqs + (ls - brs)
            fs = True
          if brs < le <= bre:
            qe = bqs + (le - brs)
            fe = True
        sdel = False
        for drs, dre, dq in dels:
          if drs < le and dre > ls:
            sdel = True
          if not fs and drs <= ls < dre:
            qs = dq
            fs = True
          if not fe and drs < le <= dre:
            qe = dq
            fe = True
        sjnc = False
        for jrs, jre, jq in jncs:
          if jrs < le and jre > ls:
            sjnc = True
          if not fs and jrs <= ls < jre:
            qs = jq
            fs = True
          if not fe and jrs < le <= jre:
            qe = jq
            fe = True
        hins = any(ls < rp < le for rp, _, _ in inss)
        only_jnc = sjnc and (not any_blk) and (not sdel)
      out_loc.append(li)
      out_read.append(row)
      out_qs.append(qs)
      out_qe.append(qe)
      out_hla.append(hla)
      out_hra.append(hra)
      out_sdel.append(sdel)
      out_sjnc.append(sjnc)
      out_only_jnc.append(only_jnc)
      out_hins.append(hins)
      cqs = max(0, qs)
      cqe = min(rlen, qe)
      for qq in range(cqs, cqe):
        wd = int(seq_v[so + (qq >> 1)])
        code = ((wd >> 4) & 15) if (qq & 1) == 0 else (wd & 15)
        out_bases.append(int(_CODE_TO_ASCII[code]))
  return (
    np.asarray(out_loc, dtype=np.int64),
    np.asarray(out_read, dtype=np.int64),
    np.asarray(out_qs, dtype=np.int64),
    np.asarray(out_qe, dtype=np.int64),
    np.asarray(out_hla, dtype=np.bool_),
    np.asarray(out_hra, dtype=np.bool_),
    np.asarray(out_sdel, dtype=np.bool_),
    np.asarray(out_sjnc, dtype=np.bool_),
    np.asarray(out_only_jnc, dtype=np.bool_),
    np.asarray(out_hins, dtype=np.bool_),
    np.frombuffer(out_bases, dtype=np.uint8).copy(),
  )


def _run_aux_python(batch: AlignmentBatch) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
  assert batch.aux is not None
  vals = bytes(batch.aux.values)
  offs = batch.aux.offsets
  n = len(batch)
  nm = np.full(n, -1, dtype=np.int64)
  as_v = np.full(n, np.nan, dtype=np.float64)
  rg_lens = np.zeros(n, dtype=np.int64)
  rg_buf = bytearray()
  for row in range(n):
    p = int(offs[row])
    end = int(offs[row + 1])
    while p + 3 <= end:
      tag = vals[p : p + 2]
      vt = vals[p + 2]
      p += 3
      if vt in (65, 99, 67):
        sz = 1
      elif vt in (115, 83):
        sz = 2
      elif vt in (105, 73, 102):
        sz = 4
      elif vt == 100:
        sz = 8
      elif vt in (90, 72):
        q = vals.find(b"\x00", p, end)
        if q < 0:
          break
        sz = (q - p) + 1
      elif vt == 66:
        if p + 5 > end:
          break
        sub = vals[p]
        cnt = struct.unpack_from("<I", vals, p + 1)[0]
        esz = 1 if sub in (99, 67) else (2 if sub in (115, 83) else 4)
        sz = 5 + cnt * esz
      else:
        break
      if tag == b"NM" and vt == 67:
        nm[row] = vals[p]
      elif tag == b"AS" and vt == 102:
        as_v[row] = struct.unpack_from("<f", vals, p)[0]
      elif tag == b"RG" and vt == 90:
        rg_lens[row] = sz - 1
        rg_buf.extend(vals[p : p + sz - 1])
      p += sz
  rg_offs = np.empty(n + 1, dtype=np.int64)
  rg_offs[0] = 0
  np.cumsum(rg_lens, out=rg_offs[1:])
  return nm, as_v, rg_offs, np.frombuffer(rg_buf, dtype=np.uint8).copy()


def _build_numba_arms(parallel: bool):
  import numba

  prange = numba.prange if parallel else range

  @numba.njit(parallel=parallel)
  def _nb_cigar_p1(chrom_id, pos, flag, cigar_vals, cigar_offs):
    n = len(pos)
    ref_start = np.full(n, -1, dtype=np.int64)
    ref_end = np.full(n, -1, dtype=np.int64)
    aln_qs = np.zeros(n, dtype=np.int64)
    aln_qe = np.zeros(n, dtype=np.int64)
    n_blk = np.zeros(n, dtype=np.int64)
    n_jnc = np.zeros(n, dtype=np.int64)
    n_del = np.zeros(n, dtype=np.int64)
    n_ins = np.zeros(n, dtype=np.int64)
    for row in prange(n):
      s = cigar_offs[row]
      e = cigar_offs[row + 1]
      if s >= e:
        continue
      mapped = (int(flag[row]) & 4) == 0 and int(chrom_id[row]) >= 0 and pos[row] >= 0
      ref = pos[row]
      q = 0
      first_aq = -1
      last_aq = 0
      nb = nj = nd = ni = 0
      for idx in range(s, e):
        w = cigar_vals[idx]
        op = int(w & np.uint32(15))
        width = int(w >> np.uint32(4))
        if op == 0 or op == 7 or op == 8:
          if first_aq < 0:
            first_aq = q
          q += width
          last_aq = q
          if mapped:
            ref += width
            nb += 1
        elif op == 1:
          if first_aq < 0:
            first_aq = q
          q += width
          last_aq = q
          if mapped:
            ni += 1
        elif op == 2:
          if mapped:
            ref += width
            nd += 1
        elif op == 3:
          if mapped:
            ref += width
            nj += 1
        elif op == 4:
          q += width
      if first_aq >= 0:
        aln_qs[row] = first_aq
        aln_qe[row] = last_aq
      if mapped and (ref > pos[row] or nb > 0 or ni > 0):
        ref_start[row] = pos[row]
        ref_end[row] = ref
      n_blk[row] = nb
      n_jnc[row] = nj
      n_del[row] = nd
      n_ins[row] = ni
    return ref_start, ref_end, aln_qs, aln_qe, n_blk, n_jnc, n_del, n_ins

  @numba.njit(parallel=parallel)
  def _nb_cigar_p2(chrom_id, pos, flag, cigar_vals, cigar_offs, blk_o, jnc_o, del_o, ins_o):
    n = len(pos)
    blk_rs = np.empty(blk_o[n], dtype=np.int64)
    blk_re = np.empty(blk_o[n], dtype=np.int64)
    blk_qs = np.empty(blk_o[n], dtype=np.int64)
    blk_qe = np.empty(blk_o[n], dtype=np.int64)
    jnc_rs = np.empty(jnc_o[n], dtype=np.int64)
    jnc_re = np.empty(jnc_o[n], dtype=np.int64)
    jnc_q = np.empty(jnc_o[n], dtype=np.int64)
    del_rs = np.empty(del_o[n], dtype=np.int64)
    del_re = np.empty(del_o[n], dtype=np.int64)
    del_q = np.empty(del_o[n], dtype=np.int64)
    ins_rp = np.empty(ins_o[n], dtype=np.int64)
    ins_qs = np.empty(ins_o[n], dtype=np.int64)
    ins_qe = np.empty(ins_o[n], dtype=np.int64)
    for row in prange(n):
      if (int(flag[row]) & 4) != 0 or int(chrom_id[row]) < 0 or pos[row] < 0:
        continue
      ref = pos[row]
      q = 0
      bp = blk_o[row]
      jp = jnc_o[row]
      dp = del_o[row]
      ip = ins_o[row]
      for idx in range(cigar_offs[row], cigar_offs[row + 1]):
        w = cigar_vals[idx]
        op = int(w & np.uint32(15))
        width = int(w >> np.uint32(4))
        if op == 0 or op == 7 or op == 8:
          blk_rs[bp] = ref
          blk_re[bp] = ref + width
          blk_qs[bp] = q
          blk_qe[bp] = q + width
          bp += 1
          ref += width
          q += width
        elif op == 1:
          ins_rp[ip] = ref
          ins_qs[ip] = q
          ins_qe[ip] = q + width
          ip += 1
          q += width
        elif op == 2:
          del_rs[dp] = ref
          del_re[dp] = ref + width
          del_q[dp] = q
          dp += 1
          ref += width
        elif op == 3:
          jnc_rs[jp] = ref
          jnc_re[jp] = ref + width
          jnc_q[jp] = q
          jp += 1
          ref += width
        elif op == 4:
          q += width
    return blk_rs, blk_re, blk_qs, blk_qe, jnc_rs, jnc_re, jnc_q, del_rs, del_re, del_q, ins_rp, ins_qs, ins_qe

  @numba.njit(parallel=parallel)
  def _nb_proj_count(chrom_id, rs, re, lc, ls, le):
    n = len(rs)
    nl = len(ls)
    counts = np.zeros(n, dtype=np.int64)
    for row in prange(n):
      if rs[row] < 0 or re[row] < rs[row]:
        continue
      rc = int(chrom_id[row])
      c = 0
      for li in range(nl):
        if int(lc[li]) != rc:
          continue
        if ls[li] == le[li]:
          if rs[row] <= ls[li] <= re[row]:
            c += 1
        elif rs[row] < le[li] and re[row] > ls[li]:
          c += 1
      counts[row] = c
    return counts

  @numba.njit(parallel=parallel)
  def _nb_proj_fill(
    chrom_id,
    rs_a,
    re_a,
    aqs,
    aqe,
    blk_o,
    blk_rs,
    blk_re,
    blk_qs,
    jnc_o,
    jnc_rs,
    jnc_re,
    jnc_q,
    del_o,
    del_rs,
    del_re,
    del_q,
    ins_o,
    ins_rp,
    ins_qs,
    ins_qe,
    lc,
    ls_a,
    le_a,
    hit_o,
  ):
    n = len(rs_a)
    nl = len(ls_a)
    tot = hit_o[n]
    out_loc = np.empty(tot, dtype=np.int64)
    out_read = np.empty(tot, dtype=np.int64)
    out_qs = np.empty(tot, dtype=np.int64)
    out_qe = np.empty(tot, dtype=np.int64)
    out_hla = np.empty(tot, dtype=np.bool_)
    out_hra = np.empty(tot, dtype=np.bool_)
    out_sdel = np.empty(tot, dtype=np.bool_)
    out_sjnc = np.empty(tot, dtype=np.bool_)
    out_only_jnc = np.empty(tot, dtype=np.bool_)
    out_hins = np.empty(tot, dtype=np.bool_)
    for row in prange(n):
      hp = hit_o[row]
      if hp >= hit_o[row + 1]:
        continue
      rs = rs_a[row]
      re = re_a[row]
      rc = int(chrom_id[row])
      for li in range(nl):
        if int(lc[li]) != rc:
          continue
        ls = ls_a[li]
        le = le_a[li]
        if ls == le:
          if not (rs <= ls <= re):
            continue
          out_loc[hp] = li
          out_read[hp] = row
          hla = hra = blk_hit = False
          q_pos = -1
          for bi in range(blk_o[row], blk_o[row + 1]):
            if blk_rs[bi] < ls:
              hla = True
            if blk_re[bi] > ls:
              hra = True
            if blk_rs[bi] <= ls <= blk_re[bi]:
              q_pos = blk_qs[bi] + (ls - blk_rs[bi])
              blk_hit = True
          sdel = False
          for di in range(del_o[row], del_o[row + 1]):
            if del_rs[di] < ls < del_re[di]:
              sdel = True
              if q_pos < 0:
                q_pos = del_q[di]
          sjnc = strictly_in_jnc = False
          for ji in range(jnc_o[row], jnc_o[row + 1]):
            if jnc_rs[ji] <= ls <= jnc_re[ji]:
              sjnc = True
              if jnc_rs[ji] < ls < jnc_re[ji]:
                strictly_in_jnc = True
                if q_pos < 0:
                  q_pos = jnc_q[ji]
          hins = False
          qs = qe = q_pos
          for ii in range(ins_o[row], ins_o[row + 1]):
            if ins_rp[ii] == ls:
              hins = True
              qs = ins_qs[ii]
              qe = ins_qe[ii]
              break
          out_qs[hp] = qs
          out_qe[hp] = qe
          out_hla[hp] = hla
          out_hra[hp] = hra
          out_sdel[hp] = sdel
          out_sjnc[hp] = sjnc
          out_only_jnc[hp] = strictly_in_jnc and (not blk_hit) and (not sdel) and (not hins)
          out_hins[hp] = hins
          hp += 1
        else:
          if not (rs < le and re > ls):
            continue
          out_loc[hp] = li
          out_read[hp] = row
          hla = rs <= ls
          hra = re >= le
          qs = aqs[row]
          qe = aqe[row]
          fs = fe = any_blk = False
          for bi in range(blk_o[row], blk_o[row + 1]):
            if blk_rs[bi] < le and blk_re[bi] > ls:
              any_blk = True
            if blk_rs[bi] <= ls < blk_re[bi]:
              qs = blk_qs[bi] + (ls - blk_rs[bi])
              fs = True
            if blk_rs[bi] < le <= blk_re[bi]:
              qe = blk_qs[bi] + (le - blk_rs[bi])
              fe = True
          sdel = False
          for di in range(del_o[row], del_o[row + 1]):
            if del_rs[di] < le and del_re[di] > ls:
              sdel = True
            if (not fs) and del_rs[di] <= ls < del_re[di]:
              qs = del_q[di]
              fs = True
            if (not fe) and del_rs[di] < le <= del_re[di]:
              qe = del_q[di]
              fe = True
          sjnc = False
          for ji in range(jnc_o[row], jnc_o[row + 1]):
            if jnc_rs[ji] < le and jnc_re[ji] > ls:
              sjnc = True
            if (not fs) and jnc_rs[ji] <= ls < jnc_re[ji]:
              qs = jnc_q[ji]
              fs = True
            if (not fe) and jnc_rs[ji] < le <= jnc_re[ji]:
              qe = jnc_q[ji]
              fe = True
          hins = False
          for ii in range(ins_o[row], ins_o[row + 1]):
            if ls < ins_rp[ii] < le:
              hins = True
              break
          out_qs[hp] = qs
          out_qe[hp] = qe
          out_hla[hp] = hla
          out_hra[hp] = hra
          out_sdel[hp] = sdel
          out_sjnc[hp] = sjnc
          out_only_jnc[hp] = sjnc and (not any_blk) and (not sdel)
          out_hins[hp] = hins
          hp += 1
    return out_loc, out_read, out_qs, out_qe, out_hla, out_hra, out_sdel, out_sjnc, out_only_jnc, out_hins

  @numba.njit(parallel=parallel)
  def _nb_decode(seq_v, seq_o, ridx, qs, qe, lengths, lut):
    m = len(ridx)
    lens = np.zeros(m, dtype=np.int64)
    for k in prange(m):
      ri = ridx[k]
      a = max(0, qs[k])
      b = min(lengths[ri], qe[k])
      if b > a:
        lens[k] = b - a
    offs = np.empty(m + 1, dtype=np.int64)
    offs[0] = 0
    acc = 0
    for k in range(m):
      acc += lens[k]
      offs[k + 1] = acc
    out = np.empty(acc, dtype=np.uint8)
    for k in prange(m):
      d0 = offs[k]
      d1 = offs[k + 1]
      if d0 >= d1:
        continue
      ri = ridx[k]
      a = max(0, qs[k])
      s0 = seq_o[ri]
      for j in range(d1 - d0):
        q = a + j
        wd = seq_v[s0 + (q >> 1)]
        code = ((wd >> np.uint8(4)) & np.uint8(15)) if (q & 1) == 0 else (wd & np.uint8(15))
        out[d0 + j] = lut[code]
    return out

  @numba.njit(parallel=parallel)
  def _nb_aux_int(aux_vals, aux_offs, t0, t1):
    n = len(aux_offs) - 1
    out = np.empty(n, dtype=np.int64)
    valid = np.empty(n, dtype=np.bool_)
    for row in prange(n):
      out[row] = -1
      valid[row] = False
      p = aux_offs[row]
      end = aux_offs[row + 1]
      while p + 3 <= end:
        b0 = int(aux_vals[p])
        b1 = int(aux_vals[p + 1])
        vt = int(aux_vals[p + 2])
        p += 3
        sz = 0
        if vt == 65 or vt == 99 or vt == 67:
          sz = 1
        elif vt == 115 or vt == 83:
          sz = 2
        elif vt == 105 or vt == 73 or vt == 102:
          sz = 4
        elif vt == 100:
          sz = 8
        elif vt == 90 or vt == 72:
          q = p
          while q < end and aux_vals[q] != 0:
            q += 1
          if q >= end:
            break
          sz = (q - p) + 1
        elif vt == 66:
          if p + 5 > end:
            break
          sub = int(aux_vals[p])
          cnt = (
            int(aux_vals[p + 1])
            | (int(aux_vals[p + 2]) << 8)
            | (int(aux_vals[p + 3]) << 16)
            | (int(aux_vals[p + 4]) << 24)
          )
          esz = 1 if (sub == 99 or sub == 67) else (2 if (sub == 115 or sub == 83) else 4)
          sz = 5 + cnt * esz
        else:
          break
        if p + sz > end:
          break
        if b0 == t0 and b1 == t1 and vt == 67:
          out[row] = int(aux_vals[p])
          valid[row] = True
          break
        p += sz
    return out, valid

  @numba.njit(parallel=parallel)
  def _nb_aux_float(aux_vals, aux_offs, t0, t1):
    n = len(aux_offs) - 1
    bits = np.empty(n, dtype=np.uint32)
    valid = np.empty(n, dtype=np.bool_)
    for row in prange(n):
      bits[row] = np.uint32(0)
      valid[row] = False
      p = aux_offs[row]
      end = aux_offs[row + 1]
      while p + 3 <= end:
        b0 = int(aux_vals[p])
        b1 = int(aux_vals[p + 1])
        vt = int(aux_vals[p + 2])
        p += 3
        sz = 0
        if vt == 65 or vt == 99 or vt == 67:
          sz = 1
        elif vt == 115 or vt == 83:
          sz = 2
        elif vt == 105 or vt == 73 or vt == 102:
          sz = 4
        elif vt == 100:
          sz = 8
        elif vt == 90 or vt == 72:
          q = p
          while q < end and aux_vals[q] != 0:
            q += 1
          if q >= end:
            break
          sz = (q - p) + 1
        elif vt == 66:
          if p + 5 > end:
            break
          sub = int(aux_vals[p])
          cnt = (
            int(aux_vals[p + 1])
            | (int(aux_vals[p + 2]) << 8)
            | (int(aux_vals[p + 3]) << 16)
            | (int(aux_vals[p + 4]) << 24)
          )
          esz = 1 if (sub == 99 or sub == 67) else (2 if (sub == 115 or sub == 83) else 4)
          sz = 5 + cnt * esz
        else:
          break
        if p + sz > end:
          break
        if b0 == t0 and b1 == t1 and vt == 102:
          bits[row] = (
            np.uint32(aux_vals[p])
            | (np.uint32(aux_vals[p + 1]) << np.uint32(8))
            | (np.uint32(aux_vals[p + 2]) << np.uint32(16))
            | (np.uint32(aux_vals[p + 3]) << np.uint32(24))
          )
          valid[row] = True
          break
        p += sz
    return bits, valid

  @numba.njit(parallel=parallel)
  def _nb_aux_str_bounds(aux_vals, aux_offs, t0, t1):
    n = len(aux_offs) - 1
    starts = np.empty(n, dtype=np.int64)
    lens = np.empty(n, dtype=np.int64)
    for row in prange(n):
      starts[row] = 0
      lens[row] = 0
      p = aux_offs[row]
      end = aux_offs[row + 1]
      while p + 3 <= end:
        b0 = int(aux_vals[p])
        b1 = int(aux_vals[p + 1])
        vt = int(aux_vals[p + 2])
        p += 3
        sz = 0
        if vt == 65 or vt == 99 or vt == 67:
          sz = 1
        elif vt == 115 or vt == 83:
          sz = 2
        elif vt == 105 or vt == 73 or vt == 102:
          sz = 4
        elif vt == 100:
          sz = 8
        elif vt == 90 or vt == 72:
          q = p
          while q < end and aux_vals[q] != 0:
            q += 1
          if q >= end:
            break
          sz = (q - p) + 1
        elif vt == 66:
          if p + 5 > end:
            break
          sub = int(aux_vals[p])
          cnt = (
            int(aux_vals[p + 1])
            | (int(aux_vals[p + 2]) << 8)
            | (int(aux_vals[p + 3]) << 16)
            | (int(aux_vals[p + 4]) << 24)
          )
          esz = 1 if (sub == 99 or sub == 67) else (2 if (sub == 115 or sub == 83) else 4)
          sz = 5 + cnt * esz
        else:
          break
        if p + sz > end:
          break
        if b0 == t0 and b1 == t1 and vt == 90:
          starts[row] = p
          lens[row] = sz - 1
          break
        p += sz
    return starts, lens

  @numba.njit(parallel=parallel)
  def _nb_aux_str_copy(aux_vals, starts, dst_offs):
    n = len(starts)
    out = np.empty(dst_offs[n], dtype=np.uint8)
    for row in prange(n):
      d0 = dst_offs[row]
      d1 = dst_offs[row + 1]
      s0 = starts[row]
      for j in range(d1 - d0):
        out[d0 + j] = aux_vals[s0 + j]
    return out

  def run_cigar(batch, lc, ls, le):
    rs, re, aqs, aqe, nb, nj, nd, ni = _nb_cigar_p1(
      batch.chrom_id, batch.pos, batch.flag, batch.cigar.values, batch.cigar.offsets
    )
    n = len(rs)
    blk_o = np.empty(n + 1, dtype=np.int64)
    jnc_o = np.empty(n + 1, dtype=np.int64)
    del_o = np.empty(n + 1, dtype=np.int64)
    ins_o = np.empty(n + 1, dtype=np.int64)
    blk_o[0] = jnc_o[0] = del_o[0] = ins_o[0] = 0
    np.cumsum(nb, out=blk_o[1:])
    np.cumsum(nj, out=jnc_o[1:])
    np.cumsum(nd, out=del_o[1:])
    np.cumsum(ni, out=ins_o[1:])
    blk_rs, blk_re, blk_qs, _blk_qe, jnc_rs, jnc_re, jnc_q, del_rs, del_re, del_q, ins_rp, ins_qs, ins_qe = (
      _nb_cigar_p2(
        batch.chrom_id, batch.pos, batch.flag, batch.cigar.values, batch.cigar.offsets, blk_o, jnc_o, del_o, ins_o
      )
    )
    cnt = _nb_proj_count(batch.chrom_id, rs, re, lc, ls, le)
    hit_o = np.empty(n + 1, dtype=np.int64)
    hit_o[0] = 0
    np.cumsum(cnt, out=hit_o[1:])
    ol, or_, oqs, oqe, hla, hra, sdel, sjnc, only_jnc, hins = _nb_proj_fill(
      batch.chrom_id,
      rs,
      re,
      aqs,
      aqe,
      blk_o,
      blk_rs,
      blk_re,
      blk_qs,
      jnc_o,
      jnc_rs,
      jnc_re,
      jnc_q,
      del_o,
      del_rs,
      del_re,
      del_q,
      ins_o,
      ins_rp,
      ins_qs,
      ins_qe,
      lc,
      ls,
      le,
      hit_o,
    )
    bases = _nb_decode(batch.seq.values, batch.seq.offsets, or_, oqs, oqe, batch.lengths, _CODE_TO_ASCII)
    return ol, or_, oqs, oqe, hla, hra, sdel, sjnc, only_jnc, hins, bases

  def run_aux(batch):
    assert batch.aux is not None
    nm, _ = _nb_aux_int(batch.aux.values, batch.aux.offsets, 78, 77)
    bits, ok = _nb_aux_float(batch.aux.values, batch.aux.offsets, 65, 83)
    vals = np.where(ok, bits.view(np.float32).astype(np.float64), np.nan)
    starts, rg_lens = _nb_aux_str_bounds(batch.aux.values, batch.aux.offsets, 82, 71)
    rg_o = np.empty(len(nm) + 1, dtype=np.int64)
    rg_o[0] = 0
    np.cumsum(rg_lens, out=rg_o[1:])
    rg_v = _nb_aux_str_copy(batch.aux.values, starts, rg_o)
    return nm, vals, rg_o, rg_v

  return run_cigar, run_aux


def run_benchmark(
  *,
  n_reads: int = 100_000,
  n_loci: int = 32,
  threads: int | None = None,
  repeats: int = 7,
  include_python: bool = True,
) -> dict[str, Any]:
  """Run matched CIGAR-walk and BAM aux-tag benchmarks and verify exact output parity."""
  eff_threads = threads or os.cpu_count() or 1
  batch, loc_chrom, loc_start, loc_end = make_synthetic_cigar_dataset(n_reads=n_reads, n_loci=n_loci)

  rows: list[dict[str, Any]] = []

  def _record(task: str, method: str, fn, ref_out=None):
    res = _time_fn(fn, repeats=repeats)
    out = res.pop("_out")
    if ref_out is not None:
      for a, b in zip(out, ref_out, strict=True):
        if np.issubdtype(np.asarray(a).dtype, np.floating):
          np.testing.assert_allclose(a, b, rtol=0.0, atol=0.0, equal_nan=True)
        else:
          np.testing.assert_array_equal(a, b)
    res["task"] = task
    res["method"] = method
    res["reads_per_sec"] = round(n_reads / (res["median_ms"] / 1e3), 1) if res["median_ms"] > 0 else 0.0
    rows.append(res)
    return out

  # Workload 1: CIGAR geometry + multi-locus projection + base decoding
  with par.options(backend="multicore", num_threads=eff_threads, blas=True):
    ref_cigar = _record(
      f"cigar_walk_{n_reads}x{n_loci}",
      f"Parakeet (multicore, {eff_threads}T)",
      lambda: run_cigar_parakeet(batch, loc_chrom, loc_start, loc_end),
    )
  with par.options(backend="multicore", num_threads=eff_threads, blas=False):
    _record(
      f"cigar_walk_{n_reads}x{n_loci}",
      f"Parakeet (multicore, blas=False, {eff_threads}T)",
      lambda: run_cigar_parakeet(batch, loc_chrom, loc_start, loc_end),
      ref_out=ref_cigar,
    )
  with par.options(backend="c", num_threads=1):
    _record(
      f"cigar_walk_{n_reads}x{n_loci}",
      "Parakeet (c, 1T)",
      lambda: run_cigar_parakeet(batch, loc_chrom, loc_start, loc_end),
      ref_out=ref_cigar,
    )

  # Workload 2: BAM v1 binary auxiliary tag extraction (NM + AS + RG)
  with par.options(backend="multicore", num_threads=eff_threads, blas=True):
    ref_aux = _record(
      f"bam_aux_tags_{n_reads}",
      f"Parakeet (multicore, {eff_threads}T)",
      lambda: run_aux_parakeet(batch),
    )
  with par.options(backend="multicore", num_threads=eff_threads, blas=False):
    _record(
      f"bam_aux_tags_{n_reads}",
      f"Parakeet (multicore, blas=False, {eff_threads}T)",
      lambda: run_aux_parakeet(batch),
      ref_out=ref_aux,
    )
  with par.options(backend="c", num_threads=1):
    _record(
      f"bam_aux_tags_{n_reads}",
      "Parakeet (c, 1T)",
      lambda: run_aux_parakeet(batch),
      ref_out=ref_aux,
    )

  if not parakeet_only_mode():
    try:
      import numba

      numba.set_num_threads(eff_threads)
      nb_cigar_p, nb_aux_p = _build_numba_arms(parallel=True)
      nb_cigar_s, nb_aux_s = _build_numba_arms(parallel=False)
      _record(
        f"cigar_walk_{n_reads}x{n_loci}",
        f"Numba (parallel, {eff_threads}T)",
        lambda: nb_cigar_p(batch, loc_chrom, loc_start, loc_end),
        ref_out=ref_cigar,
      )
      _record(
        f"cigar_walk_{n_reads}x{n_loci}",
        "Numba (1T)",
        lambda: nb_cigar_s(batch, loc_chrom, loc_start, loc_end),
        ref_out=ref_cigar,
      )
      _record(
        f"bam_aux_tags_{n_reads}",
        f"Numba (parallel, {eff_threads}T)",
        lambda: nb_aux_p(batch),
        ref_out=ref_aux,
      )
      _record(
        f"bam_aux_tags_{n_reads}",
        "Numba (1T)",
        lambda: nb_aux_s(batch),
        ref_out=ref_aux,
      )
    except ImportError:
      pass

    if include_python and n_reads <= 10_000:
      _record(
        f"cigar_walk_{n_reads}x{n_loci}",
        "Pure Python",
        lambda: _run_cigar_python(batch, loc_chrom, loc_start, loc_end),
        ref_out=ref_cigar,
      )
      _record(
        f"bam_aux_tags_{n_reads}",
        "Pure Python",
        lambda: _run_aux_python(batch),
        ref_out=ref_aux,
      )

  return {
    "suite": "cigar_walk",
    "platform": platform.platform(),
    "n_reads": n_reads,
    "n_loci": n_loci,
    "threads": eff_threads,
    "rows": rows,
  }


def main(argv: list[str] | None = None) -> None:
  ap = argparse.ArgumentParser(description="Benchmark compiled CIGAR geometry/projection and BAM aux tag extraction.")
  ap.add_argument("--device", default="cpu", choices=["cpu", "cuda", "metal"])
  ap.add_argument("--reads", type=int, default=100_000)
  ap.add_argument("--loci", type=int, default=32)
  ap.add_argument("--threads", type=int, default=None)
  ap.add_argument("--repeats", type=int, default=7)
  ap.add_argument("--no-python", action="store_true")
  ap.add_argument("--json", type=Path, default=None)
  args = ap.parse_args(argv)

  result = run_benchmark(
    n_reads=args.reads,
    n_loci=args.loci,
    threads=args.threads,
    repeats=args.repeats,
    include_python=not args.no_python,
  )
  for r in result["rows"]:
    print(
      f"{r['task']:30s} | {r['method']:42s} | med {r['median_ms']:7.2f} ms (min {r['min_ms']:6.2f}, iqr {r['iqr_ms']:6.2f}) | {r['reads_per_sec']:11.0f} reads/s"
    )
  if args.json is not None:
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
  main()
