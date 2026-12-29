"""Benchmark OpenVax Isovar RNA-seq variant assembly & peptide translation.

Compares Parakeet (multi-core ``par.parfor`` and 1T) against Numba
(``@njit(parallel=True)``), the real ``openvax/isovar`` Python package
(``VariantSequenceCreator`` + ``AlleleRead``), and a pure-Python reference on
multi-locus somatic tumor RNA-seq reads (default: 2,000 somatic variants x 50
reads/locus = 100,000 reads, 75 bp).

Usage::

    python -m benchmarks.isovar_bench --threads 32 --json out.json
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import time
from pathlib import Path

import numpy as np

import parakeet as par
from benchmarks.harness import parakeet_only_mode, time_first_call
from examples.isovar_assembly import (
  CLASS_ALT,
  CODON_LUT,
  decode_peptide,
  make_synthetic_isovar_dataset,
  run_isovar_parakeet,
)


def _time_fn(fn, repeats: int) -> dict:
  out, first_s, compilation = time_first_call(fn)
  if first_s <= 2.0:
    fn()
  eff_rep = max(1, int(repeats))
  samples: list[float] = []
  while len(samples) < eff_rep:
    t1 = time.perf_counter()
    fn()
    dt = time.perf_counter() - t1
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
    "median_ms": round(med, 4),
    "iqr_ms": round(q3 - q1, 4),
    "samples_ms": [round(x, 4) for x in samples],
    "_out": out,
  }


def _build_numba_pipeline():
  import numba

  @numba.njit(parallel=True)
  def _nb_partition(
    read_bases,
    read_quals,
    read_offsets,
    read_starts,
    read_mapq,
    read_locus,
    var_pos,
    ref_bases,
    ref_offsets,
    alt_bases,
    alt_offsets,
    min_mapq,
    min_base_qual,
  ):
    n_reads = len(read_starts)
    allele_class = np.full(n_reads, -1, dtype=np.int8)
    prefix_len = np.zeros(n_reads, dtype=np.int32)
    suffix_start = np.zeros(n_reads, dtype=np.int32)
    suffix_len = np.zeros(n_reads, dtype=np.int32)

    for r in numba.prange(n_reads):
      if np.int64(read_mapq[r]) < min_mapq:
        continue
      loc = np.int64(read_locus[r])
      r0 = read_offsets[r]
      r1 = read_offsets[r + 1]
      rlen = r1 - r0
      p_len = var_pos[loc] - read_starts[r]
      if p_len < 0 or p_len >= rlen:
        continue
      ref0 = ref_offsets[loc]
      ref_len = ref_offsets[loc + 1] - ref0
      alt0 = alt_offsets[loc]
      alt_len = alt_offsets[loc + 1] - alt0

      alt_ok = 0
      if p_len + alt_len <= rlen:
        alt_ok = 1
        for k in range(alt_len):
          if read_bases[r0 + p_len + k] != alt_bases[alt0 + k] or np.int64(read_quals[r0 + p_len + k]) < min_base_qual:
            alt_ok = 0
            break
        if alt_len == 0 and p_len < rlen and np.int64(read_quals[r0 + p_len]) < min_base_qual:
          alt_ok = 0
      if alt_ok == 1:
        allele_class[r] = 1
        prefix_len[r] = np.int32(p_len)
        s_start = p_len + alt_len
        suffix_start[r] = np.int32(s_start)
        suffix_len[r] = np.int32(rlen - s_start)
        continue

      ref_ok = 0
      if p_len + ref_len <= rlen:
        ref_ok = 1
        for k in range(ref_len):
          if read_bases[r0 + p_len + k] != ref_bases[ref0 + k] or np.int64(read_quals[r0 + p_len + k]) < min_base_qual:
            ref_ok = 0
            break
      if ref_ok == 1:
        allele_class[r] = 0
        prefix_len[r] = np.int32(p_len)
        s_start = p_len + ref_len
        suffix_start[r] = np.int32(s_start)
        suffix_len[r] = np.int32(rlen - s_start)
      else:
        span = ref_len if ref_len > 0 else 1
        if p_len + span <= rlen:
          q_ok = 1
          for k in range(span):
            if np.int64(read_quals[r0 + p_len + k]) < min_base_qual:
              q_ok = 0
              break
          if q_ok == 1:
            allele_class[r] = 2
            prefix_len[r] = np.int32(p_len)
            s_start = p_len + span
            suffix_start[r] = np.int32(s_start)
            suffix_len[r] = np.int32(rlen - s_start)
    return allele_class, prefix_len, suffix_start, suffix_len

  @numba.njit(parallel=True)
  def _nb_assemble_and_translate(
    read_bases,
    read_offsets,
    allele_class,
    prefix_len,
    suffix_start,
    suffix_len,
    locus_read_offsets,
    alt_bases,
    alt_offsets,
    frame_offset,
    codon_lut,
    max_contigs,
    max_flank,
    min_coverage,
    max_aa,
  ):
    n_loci = len(locus_read_offsets) - 1
    n_contigs = np.zeros(n_loci, dtype=np.int32)
    contig_prefix = np.empty((n_loci, max_contigs, max_flank), dtype=np.uint8)
    contig_prefix_len = np.zeros((n_loci, max_contigs), dtype=np.int32)
    contig_suffix = np.empty((n_loci, max_contigs, max_flank), dtype=np.uint8)
    contig_suffix_len = np.zeros((n_loci, max_contigs), dtype=np.int32)
    contig_support = np.zeros((n_loci, max_contigs), dtype=np.int32)
    peptides = np.zeros((n_loci, max_contigs, max_aa), dtype=np.uint8)
    peptide_len = np.zeros((n_loci, max_contigs), dtype=np.int32)

    for loc in numba.prange(n_loci):
      lo = locus_read_offsets[loc]
      hi = locus_read_offsets[loc + 1]
      p_cov = np.zeros((max_contigs, max_flank), dtype=np.int32)
      s_cov = np.zeros((max_contigs, max_flank), dtype=np.int32)
      cnt = 0
      for r in range(lo, hi):
        if allele_class[r] != 1:
          continue
        r0 = read_offsets[r]
        plen = np.int64(prefix_len[r])
        if plen > max_flank:
          plen = max_flank
        s0 = r0 + np.int64(suffix_start[r])
        slen = np.int64(suffix_len[r])
        if slen > max_flank:
          slen = max_flank
        p_end = r0 + np.int64(prefix_len[r])

        best_c = -1
        best_sup = -1
        for c in range(cnt):
          c_plen = np.int64(contig_prefix_len[loc, c])
          ov_p = plen if plen < c_plen else c_plen
          ok = 1
          for k in range(ov_p):
            if read_bases[p_end - 1 - k] != contig_prefix[loc, c, k]:
              ok = 0
              break
          if ok == 1:
            c_slen = np.int64(contig_suffix_len[loc, c])
            ov_s = slen if slen < c_slen else c_slen
            for k in range(ov_s):
              if read_bases[s0 + k] != contig_suffix[loc, c, k]:
                ok = 0
                break
          if ok == 1:
            sup = np.int64(contig_support[loc, c])
            if sup > best_sup:
              best_sup = sup
              best_c = c
        if best_c >= 0:
          contig_support[loc, best_c] += 1
          c_plen = np.int64(contig_prefix_len[loc, best_c])
          for k in range(plen):
            if k >= c_plen:
              contig_prefix[loc, best_c, k] = read_bases[p_end - 1 - k]
            p_cov[best_c, k] += 1
          if plen > c_plen:
            contig_prefix_len[loc, best_c] = np.int32(plen)
          c_slen = np.int64(contig_suffix_len[loc, best_c])
          for k in range(slen):
            if k >= c_slen:
              contig_suffix[loc, best_c, k] = read_bases[s0 + k]
            s_cov[best_c, k] += 1
          if slen > c_slen:
            contig_suffix_len[loc, best_c] = np.int32(slen)
        elif cnt < max_contigs:
          c = cnt
          cnt += 1
          contig_support[loc, c] = 1
          contig_prefix_len[loc, c] = np.int32(plen)
          contig_suffix_len[loc, c] = np.int32(slen)
          for k in range(plen):
            contig_prefix[loc, c, k] = read_bases[p_end - 1 - k]
            p_cov[c, k] = 1
          for k in range(slen):
            contig_suffix[loc, c, k] = read_bases[s0 + k]
            s_cov[c, k] = 1

      merged = 1
      while merged == 1:
        merged = 0
        for a in range(cnt):
          if contig_support[loc, a] == 0:
            continue
          for b in range(a + 1, cnt):
            if contig_support[loc, b] == 0:
              continue
            pa = np.int64(contig_prefix_len[loc, a])
            pb = np.int64(contig_prefix_len[loc, b])
            ov_p = pa if pa < pb else pb
            compat = 1
            for k in range(ov_p):
              if contig_prefix[loc, a, k] != contig_prefix[loc, b, k]:
                compat = 0
                break
            if compat == 1:
              sa = np.int64(contig_suffix_len[loc, a])
              sb = np.int64(contig_suffix_len[loc, b])
              ov_s = sa if sa < sb else sb
              for k in range(ov_s):
                if contig_suffix[loc, a, k] != contig_suffix[loc, b, k]:
                  compat = 0
                  break
            if compat == 1:
              contig_support[loc, a] += contig_support[loc, b]
              for k in range(pb):
                if k >= pa:
                  contig_prefix[loc, a, k] = contig_prefix[loc, b, k]
                p_cov[a, k] += p_cov[b, k]
              if pb > pa:
                contig_prefix_len[loc, a] = np.int32(pb)
              sa = np.int64(contig_suffix_len[loc, a])
              sb = np.int64(contig_suffix_len[loc, b])
              for k in range(sb):
                if k >= sa:
                  contig_suffix[loc, a, k] = contig_suffix[loc, b, k]
                s_cov[a, k] += s_cov[b, k]
              if sb > sa:
                contig_suffix_len[loc, a] = np.int32(sb)
              contig_support[loc, b] = 0
              merged = 1

      kept = 0
      for c in range(cnt):
        sup = np.int64(contig_support[loc, c])
        if sup < min_coverage:
          continue
        plen = np.int64(contig_prefix_len[loc, c])
        tp = 0
        while tp < plen and np.int64(p_cov[c, tp]) >= min_coverage:
          tp += 1
        slen = np.int64(contig_suffix_len[loc, c])
        ts = 0
        while ts < slen and np.int64(s_cov[c, ts]) >= min_coverage:
          ts += 1
        if kept != c:
          contig_support[loc, kept] = np.int32(sup)
          contig_prefix_len[loc, kept] = np.int32(tp)
          contig_suffix_len[loc, kept] = np.int32(ts)
          for k in range(tp):
            contig_prefix[loc, kept, k] = contig_prefix[loc, c, k]
          for k in range(ts):
            contig_suffix[loc, kept, k] = contig_suffix[loc, c, k]
        else:
          contig_prefix_len[loc, kept] = np.int32(tp)
          contig_suffix_len[loc, kept] = np.int32(ts)
        kept += 1

      for i in range(1, kept):
        key_sup = contig_support[loc, i]
        key_plen = contig_prefix_len[loc, i]
        key_slen = contig_suffix_len[loc, i]
        key_tot = np.int64(key_plen) + np.int64(key_slen)
        j = i - 1
        while j >= 0:
          jsup = contig_support[loc, j]
          jtot = np.int64(contig_prefix_len[loc, j]) + np.int64(contig_suffix_len[loc, j])
          if jsup < key_sup or (jsup == key_sup and jtot < key_tot):
            contig_support[loc, j + 1] = jsup
            contig_support[loc, j] = key_sup
            p_a = np.int64(contig_prefix_len[loc, j])
            p_b = np.int64(contig_prefix_len[loc, j + 1])
            pmax = p_a if p_a > p_b else p_b
            for k in range(pmax):
              tmp = contig_prefix[loc, j, k]
              contig_prefix[loc, j, k] = contig_prefix[loc, j + 1, k]
              contig_prefix[loc, j + 1, k] = tmp
            contig_prefix_len[loc, j + 1] = np.int32(p_a)
            contig_prefix_len[loc, j] = np.int32(p_b)
            s_a = np.int64(contig_suffix_len[loc, j])
            s_b = np.int64(contig_suffix_len[loc, j + 1])
            smax = s_a if s_a > s_b else s_b
            for k in range(smax):
              tmp = contig_suffix[loc, j, k]
              contig_suffix[loc, j, k] = contig_suffix[loc, j + 1, k]
              contig_suffix[loc, j + 1, k] = tmp
            contig_suffix_len[loc, j + 1] = np.int32(s_a)
            contig_suffix_len[loc, j] = np.int32(s_b)
            j -= 1
          else:
            break

      n_contigs[loc] = np.int32(kept)
      alt0 = alt_offsets[loc]
      alt_len = alt_offsets[loc + 1] - alt0
      phase = np.int64(frame_offset[loc])
      for c in range(kept):
        plen = np.int64(contig_prefix_len[loc, c])
        slen = np.int64(contig_suffix_len[loc, c])
        rem = (plen - phase) % 3
        if rem < 0:
          rem += 3
        usable_p = plen - rem
        n_codons = (usable_p + alt_len + slen) // 3
        if n_codons > max_aa:
          n_codons = max_aa
        out_len = 0
        for aa_i in range(n_codons):
          base_pos = aa_i * 3
          code = 0
          valid = 1
          for k in range(3):
            pos = base_pos + k
            if pos < usable_p:
              b = np.int64(contig_prefix[loc, c, usable_p - 1 - pos])
            elif pos < usable_p + alt_len:
              b = np.int64(alt_bases[alt0 + (pos - usable_p)])
            else:
              b = np.int64(contig_suffix[loc, c, pos - usable_p - alt_len])
            if b >= 4:
              valid = 0
              break
            code = (code << 2) | b
          if valid == 0:
            break
          aa = codon_lut[code]
          if aa == 0:
            break
          peptides[loc, c, out_len] = aa
          out_len += 1
        peptide_len[loc, c] = np.int32(out_len)

    return n_contigs, contig_support, peptides, peptide_len

  def _run(data):
    cls, plen, sstart, slen = _nb_partition(
      data["read_bases"],
      data["read_quals"],
      data["read_offsets"],
      data["read_starts"],
      data["read_mapq"],
      data["read_locus"],
      data["var_pos"],
      data["ref_bases"],
      data["ref_offsets"],
      data["alt_bases"],
      data["alt_offsets"],
      20,
      20,
    )
    nc, sup, peps, peplen = _nb_assemble_and_translate(
      data["read_bases"],
      data["read_offsets"],
      cls,
      plen,
      sstart,
      slen,
      data["locus_read_offsets"],
      data["alt_bases"],
      data["alt_offsets"],
      data["frame_offset"],
      CODON_LUT,
      8,
      120,
      2,
      64,
    )
    return {"allele_class": cls, "n_contigs": nc, "contig_support": sup, "peptides": peps, "peptide_len": peplen}

  return _run


def _build_real_isovar_bench(data: dict, parakeet_ref: dict):
  """Prepare real ``openvax/isovar`` ``AlleleRead`` batches per locus for assembly + translation."""
  from isovar.allele_read import AlleleRead
  from isovar.variant_sequence_creator import VariantSequenceCreator

  bases = "ACGTN"
  rb = data["read_bases"]
  ro = data["read_offsets"]
  lro = data["locus_read_offsets"]
  alt_b, alt_o = data["alt_bases"], data["alt_offsets"]
  cls = parakeet_ref["allele_class"]
  n_loci = len(lro) - 1

  # Pre-extract per-locus AlleleRead objects from the exact alt-supporting reads
  # (so real isovar times its native assembly + coverage trimming + codon translation).
  locus_reads: list[tuple[list[AlleleRead], str, int]] = []
  # Re-use Parakeet's partitioned spans for exact same input reads
  from examples.isovar_assembly import partition_allele_reads

  _, plen_arr, sstart_arr, slen_arr = partition_allele_reads(
    data["read_bases"],
    data["read_quals"],
    data["read_offsets"],
    data["read_starts"],
    data["read_mapq"],
    data["read_locus"],
    data["var_pos"],
    data["ref_bases"],
    data["ref_offsets"],
    data["alt_bases"],
    data["alt_offsets"],
    20,
    20,
  )
  for loc in range(n_loci):
    alt_str = "".join(bases[int(x)] for x in alt_b[alt_o[loc] : alt_o[loc + 1]])
    reads_loc: list[AlleleRead] = []
    for r in range(int(lro[loc]), int(lro[loc + 1])):
      if int(cls[r]) != CLASS_ALT:
        continue
      r0 = int(ro[r])
      pl = int(plen_arr[r])
      ss = int(sstart_arr[r])
      sl = int(slen_arr[r])
      pre = "".join(bases[int(x)] for x in rb[r0 : r0 + pl])
      suf = "".join(bases[int(x)] for x in rb[r0 + ss : r0 + ss + sl])
      reads_loc.append(AlleleRead(prefix=pre, allele=alt_str, suffix=suf, name=f"r{r}"))
    locus_reads.append((reads_loc, alt_str, int(data["frame_offset"][loc])))

  creator = VariantSequenceCreator(
    min_variant_sequence_coverage=2,
    preferred_sequence_length=120,
  )
  assemble_fn = None
  for cand in (
    "reads_to_variant_sequences",
    "variant_sequences_from_reads",
    "assemble_variant_sequences",
    "from_reads",
  ):
    if hasattr(creator, cand):
      assemble_fn = getattr(creator, cand)
      break
  if assemble_fn is None:
    import isovar.assembly as iso_asm

    for cand in ("collapse_substrings", "assemble_reads"):
      if hasattr(iso_asm, cand):
        assemble_fn = getattr(iso_asm, cand)
        break
  if assemble_fn is None:
    raise AttributeError(f"VariantSequenceCreator methods: {[m for m in dir(creator) if not m.startswith('_')]}")

  codon_map = {}
  for i, ch in enumerate("KNKNTTTTRSRSIIMIQHQHPPPPRRRRLLLLEDEDAAAAGGGGVVVV*Y*YSSSS*CWCLFLF"):
    c = f"{'ACGT'[(i >> 4) & 3]}{'ACGT'[(i >> 2) & 3]}{'ACGT'[i & 3]}"
    codon_map[c] = ch

  def _run_isovar():
    total_seqs = 0
    for reads_loc, alt_str, phase in locus_reads:
      if len(reads_loc) < 2:
        continue
      vseqs = assemble_fn(alt_str, reads_loc)
      for vs in vseqs:
        rem = (len(vs.prefix) - phase) % 3
        cdna = vs.prefix[rem:] + vs.alt + vs.suffix
        aa = []
        for idx in range(0, len(cdna) - 2, 3):
          ch = codon_map.get(cdna[idx : idx + 3], "*")
          if ch == "*":
            break
          aa.append(ch)
        total_seqs += 1
    return total_seqs

  return _run_isovar


def _check_python_result(actual, ref):
  counts = np.asarray(actual["n_contigs"])
  np.testing.assert_array_equal(actual["allele_class"], ref["allele_class"])
  np.testing.assert_array_equal(counts, ref["n_contigs"])
  for i, n in enumerate(counts):
    np.testing.assert_array_equal(actual["contig_support"][i, :n], ref["contig_support"][i][:n])
    assert [decode_peptide(actual["peptides"][i, j], int(actual["peptide_len"][i, j])) for j in range(n)] == list(
      ref["peptides"][i]
    )


def _joint_arm(data, cli, reference):

  from benchmarks.harness import time_callable

  cuda = cli.device == "cuda"
  sync = None
  if cuda:
    import cupy as cp

    from parakeet.backends.cuda import CudaDevice

    gpu = CudaDevice.get()
    sync = cp.cuda.Stream.null.synchronize
  kernel = par.jit(run_isovar_parakeet)
  launches = []

  def run():
    before = gpu.launches if cuda else 0
    output = kernel(data)
    if cuda:
      launches.append(gpu.launches - before)
      if not launches[-1]:
        raise AssertionError("CUDA pipeline issued no kernel")
    return output

  with par.options(
    backend="cuda" if cuda else "multicore", num_threads=cli.threads, device_fallback="error", device_threshold=1
  ):
    stats = time_callable(
      run,
      repeats=cli.repeats,
      sync=sync,
      check=lambda out: _check_python_result(out, reference),
    )
  if launches:
    stats["launches_per_sample"] = launches[-cli.repeats :]
  return stats


def _staged_arm(data, cli, reference):
  from benchmarks.harness import time_callable

  cuda = cli.device == "cuda"
  sync = None
  gpu = None
  if cuda:
    import cupy as cp

    from parakeet.backends.cuda import CudaDevice

    gpu = CudaDevice.get()
    sync = cp.cuda.Stream.null.synchronize
  launches: list[int] = []

  def run():
    before = gpu.launches if cuda else 0
    out = run_isovar_parakeet(data)
    if cuda:
      launches.append(gpu.launches - before)
      if launches[-1] <= 0:
        raise AssertionError("CUDA staged isovar pipeline issued no kernel")
    return out

  with par.options(
    backend="cuda" if cuda else "multicore", num_threads=cli.threads, device_fallback="error", device_threshold=1
  ):
    stats = time_callable(
      run,
      repeats=cli.repeats,
      sync=sync,
      check=lambda out: _check_python_result(out, reference),
    )
  if launches:
    stats["launches_per_sample"] = launches[-cli.repeats :]
  return stats


def _cpu_arms(data, cli):
  arms: dict[str, dict] = {}
  with par.options(backend="multicore", num_threads=cli.threads):
    res_par = _time_fn(lambda: run_isovar_parakeet(data), cli.repeats)
  parakeet_ref = res_par.pop("_out")
  arms["Parakeet (staged pipeline)"] = res_par
  print(f"  Parakeet (staged pipeline):    {res_par['median_ms']:9.3f} ms  (cold {res_par['first_call_s']:.2f}s)")

  parakeet_only = parakeet_only_mode()
  if not parakeet_only:
    try:
      import numba

      numba.set_num_threads(cli.threads)
      nb_fn = _build_numba_pipeline()
      res_nb = _time_fn(lambda: nb_fn(data), cli.repeats)
      out_nb = res_nb.pop("_out")
      np.testing.assert_array_equal(out_nb["allele_class"], parakeet_ref["allele_class"])
      np.testing.assert_array_equal(out_nb["n_contigs"], parakeet_ref["n_contigs"])
      np.testing.assert_array_equal(out_nb["contig_support"], parakeet_ref["contig_support"])
      for loc in range(cli.loci):
        for c in range(int(parakeet_ref["n_contigs"][loc])):
          assert decode_peptide(out_nb["peptides"][loc, c], int(out_nb["peptide_len"][loc, c])) == decode_peptide(
            parakeet_ref["peptides"][loc, c], int(parakeet_ref["peptide_len"][loc, c])
          )
      arms[f"Numba (parallel, {cli.threads}T)"] = res_nb
      print(
        f"  Numba (parallel, {cli.threads}T):       {res_nb['median_ms']:9.3f} ms  (cold {res_nb['first_call_s']:.2f}s)"
      )
    except ImportError as exc:
      arms["Numba (parallel)"] = {"skipped": str(exc)}
      print(f"  Numba SKIPPED: {exc}")

    try:
      iso_fn = _build_real_isovar_bench(data, parakeet_ref)
      res_iso = _time_fn(iso_fn, min(cli.repeats, 5))
      n_iso = res_iso.pop("_out")
      res_iso["assembled_contigs"] = int(n_iso)
      arms["isovar (openvax Python)"] = res_iso
      print(
        f"  isovar (openvax Python):       {res_iso['median_ms']:9.3f} ms  "
        f"(cold {res_iso['first_call_s']:.2f}s, {n_iso} contigs)"
      )
    except ImportError as exc:
      arms["isovar (openvax Python)"] = {"skipped": str(exc)}
      print(f"  isovar SKIPPED: {exc}")

  from examples.isovar_assembly import run_isovar_python

  if parakeet_only:
    out_py = run_isovar_python(data)
    np.testing.assert_array_equal(out_py["n_contigs"], parakeet_ref["n_contigs"])
    _check_python_result(parakeet_ref, out_py)
    arms["Parakeet (joint pipeline)"] = _joint_arm(data, cli, out_py)
    return arms

  res_py = _time_fn(lambda: run_isovar_python(data), min(cli.repeats, 3))
  out_py = res_py.pop("_out")
  np.testing.assert_array_equal(out_py["n_contigs"], parakeet_ref["n_contigs"])
  _check_python_result(parakeet_ref, out_py)
  arms["Parakeet (joint pipeline)"] = _joint_arm(data, cli, out_py)
  arms["Python (pure reference)"] = res_py
  print(f"  Python (pure reference):       {res_py['median_ms']:9.3f} ms  (cold {res_py['first_call_s']:.2f}s)")

  return arms


def main(argv=None):
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--loci", type=int, default=2000)
  parser.add_argument("--reads-per-locus", type=int, default=50)
  parser.add_argument("--read-len", type=int, default=75)
  parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
  parser.add_argument("--threads", type=int, default=os.cpu_count() or 8)
  parser.add_argument("--repeats", type=int, default=5)
  parser.add_argument("--json", type=Path, default=None)
  cli = parser.parse_args(argv)

  n_reads = cli.loci * cli.reads_per_locus
  print(
    f"Isovar RNA-seq Assembly & Translation Benchmark: "
    f"{cli.loci:,} somatic variants x {cli.reads_per_locus} reads ({n_reads:,} reads, {cli.read_len} bp, {cli.threads}T)"
  )
  data = make_synthetic_isovar_dataset(
    n_loci=cli.loci,
    reads_per_locus=cli.reads_per_locus,
    read_len=cli.read_len,
    seed=42,
  )

  if cli.device == "cuda":
    import cupy as cp

    from benchmarks.bio_gpu_kernels import build_isovar_cuda
    from benchmarks.harness import time_callable
    from examples.isovar_assembly import run_isovar_python

    reference = run_isovar_python(data)
    arms = {
      "Parakeet (staged pipeline)": _staged_arm(data, cli, reference),
      "Parakeet (joint pipeline)": _joint_arm(data, cli, reference),
    }
    if not parakeet_only_mode():
      try:
        cp_isovar = build_isovar_cuda(CODON_LUT)
        arms["CuPy RawKernel (partition + assemble + translate)"] = time_callable(
          lambda: cp_isovar(data),
          repeats=cli.repeats,
          sync=cp.cuda.Stream.null.synchronize,
          check=lambda out: _check_python_result(out, reference),
        )
      except Exception as exc:  # noqa: BLE001
        arms["CuPy RawKernel (partition + assemble + translate)"] = {"error": f"{type(exc).__name__}: {exc}"}
  else:
    arms = _cpu_arms(data, cli)
  payload = {
    "device": cli.device,
    "machine": platform.machine(),
    "threads": cli.threads,
    "repeats": cli.repeats,
    "loci": cli.loci,
    "reads_per_locus": cli.reads_per_locus,
    "read_len": cli.read_len,
    "total_reads": n_reads,
    "workloads": {
      "isovar_assembly": {
        "label": f"Isovar RNA-seq Variant Assembly & Translation ({cli.loci:,} loci, {n_reads:,} reads)",
        "arms": arms,
      }
    },
  }
  if cli.json is not None:
    cli.json.parent.mkdir(parents=True, exist_ok=True)
    cli.json.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"Wrote {cli.json}")


if __name__ == "__main__":
  main()
