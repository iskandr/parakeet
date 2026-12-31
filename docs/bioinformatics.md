# Bioinformatics & structural biology

Genomics, cheminformatics, and structural biology are full of kernels outside
dense GEMM libraries: byte-level FASTQ parsing, 2-bit k-mer packing,
multi-channel pileups, 2048-bit fingerprint screening, 3D protein message
passing, and banded dynamic programming. Parakeet compiles them directly from
concise Python and NumPy into multi-core CPU and GPU code.

Snippets below are included verbatim from
[`examples/bio_gallery.py`](https://github.com/iskandr/parakeet/blob/master/examples/bio_gallery.py)
and [`examples/isovar_assembly.py`](https://github.com/iskandr/parakeet/blob/master/examples/isovar_assembly.py).

```bash
python -m examples.bio_gallery
python benchmarks/bio_workloads.py
```

## Sequence representations & packed domains

| Primitive | Purpose |
|---|---|
| `par.Alphabet("ACGT")` / `par.Alphabet.mask("GC")` | 256-entry L1-resident LUT (`DNA[seq]`, `GC[seq]`, `alphabet.tag(codes)` -> `SymbolArray`) |
| `par.RaggedArray[uint8]` | Variable-length `list[str]` / FASTQ reads / Biotite sequences packed as flat bytes + CSR offsets |
| `par.BitPackedArray` / `PackedRows` | 1-, 2-, or 4-bit views (`packed_hamming`, `packed_tanimoto`, `rolling_codes`, `reverse_complement_words`) |
| `par.TokenBatch.from_ids(rows)` | Dense or ragged token batches for sequence models |
| [`par.from_pysam`](api.md#parakeet.from_pysam) / [`par.iter_pysam`](api.md#parakeet.iter_pysam) / [`par.from_alignment_arrow`](api.md#parakeet.from_alignment_arrow) / [`par.from_packed_columns`](api.md#parakeet.from_packed_columns) | Streaming BAM/CRAM alignment batches ([`AlignmentBatch`](api.md#parakeet.AlignmentBatch), [`AlignmentGeometry`](api.md#parakeet.AlignmentGeometry)), compiled BAM aux tag extractors ([`integer_tag`](api.md#parakeet.integer_tag), [`float_tag`](api.md#parakeet.float_tag), [`string_tag`](api.md#parakeet.string_tag), [`array_tag`](api.md#parakeet.array_tag)), and multi-locus CIGAR primitives ([`cigar_geometry`](api.md#parakeet.cigar_geometry), [`project_loci`](api.md#parakeet.project_loci), [`soft_clip_bounds`](api.md#parakeet.soft_clip_bounds), [`splice_junctions`](api.md#parakeet.splice_junctions), [`decode_bases`](api.md#parakeet.decode_bases)) |
| [`par.from_atoms`](api.md#parakeet.from_atoms) / [`par.from_molecules`](api.md#parakeet.from_molecules) / [`par.from_fingerprint`](api.md#parakeet.from_fingerprint) | ASE, Biotite, and RDKit structural & cheminformatics inputs |

| Domain task | Operators & compiler passes | What is eliminated |
|---|---|---|
| FASTQ k-mers & read QC | Multi-output [`par.map`](api.md#parakeet.map) + `par.Alphabet` LUT | Manual `parfor`, scratch buffers, ASCII bit-twiddling |
| Multi-channel BAM pileup | Keyed [`IndexScatter`](ir-reference.md#parakeet.syntax.ir.IndexScatter) sibling fusion | Redundant passes over alignment positions |
| 2048-bit Tanimoto screening | Plain NumPy 2 `np.bitwise_count` / unpacked broadcasting + ordered [`par.fold`](api.md#parakeet.fold) | `O(N · M)` similarity matrix (unpacked 1-NN) |
| 3D protein RBF message passing | [Rescaled-monoid tiling](algebra.md#rescaled-monoid-tiling) + [`par.grad`](api.md#parakeet.grad) | `O(N²)` pairwise distance & weight matrices |
| Banded Smith–Waterman & DNA SSM | Rolling-row DP + [chunkwise state-space scan](algebra.md#chunkwise-state-space-duality) | Python DP overhead & serial scan bottlenecks |

---

## 1. FASTQ 2-bit canonical k-mers & read QC

```python
--8<-- "examples/bio_gallery.py:fastq_kmer_gc"
```

## 2. Single-pass multi-channel alignment pileup

Six declarative [`par.scatter_add`](api.md#parakeet.scatter_add) calls fuse automatically into one
thread-privatized pass ([`IndexScatter`](ir-reference.md#parakeet.syntax.ir.IndexScatter) sibling fusion):

```python
--8<-- "examples/bio_gallery.py:bam_pileup_fused"
```

## 3. 2048-bit Morgan fingerprint Tanimoto screening

`screen_compounds` is written in plain NumPy 2 (`np.bitwise_count`, boolean
masking, `np.where`, `np.argsort`) with zero `par.*` helpers: removing
`@par.jit` executes the exact same function in standard NumPy, while `@par.jit`
compiles it for in-memory multi-core CPU execution (`np.argsort` materializes
the `Q × N` similarity matrix in memory). For zero-`O(Q × N)` temporary
allocation on both CPU and CUDA, `tanimoto_nearest_hit_numpy` (unpacked bit
arrays) fuses pairwise 1-NN Tanimoto into tiled pairwise folds; packed `uint64`
1-NN variants (`tanimoto_nearest_hit` and `tanimoto_nearest_hit_loop`) are
shown alongside it. A `pandas.DataFrame` holding the same columns lowers
through the same specialization path; see
[ExecutionEngine: Virtual Compound Screening](execution-engine.md#end-to-end-walkthrough-virtual-compound-screening)
for what runs today versus the planned streaming I/O and out-of-core Top-K
boundary:

```python
--8<-- "examples/bio_gallery.py:tanimoto_screen"
```

## 4. 3D protein coordinate RBF message passing

Uses the same [rescaled-monoid tiling](algebra.md#rescaled-monoid-tiling) as
FlashAttention with zero `O(N²)` buffers and full [`par.grad`](api.md#parakeet.grad) support:

```python
--8<-- "examples/bio_gallery.py:protein_rbf"
```

## 5. Banded Smith–Waterman & DNA state-space scan

```python
--8<-- "examples/bio_gallery.py:banded_sw_and_ssm"
```

---

## 6. Classic algorithms, SSHash RNA & OpenVax Isovar

* **Classic sequence & structural algorithms**
  ([`examples/bio_algorithms.py`](https://github.com/iskandr/parakeet/blob/master/examples/bio_algorithms.py),
  [`examples/bio_extended.py`](https://github.com/iskandr/parakeet/blob/master/examples/bio_extended.py)):
  3-state Gotoh affine-gap alignment, 64-bit Myers bit-vector edit distance,
  `O(N)` monotone-deque minimizers, FM-index/BWT backward search, [`par.flatmap`](api.md#parakeet.flatmap)
  CIGAR expansion, profile HMM Viterbi & Forward–Backward, batched Kabsch 3D
  RMSD, Ramachandran dihedrals, C-alpha contact maps, and RNA-seq EM.
* **Long-read RNA alignment & quantification**
  ([`examples/patro_longread_rna.py`](https://github.com/iskandr/parakeet/blob/master/examples/patro_longread_rna.py)):
  SSHash unitig minimizer index ([`FrozenHashTable`](api.md#parakeet.FrozenHashTable)), streaming `O(1)`/base
  unitig extension, Spearfish delta-mapping, and Oarfish-style EM.
* **Somatic variant assembly & mutant peptide translation**
  ([`examples/isovar_assembly.py`](https://github.com/iskandr/parakeet/blob/master/examples/isovar_assembly.py)):
  inspired by [`openvax/isovar`](https://github.com/openvax/isovar), runs read
  partitioning, anchored consensus assembly, and frame-aligned codon translation
  across CPU and CUDA:

```python
--8<-- "examples/isovar_assembly.py:isovar_translate"
```

---

## 7. Streaming I/O & block-parallel BGZF inflate

File descriptors and streaming codecs stay outside `@par.jit` so kernels remain
portable and GPU-safe. Because compiled functions release the Python GIL,
background decompression (`isal`, `libdeflate`, `pysam`, `zstd`) overlaps
cleanly with multi-core CPU or GPU compute. For block-independent BGZF
(`.bam` / `.fastq.gz`),
[`examples/bgzf_and_streaming_io.py`](https://github.com/iskandr/parakeet/blob/master/examples/bgzf_and_streaming_io.py)
compiles RFC-1951 DEFLATE inflation directly in parallel across blocks.

*Packed format notes:* `ACGT` uses XOR `3` for complementation; UCSC twoBit
uses `TCAG` (MSB pair first, XOR `2`); BAM sequence bytes pack high nibble
first over `=ACMGRSVTWYHKDBN`.

---

**See also:** [Bioinformatics benchmarks](release-benchmarks.md#bioinformatics-and-structural-biology-32-core-cpu) · [Library adapters](wrappers.md) · [Data-parallel operators](operators.md)
