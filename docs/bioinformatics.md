# Bioinformatics & structural biology

Genomics, cheminformatics, and structural biology are full of kernels that do
not fit standard dense GEMM libraries: byte-level FASTQ parsing, 2-bit k-mer
packing, multi-channel pileups, 2048-bit fingerprint screening, 3D protein
message passing, and banded dynamic programming. Parakeet compiles all of them
directly from concise Python and NumPy into multi-core CPU and GPU code.

Every snippet below is included verbatim from
[`examples/bio_gallery.py`](https://github.com/iskandr/parakeet/blob/master/examples/bio_gallery.py).
Run the examples or benchmarks from a checkout:

```bash
python -m examples.bio_gallery
python benchmarks/bio_workloads.py
```

## Categorical encoding for sequences and tokens

Working with character sequences in compiled code (whether DNA bases (`ACGT`),
amino acids, GC indicator masks, or text tokens for a language model) comes down
to the same operation: mapping ASCII bytes to compact integer codes through a
256-entry lookup table.

Rather than defining an `IntEnum` and a separate dict mapping characters to
enum members, Parakeet provides two lightweight categorical encoders:

* **`par.Alphabet("ACGT")`** maps ASCII characters to `uint8` codes `0..3`
  (case-insensitive by default), and **`par.Alphabet.mask("GC")`** builds a
  0/1 indicator table. Both work outside `@par.jit` (`DNA.encode(reads)`) and
  inside `@par.jit` (`DNA[seq]`, `GC[seq]`), compiling to a single L1-resident
  256-byte gather.
* **`par.Vocab.from_text(text)`** builds the same 256-entry LUT from a text
  corpus for language-model tokenization (`vocab.encode(text)` /
  `vocab.decode(ids)`), as shown in [Train nanoGPT](gallery/nanogpt.md).

## How Parakeet compiles bio workloads

| Domain task | Operators & compiler passes | What is eliminated |
|---|---|---|
| FASTQ k-mers & read QC | Multi-output [`par.map`](operators.md#map) + `par.Alphabet` LUT | Manual `parfor`, scratch buffers, and ASCII bit-twiddling |
| Multi-channel BAM pileup | Keyed [`IndexScatter`](primitives.md#scatter) fusion | Redundant passes over alignment positions (`6 → 1`) |
| 2048-bit Tanimoto screening | `par.popcount` + [`par.allpairs`](operators.md#allpairs) + ordered [`par.fold`](operators.md#fold) | `O(N · M)` similarity matrix allocation |
| 3D protein RBF message passing | [Rescaled-monoid tiling](algebra.md#rescaled-monoid-tiling) + [`par.grad`](autodiff.md) | `O(N²)` pairwise distance & weight matrices |
| Banded Smith-Waterman & DNA SSM | Two-row banded DP + [chunkwise state-space scan](algebra.md#chunkwise-state-space-duality) | Python DP interpreter overhead & serial scan bottlenecks |

---

## 1. FASTQ 2-bit canonical k-mers and read QC

Parakeet accepts `list[str]` directly (packing fixed-length strings into 2D
`uint8` or variable-length strings into a [`RaggedArray`](primitives.md#expand)
of flat `uint8` bytes plus CSR row offsets), compiles
[`DNA[seq]` and `GC[seq]`](language.md#strings-alphabets-and-tokenization) to
256-byte LUT gathers, and unboxes multi-output [`par.map`](operators.md#map)
tuples into one parallel pass:

```python
--8<-- "examples/bio_gallery.py:fastq_kmer_gc"
```

## 2. Single-pass multi-channel alignment pileup

You can write a 6-channel pileup either as six declarative `par.scatter_add`
calls (which scatter fusion merges into one thread-privatized pass,
`IndexScatter: 6 → 1`), or as the naive single `for` loop most people write
first (`pileup_loop`). Both compile cleanly to native code without Python
interpreter overhead:

```python
--8<-- "examples/bio_gallery.py:bam_pileup_fused"
```

## 3. 2048-bit Morgan fingerprint Tanimoto screening

Three ways to express exact Tanimoto 1-NN over 2048-bit fingerprints, from the
most naive broadcasting expression to packed 64-bit POPCNT:

- **`tanimoto_nearest_hit`** (fastest): `par.popcount` + `par.allpairs` +
  ordered `par.fold` over packed `(N, 32)` `uint64` words with zero `N × M`
  materialization.
- **`tanimoto_nearest_hit_numpy`** (most idiomatic): five lines of plain NumPy
  broadcasting `(q[:, None, :] & lib[None, :, :]).sum(-1)` over unpacked bit
  arrays, zero bit-packing required.
- **`tanimoto_nearest_hit_loop`** (naive nested loop): straightforward triple
  `for` loop over queries, library compounds, and 64-bit words.

```python
--8<-- "examples/bio_gallery.py:tanimoto_screen"
```

## 4. 3D protein coordinate RBF message passing

Pairwise radial-basis-function smoothing over 3D residue coordinates `(N, 3)`
uses the same [rescaled-monoid tiling](algebra.md#rescaled-monoid-tiling)
as softmax attention, with zero `O(N²)` buffers and direct differentiation through
[`par.grad`](autodiff.md):

```python
--8<-- "examples/bio_gallery.py:protein_rbf"
```

## 5. Banded Smith-Waterman and DNA state-space scan

Two-row banded Smith-Waterman stays in `O(M)` L1 scratch, while 1D DNA
exponential recurrences rewrite automatically into
[chunkwise parallel scans](algebra.md#chunkwise-state-space-duality):

```python
--8<-- "examples/bio_gallery.py:banded_sw_and_ssm"
```

---

## 6. Classic sequence & structural algorithms

[`examples/bio_algorithms.py`](https://github.com/iskandr/parakeet/blob/master/examples/bio_algorithms.py)
implements seven textbook algorithms in compiled Python/NumPy
([see head-to-head timings](release-benchmarks.md#bioinformatics-and-structural-biology-32-core-cpu)):

| Algorithm | Functions (idiomatic / optimized) | Key Parakeet mechanisms |
|---|---|---|
| 3-state affine-gap Gotoh | `gotoh_score_naive`, `gotoh_global_align` | Two-row score-only DP vs. full traceback tables & local growable CIGAR lists |
| Levenshtein edit distance | `edit_distance_dp`, `myers_edit_distance` | Naive 2-row Wagner–Fischer DP vs. 64-bit multi-word Myers bit-vector (`Pv`, `Mv`, `Peq`) |
| `O(N)` monotone-deque minimizer sketch | `minimizer_sketch` | `par.Alphabet("ACGT", unknown=4)`, SplitMix64 hash, circular monotone deque |
| FM-index / BWT backward search | `build_fm_index`, `fm_backward_search_batch` | Sampled `Occ` checkpoints + parallel `RaggedArray[uint8]` batch queries |
| Parallel CIGAR expansion | `expand_cigar` | One-line `par.flatmap` (`IndexExpand`) |
| Profile HMM Viterbi + Forward-Backward | `hmm_viterbi_and_posterior` | Log-space decoding and posterior probabilities |
| Kabsch 3D superposition & RMSD | `batched_kabsch_rmsd_loop`, `batched_kabsch_rmsd_comp`, `batched_kabsch_rmsd` | Naive loop, list comprehension, and `par.map` over compiled `np.linalg.svd` + `det` |

[`examples/bio_extended.py`](https://github.com/iskandr/parakeet/blob/master/examples/bio_extended.py)
adds four more workloads written in multiple Parakeet coding styles (including
ragged read comprehensions, nested read-to-k-mer flatmaps, filtered triangular
pair comprehensions, and 3D spatial cell lists):

| Algorithm | Parakeet styles | Comparators benchmarked |
|---|---|---|
| Backbone Ramachandran dihedrals (`phi`/`psi`) | `dihedral_backbone_comp`, `_par`, `_numpy`, `_loop` | `Numba`, `PyTorch`, `NumPy` |
| C-alpha contact map (`d < 8 Å`) | `contact_map_cell_list`, `contact_map_comp`, `contact_map_filter_pairs`, `_loop` | `SciPy` (`cKDTree`, `cdist`), `Biotite` (`CellList`), `Numba` |
| FASTQ Q25 filter + canonical 21-mers | `fastq_kmers_rolling`, `fastq_kmers_comp`, `_loop` | `Numba`, `Biotite` (`KmerAlphabet`) |
| RNA-seq transcript quantification (EM) | `rnaseq_quant_kmer_em_rolling`, `rnaseq_quant_kmer_em` | `salmon quant` (CLI), `minimap2` (`mappy`) + EM |

---

## 7. Long-read RNA alignment & quantification

Inspired by [Rob Patro](https://www.cs.umd.edu/~rob/)'s
[COMBINE lab](https://combine-lab.github.io/) tools (SSHash, Piscem, Spearfish,
and Oarfish), [`examples/patro_longread_rna.py`](https://github.com/iskandr/parakeet/blob/master/examples/patro_longread_rna.py)
implements a full long-read RNA aligner and isoform quantifier in ~250 lines of
compiled Python/NumPy:

1. **Unitig collapse + SSHash minimizer index (`build_unitig_sshash_index`):**
   collapses isoforms into maximal shared unitigs in CSR arrays with a
   `FrozenHashTable` (Parakeet's immutable, compiled open-addressing hash table)
   mapping sparse minimizers to unitig buckets.
2. **Streaming unitig contiguity + Spearfish delta-mapping (`stream_map_long_reads`):**
   extends Maximal Exact Matches along unitigs in `O(1)`/base (skipping hash
   lookups), projects anchors to isoforms via CSR postings, chains co-linear
   diagonals, and keeps competitive isoforms within `delta_frac`.
3. **Oarfish-style coverage-aware EM (`oarfish_em_quantify`):** compiled EM
   over compatibility sets weighted by alignment score and effective length.

On 80 human Ensembl cDNA isoforms (`TP53`, `PKM`, `MAPT`, `ACTB`; 225,539 raw
bp), unitig collapse shrinks the reference **9.7×** (`23,247` bp across 231
unitigs), the SSHash fast path skips hash probes on **92.2%** of bases,
multicore mapping sustains **548.6 Mbp/s** on Apple M1 Pro, and Oarfish EM
reaches **Pearson r = 0.965** against ground truth.

---

## 8. RNA-seq variant assembly & mutant peptide translation (OpenVax Isovar)

Inspired by [`openvax/isovar`](https://github.com/openvax/isovar) (used in
cancer neoantigen pipelines such as Vaxrank to reconstruct mutant protein
sequences directly from tumor RNA-seq reads),
[`examples/isovar_assembly.py`](https://github.com/iskandr/parakeet/blob/master/examples/isovar_assembly.py)
compiles all three core stages across all somatic variants in parallel:

1. **`partition_allele_reads`:** filters overlapping reads by MAPQ and per-base
   Phred quality over the variant span, classifies each read as `REF`, `ALT`, or
   `OTHER` (handling SNVs, insertions, and deletions), and extracts
   `(prefix, allele, suffix)` spans.
2. **`assemble_variant_sequences`:** runs anchored exact-overlap consensus
   assembly per locus in L1-sized per-locus coverage scratch (preserving phased
   co-occurring variants and alternative splice junctions as separate ranked
   contigs), then applies monotonic outward `trim_by_coverage(min_coverage)`.
3. **`translate_variant_sequences`:** aligns each assembled contig to its
   transcript reading frame (`frame_offset in {0, 1, 2}`), translates codons
   through a compiled 64-entry NCBI genetic code table (`CODON_LUT`), and stops
   at the first in-frame stop codon.

The release benchmark measures partitioning, assembly and translation on 2,000
synthetic loci with 50 reads each (100,000 reads of 75 bases). It includes the
32-thread and single-threaded Parakeet implementations, Numba, pure Python,
and upstream Isovar. [Timings and comparison methods](release-benchmarks.md#bioinformatics-and-structural-biology-32-core-cpu).

```python
--8<-- "examples/isovar_assembly.py:isovar_translate"
```

---

## 9. Streaming I/O, BGZF inflate, and compiler scope

Parakeet intentionally keeps file descriptors, container framing, and streaming
I/O syscalls outside `@par.jit` so compiled kernels stay small, portable, and
GPU-safe. Because compiled functions **release the Python GIL**, disk/codec
work overlaps cleanly with compute:

* **Double-buffered I/O + compute:** a background reader thread decompresses
  slabs (`isal`, `zlib-ng`, `libdeflate`, or `pysam`) into pinned `uint8` /
  `RaggedArray` buffers while Parakeet processes the previous slab across CPU
  cores or on GPU (reserve 1–2 CPU cores for the reader on CPU-only hosts via
  `PARAKEET_NUM_THREADS`).
* **Block-parallel BGZF inflate fits inside `@par.jit`:** because BGZF splits
  `.bam` / `.fastq.gz` files into independent `≤ 64 KiB` blocks with known
  uncompressed sizes, [`examples/bgzf_and_streaming_io.py`](https://github.com/iskandr/parakeet/blob/master/examples/bgzf_and_streaming_io.py)
  compiles a full RFC-1951 DEFLATE inflater across all blocks in parallel. On
  20,000 FASTQ reads (6.31 MB raw, 97 blocks, Apple M1 Pro):
  - **Raw inflate:** single-threaded Python `gzip` reaches `226 MB/s` (faster
    than 1-thread Parakeet BGZF at `203 MB/s`); spreading BGZF blocks across 10
    CPU cores in Parakeet reaches `1,579 MB/s` (multi-threaded native codecs
    such as `pigz`/`bgzip`/`isal` were not benchmarked here).
  - **Decompress + FASTQ QC:** sequential 1-thread `gzip` + QC (`168 MB/s`),
    overlapped double-buffered `zlib` + QC (`341 MB/s`), and 10-core Parakeet
    BGZF + QC (`906 MB/s`).
* **Use native codecs for single-stream `gzip`/`zstd`:** single-stream DEFLATE
  has a serial 32 KiB sliding-window dependency with no data parallelism; feed
  decompressed `uint8` slabs from `isa-l`/`libdeflate`/`zstd` into Parakeet.

### Alphabet-tagged and packed sequences

Pass a Biotite letter sequence directly or call `alphabet.tag(codes)` to attach the ordered symbol domain to an existing buffer. A scalar comparison such as `seq[i] == "G"` uses that alphabet's index. Equivalent ordered alphabets and physical layouts share compiled code. Raw lists of strings use ASCII bytes and a common ragged row layout for rectangular and variable-length inputs. Use `rows[i, j]` for a scalar column in one row. Code that requires a rectangular ndarray and its shape can pass an explicitly packed two-dimensional uint8 array. A mapped array result with inconsistent row widths raises a shape error. Use `par.TokenBatch.from_ids(rows, special_tokens={"bos": 1})` for tokenized input. Ragged token batches expose flat IDs and row offsets for embedding gathers.

`par.BitPackedArray(words, n_items, bit_width, order="msb", item_offset=0)` views unsigned 1-, 2- or 4-bit items. The order is within each storage word. Specify byte words when importing byte-oriented formats. Logical lengths and offsets exclude padding. `PackedRows` uses row offsets in logical items. `packed_hamming` and `packed_tanimoto` count aligned word interiors by popcount. `rolling_codes` accepts windows of up to 64 bits. `reverse_complement_words` returns LSB-first uint64 words with zero padding and an explicit complement XOR mask.

An alphabet ordered ACGT uses XOR 3 for complementation. The packed DNA payload of UCSC twoBit uses the order TCAG, highest pair first, and XOR 2. Its N blocks and masked blocks require separate handling. BAM sequence bytes use the high nibble first and the domain `=ACMGRSVTWYHKDBN`. [UCSC twoBit format](https://genome.ucsc.edu/FAQ/FAQformat.html#format7) · [SAM and BAM specifications](https://samtools.github.io/hts-specs/).
