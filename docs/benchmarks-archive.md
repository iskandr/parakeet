# Earlier hardware baselines

Earlier measurements from **24-core AMD EPYC 7B13**, **NVIDIA L4 + 4-thread
CPU**, and **Apple M1 Pro (10 cores)** are preserved here for longitudinal
comparison alongside the current [Benchmarks](release-benchmarks.md) page.

## Contents

* [24-core AMD EPYC 7B13](#24-core-amd-epyc-7b13)
* [NVIDIA L4 &amp; 4-thread CPU](#nvidia-l4-4-thread-cpu)
* [Bioinformatics (Apple M1 Pro, 10 cores)](#bioinformatics-apple-m1-pro-10-cores)

## 24-core AMD EPYC 7B13

<figure markdown="span">
  ![CPU exact 1-NN search latency on 24-core AMD EPYC](assets/bench-1nn-cpu-epyc24.svg)
  <figcaption><strong>Figure A1.</strong> CPU exact 1-NN search (1,024 × 4,096 × 32, float32) on 24-core AMD EPYC 7B13.</figcaption>
</figure>

<figure markdown="span">
  ![CPU Gaussian RBF regression latency on 24-core AMD EPYC](assets/bench-rbf-cpu-epyc24.svg)
  <figcaption><strong>Figure A2.</strong> CPU Gaussian / RBF kernel regression (1,024 × 4,096 × 32, float32) on 24-core AMD EPYC 7B13.</figcaption>
</figure>

<figure markdown="span">
  ![CPU GBDT histogram split latency on 24-core AMD EPYC](assets/bench-split-cpu-epyc24.svg)
  <figcaption><strong>Figure A3.</strong> CPU GBDT histogram split (262,144 × 256 bins) on 24-core AMD EPYC 7B13.</figcaption>
</figure>

## NVIDIA L4 &amp; 4-thread CPU

<figure markdown="span">
  ![GPU exact 1-NN search latency on NVIDIA L4](assets/bench-1nn-gpu-l4.svg)
  <figcaption><strong>Figure A4.</strong> GPU exact 1-NN search latency (1,024 × 4,096 × 32, float32) on NVIDIA L4 across 21 warmed replicates.</figcaption>
</figure>

<figure markdown="span">
  ![CPU exact 1-NN search latency on 4 threads](assets/bench-1nn-cpu.svg)
  <figcaption><strong>Figure A5.</strong> CPU exact 1-NN search latency (1,024 × 4,096 × 32, float32) on 4 threads across 11 warmed replicates.</figcaption>
</figure>

<figure markdown="span">
  ![GPU Gaussian kernel regression latency on NVIDIA L4](assets/bench-rbf-gpu-l4.svg)
  <figcaption><strong>Figure A6.</strong> GPU Gaussian / RBF kernel regression latency (1,024 × 4,096 × 32, float32) on NVIDIA L4 across 21 warmed replicates.</figcaption>
</figure>

<figure markdown="span">
  ![CPU Gaussian kernel regression latency on 4 threads](assets/bench-rbf-cpu.svg)
  <figcaption><strong>Figure A7.</strong> CPU Gaussian / RBF kernel regression latency (1,024 × 4,096 × 32, float32) on 4 threads across 11 warmed replicates.</figcaption>
</figure>

<figure markdown="span">
  ![GPU exact 1-NN latency scaling from 1,024 to 16,384 references on NVIDIA L4](assets/bench-scaling-1nn-latency.svg)
  <figcaption><strong>Figure A8.</strong> Exact 1-NN GPU latency scaling from 1,024 to 16,384 references (Q = 1,024, D = 32) on NVIDIA L4: tiled pairwise fold vs. 1.0.0 materialized baseline.</figcaption>
</figure>

<figure markdown="span">
  ![GBDT histogram and best-split latency on NVIDIA L4](assets/bench-gbdt-l4.svg)
  <figcaption><strong>Figure A9.</strong> GBDT gradient/Hessian histogram accumulation and best-split latency (262,144 × 256 bins) on NVIDIA L4.</figcaption>
</figure>

<figure markdown="span">
  ![Causal self-attention latency on NVIDIA L4](assets/bench-attn-l4.svg)
  <figcaption><strong>Figure A10.</strong> Causal self-attention latency (4 × 512 × 64, float32) on NVIDIA L4.</figcaption>
</figure>

<figure markdown="span">
  ![Linear cross-entropy latency on NVIDIA L4](assets/bench-cce-l4.svg)
  <figcaption><strong>Figure A11.</strong> Linear cross-entropy latency (512 × 128 × 2,048, float32) on NVIDIA L4.</figcaption>
</figure>

<figure markdown="span">
  ![Small nanoGPT training step times on NVIDIA L4](assets/bench-nanogpt-small-l4.svg)
  <figcaption><strong>Figure A12.</strong> Small nanoGPT training step latency (B=16, T=64, C=128, L=2, H=4; forward + backward + Adam) on NVIDIA L4.</figcaption>
</figure>

<figure markdown="span">
  ![Medium nanoGPT training step times on NVIDIA L4](assets/bench-nanogpt-med-l4.svg)
  <figcaption><strong>Figure A13.</strong> Medium nanoGPT training step latency (B=32, T=128, C=256, L=4, H=4; forward + backward + Adam) on NVIDIA L4.</figcaption>
</figure>

## Bioinformatics (Apple M1 Pro, 10 cores)

<figure markdown="span">
  ![Myers 64-bit edit distance latency on Apple M1 Pro](assets/bench-bio-myers-m1pro.svg)
  <figcaption><strong>Figure A14.</strong> Myers 64-bit bit-vector edit distance (1,000 × 256 bp) on Apple M1 Pro (10 cores): Parakeet vs. edlib C++.</figcaption>
</figure>

<figure markdown="span">
  ![Affine-gap Gotoh alignment and traceback latency on Apple M1 Pro](assets/bench-bio-gotoh-m1pro.svg)
  <figcaption><strong>Figure A15.</strong> Affine-gap Gotoh global alignment with full traceback (200 × 128 bp) on Apple M1 Pro: Parakeet vs. Biopython C and Biotite Cython.</figcaption>
</figure>

<figure markdown="span">
  ![SSHash and delta-map long-read RNA mapping latency on Apple M1 Pro](assets/bench-bio-rna-m1pro.svg)
  <figcaption><strong>Figure A16.</strong> SSHash + delta-map long-read RNA mapping (3.01 Mbp across 80 human Ensembl isoforms) on Apple M1 Pro.</figcaption>
</figure>

<figure markdown="span">
  ![2048-bit Tanimoto 1-NN search latency on Apple M1 Pro](assets/bench-bio-tanimoto-m1pro.svg)
  <figcaption><strong>Figure A17.</strong> 2048-bit Morgan fingerprint Tanimoto 1-NN search (256 × 8,192 compounds) on Apple M1 Pro: Parakeet vs. RDKit C++.</figcaption>
</figure>

<figure markdown="span">
  ![Batched Kabsch 3D protein RMSD latency on Apple M1 Pro](assets/bench-bio-kabsch-m1pro.svg)
  <figcaption><strong>Figure A18.</strong> Batched Kabsch 3D protein superposition and RMSD (2,000 × 128 CA atoms) on Apple M1 Pro: Parakeet vs. Biotite and NumPy.</figcaption>
</figure>

<figure markdown="span">
  ![6-channel BAM pileup latency on Apple M1 Pro](assets/bench-bio-pileup-m1pro.svg)
  <figcaption><strong>Figure A19.</strong> Single-pass 6-channel BAM alignment pileup (2M observations) on Apple M1 Pro: Parakeet fused <code>IndexScatter</code> vs. NumPy 6× <code>bincount</code>.</figcaption>
</figure>
