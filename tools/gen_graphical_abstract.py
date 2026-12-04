"""Generate a publication-quality SVG graphical abstract of the Parakeet compiler pipeline.

Usage::

    python tools/gen_graphical_abstract.py
"""

from __future__ import annotations

import html
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "assets" / "parakeet-compiler-pipeline.svg"

FONT = "Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif"
MONO = "'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, Consolas, monospace"


def _esc(s: str) -> str:
  return html.escape(s, quote=True)


def _tspan_line(x: float, y: float, parts: list[tuple[str, str, str]], size: float = 11.5) -> str:
  spans = "".join(f'<tspan fill="{col}" font-weight="{wt}">{_esc(txt)}</tspan>' for txt, col, wt in parts)
  return f'<text x="{x:.1f}" y="{y:.1f}" font-family="{MONO}" font-size="{size}" xml:space="preserve">{spans}</text>'


def build_svg() -> str:
  W, H = 1280, 790
  BG = "#f8fafc"
  CARD = "#ffffff"
  BORDER = "#cbd5e1"
  TEXT = "#0f172a"
  MUTED = "#475569"
  TEAL = "#0d9488"
  TEAL_DARK = "#0f766e"
  TEAL_BG = "#f0fdfa"
  TEAL_BD = "#99f6e4"
  BLUE = "#2563eb"
  BLUE_BG = "#eff6ff"
  BLUE_BD = "#bfdbfe"
  AMBER = "#d97706"
  AMBER_BG = "#fffbeb"
  AMBER_BD = "#fde68a"
  PURPLE = "#7c3aed"
  PURPLE_BG = "#f5f3ff"
  PURPLE_BD = "#ddd6fe"
  CODE_BG = "#0f172a"
  CODE_FG = "#e2e8f0"
  CODE_KW = "#38bdf8"
  CODE_FN = "#2dd4bf"
  CODE_STR = "#fbbf24"
  CODE_CMT = "#94a3b8"
  RED_BADGE = "#dc2626"
  RED_BG = "#fef2f2"
  RED_BD = "#fecaca"
  GREEN_BADGE = "#059669"
  GREEN_BG = "#ecfdf5"
  GREEN_BD = "#a7f3d0"

  o: list[str] = [
    f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" '
    'aria-label="Parakeet Compiler Pipeline Graphical Abstract: Broadcasted 1-NN from Python to Fused CUDA Kernel">',
    "<defs>",
    '  <marker id="arrow-teal" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">',
    f'    <path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="{TEAL}"/>',
    "  </marker>",
    '  <marker id="arrow-slate" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">',
    f'    <path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="{MUTED}"/>',
    "  </marker>",
    '  <filter id="shadow" x="-2%" y="-2%" width="104%" height="106%">',
    '    <feDropShadow dx="0" dy="2" stdDeviation="3" flood-color="#0f172a" flood-opacity="0.06"/>',
    "  </filter>",
    "</defs>",
    f'<rect x="0.5" y="0.5" width="{W - 1}" height="{H - 1}" rx="14" fill="{BG}" stroke="{BORDER}"/>',
    f'<text x="32" y="40" font-family="{FONT}" font-size="21" font-weight="800" fill="{TEXT}">'
    "Parakeet Compiler Pipeline: From Broadcasted Python to Zero-Allocation GPU Kernels</text>",
    f'<text x="32" y="63" font-family="{FONT}" font-size="13" fill="{MUTED}">'
    "Worked example: Exact Euclidean 1-Nearest Neighbor (Q: 24,576 x 32, R: 98,304 x 32, float32) eliminates a 309 GB intermediate tensor via algebraic fusion and online monoid tiling.</text>",
  ]

  y1, h1 = 84, 278

  # Stage 1: Idiomatic Python / NumPy
  x_s1, w_s1 = 28, 344
  o.append(
    f'<rect x="{x_s1}" y="{y1}" width="{w_s1}" height="{h1}" rx="12" fill="{CARD}" stroke="{BLUE_BD}" stroke-width="1.5" filter="url(#shadow)"/>'
  )
  o.append(f'<rect x="{x_s1}" y="{y1}" width="{w_s1}" height="34" rx="12" fill="{BLUE_BG}"/>')
  o.append(f'<rect x="{x_s1}" y="{y1 + 22}" width="{w_s1}" height="12" fill="{BLUE_BG}"/>')
  o.append(f'<circle cx="{x_s1 + 20}" cy="{y1 + 17}" r="10" fill="{BLUE}"/>')
  o.append(
    f'<text x="{x_s1 + 20}" y="{y1 + 21}" text-anchor="middle" font-family="{FONT}" font-size="11.5" font-weight="700" fill="#fff">1</text>'
  )
  o.append(
    f'<text x="{x_s1 + 38}" y="{y1 + 22}" font-family="{FONT}" font-size="13.5" font-weight="700" fill="{TEXT}">Idiomatic Python / NumPy</text>'
  )

  cb_x, cb_y, cb_w, cb_h = x_s1 + 14, y1 + 46, w_s1 - 28, 128
  o.append(f'<rect x="{cb_x}" y="{cb_y}" width="{cb_w}" height="{cb_h}" rx="8" fill="{CODE_BG}"/>')
  py_lines = [
    [("@par.jit", CODE_STR, "600")],
    [("def ", CODE_KW, "600"), ("nearest_1nn", CODE_FN, "600"), ("(Q, R):", CODE_FG, "400")],
    [("  # Naive broadcast: (M, N, D)", CODE_CMT, "400")],
    [("  diff = Q[:, None, :] - R[None, :, :]", CODE_FG, "400")],
    [("  d2   = np.sum(diff * diff, axis=-1)", CODE_FG, "400")],
    [("  return ", CODE_KW, "600"), ("np.argmin(d2, axis=1)", CODE_FG, "400")],
  ]
  for idx, parts in enumerate(py_lines):
    o.append(_tspan_line(cb_x + 12, cb_y + 22 + idx * 18.5, parts, size=11.0))

  o.append(
    f'<rect x="{x_s1 + 14}" y="{y1 + 186}" width="{w_s1 - 28}" height="78" rx="8" fill="{RED_BG}" stroke="{RED_BD}"/>'
  )
  o.append(
    f'<text x="{x_s1 + 26}" y="{y1 + 206}" font-family="{FONT}" font-size="11.5" font-weight="700" fill="{RED_BADGE}">'
    "Naive Eager Execution Cost</text>"
  )
  o.append(
    f'<text x="{x_s1 + 26}" y="{y1 + 225}" font-family="{FONT}" font-size="11.5" fill="{TEXT}">'
    "diff: (24,576 x 98,304 x 32) = 309 GB</text>"
  )
  o.append(
    f'<text x="{x_s1 + 26}" y="{y1 + 242}" font-family="{FONT}" font-size="11.5" fill="{TEXT}">'
    "d2:   (24,576 x 98,304)      = 9.66 GB</text>"
  )
  o.append(
    f'<text x="{x_s1 + 26}" y="{y1 + 257}" font-family="{FONT}" font-size="10.8" fill="{MUTED}">'
    "NumPy and CuPy immediately OOM.</text>"
  )

  o.append(
    f'<line x1="{x_s1 + w_s1 + 2}" y1="{y1 + h1 / 2:.1f}" x2="{x_s1 + w_s1 + 32}" y2="{y1 + h1 / 2:.1f}" '
    f'stroke="{TEAL}" stroke-width="2.2" marker-end="url(#arrow-teal)"/>'
  )

  # Stage 2: Type Inference & Two-Tier Cache Key
  x_s2, w_s2 = x_s1 + w_s1 + 38, 412
  o.append(
    f'<rect x="{x_s2}" y="{y1}" width="{w_s2}" height="{h1}" rx="12" fill="{CARD}" stroke="{PURPLE_BD}" stroke-width="1.5" filter="url(#shadow)"/>'
  )
  o.append(f'<rect x="{x_s2}" y="{y1}" width="{w_s2}" height="34" rx="12" fill="{PURPLE_BG}"/>')
  o.append(f'<rect x="{x_s2}" y="{y1 + 22}" width="{w_s2}" height="12" fill="{PURPLE_BG}"/>')
  o.append(f'<circle cx="{x_s2 + 20}" cy="{y1 + 17}" r="10" fill="{PURPLE}"/>')
  o.append(
    f'<text x="{x_s2 + 20}" y="{y1 + 21}" text-anchor="middle" font-family="{FONT}" font-size="11.5" font-weight="700" fill="#fff">2</text>'
  )
  o.append(
    f'<text x="{x_s2 + 38}" y="{y1 + 22}" font-family="{FONT}" font-size="13.5" font-weight="700" fill="{TEXT}">Type Inference &amp; Two-Tier Cache Key</text>'
  )

  o.append(
    f'<rect x="{x_s2 + 14}" y="{y1 + 46}" width="{w_s2 - 28}" height="96" rx="8" fill="#f8fafc" stroke="{BORDER}"/>'
  )
  o.append(
    f'<text x="{x_s2 + 26}" y="{y1 + 65}" font-family="{FONT}" font-size="11.5" font-weight="700" fill="{PURPLE}">'
    "Tier 1: Structural Signature (ABI &amp; Layout Lattice)</text>"
  )
  o.append(
    _tspan_line(
      x_s2 + 26,
      y1 + 85,
      [
        ("Q: ", CODE_KW, "700"),
        ("Array(f32, rank=2, ", TEXT, "500"),
        ("Packed(0,1)", TEAL_DARK, "700"),
        (")", TEXT, "500"),
      ],
      size=11.0,
    )
  )
  o.append(
    _tspan_line(
      x_s2 + 26,
      y1 + 103,
      [
        ("R: ", CODE_KW, "700"),
        ("Array(f32, rank=2, ", TEXT, "500"),
        ("Packed(0,1)", TEAL_DARK, "700"),
        (")", TEXT, "500"),
      ],
      size=11.0,
    )
  )
  o.append(
    f'<text x="{x_s2 + 26}" y="{y1 + 123}" font-family="{FONT}" font-size="10.5" fill="{MUTED}">'
    "LayoutKey lattice: Packed(order) &lt; UnitAxis(k) &lt; Strided.</text>"
  )
  o.append(
    f'<text x="{x_s2 + 26}" y="{y1 + 136}" font-family="{FONT}" font-size="10.5" fill="{MUTED}">'
    "Zero runtime strides passed when Packed; inner stride == 1 static.</text>"
  )

  o.append(
    f'<rect x="{x_s2 + 14}" y="{y1 + 152}" width="{w_s2 - 28}" height="112" rx="8" fill="{AMBER_BG}" stroke="{AMBER_BD}"/>'
  )
  o.append(
    f'<text x="{x_s2 + 26}" y="{y1 + 171}" font-family="{FONT}" font-size="11.5" font-weight="700" fill="{AMBER}">'
    "Tier 2: Demand-Driven Shape Guards (DimInfo)</text>"
  )
  o.append(
    _tspan_line(
      x_s2 + 26,
      y1 + 190,
      [("dims: ", MUTED, "600"), ("Q=(M, D), R=(N, D)", TEXT, "600"), ("  [symbolic]", TEAL_DARK, "500")],
      size=10.8,
    )
  )
  o.append(
    _tspan_line(
      x_s2 + 26,
      y1 + 208,
      [("recorded guards: ", MUTED, "600"), ("D == 32 (vec4), M > 1, N > 1", TEXT, "600")],
      size=10.8,
    )
  )
  o.append(
    f'<text x="{x_s2 + 26}" y="{y1 + 229}" font-family="{FONT}" font-size="10.5" fill="{MUTED}">'
    "No recompilation across changing M or N (e.g., 1K vs 100K rows).</text>"
  )
  o.append(
    f'<text x="{x_s2 + 26}" y="{y1 + 244}" font-family="{FONT}" font-size="10.5" fill="{MUTED}">'
    "Only predicates actually queried by passes enter the guard key.</text>"
  )
  o.append(
    f'<text x="{x_s2 + 26}" y="{y1 + 258}" font-family="{FONT}" font-size="10.5" fill="{MUTED}">'
    "Rank is determined by the shape tuple; static axis facts stay lazy.</text>"
  )

  o.append(
    f'<line x1="{x_s2 + w_s2 + 2}" y1="{y1 + h1 / 2:.1f}" x2="{x_s2 + w_s2 + 32}" y2="{y1 + h1 / 2:.1f}" '
    f'stroke="{TEAL}" stroke-width="2.2" marker-end="url(#arrow-teal)"/>'
  )

  # Stage 3: Semantic Data-Parallel Operator IR
  x_s3, w_s3 = x_s2 + w_s2 + 38, 420
  o.append(
    f'<rect x="{x_s3}" y="{y1}" width="{w_s3}" height="{h1}" rx="12" fill="{CARD}" stroke="{TEAL_BD}" stroke-width="1.5" filter="url(#shadow)"/>'
  )
  o.append(f'<rect x="{x_s3}" y="{y1}" width="{w_s3}" height="34" rx="12" fill="{TEAL_BG}"/>')
  o.append(f'<rect x="{x_s3}" y="{y1 + 22}" width="{w_s3}" height="12" fill="{TEAL_BG}"/>')
  o.append(f'<circle cx="{x_s3 + 20}" cy="{y1 + 17}" r="10" fill="{TEAL}"/>')
  o.append(
    f'<text x="{x_s3 + 20}" y="{y1 + 21}" text-anchor="middle" font-family="{FONT}" font-size="11.5" font-weight="700" fill="#fff">3</text>'
  )
  o.append(
    f'<text x="{x_s3 + 38}" y="{y1 + 22}" font-family="{FONT}" font-size="13.5" font-weight="700" fill="{TEXT}">Semantic Data-Parallel Operator IR</text>'
  )

  ir_cards = [
    (
      "diff = IndexMap(shape=(M, N, D), ordered=False)",
      "(i, j, k) -> Q[i, k] - R[j, k]",
      "3D virtual broadcast  (309 GB if materialized)",
    ),
    (
      "d2   = IndexMap(shape=(M, N), ordered=False)",
      "(i, j) -> Fold(add, k < D, diff[i, j, k] ** 2)",
      "Inner contraction over D  (9.66 GB if materialized)",
    ),
    (
      "out  = IndexMap(shape=(M,), ordered=False)",
      "(i,) -> Fold(argmin, j < N, (d2[i, j], j))",
      "Monoidal reduction over N  (98 KB final output)",
    ),
  ]
  for idx, (hdr, body, note) in enumerate(ir_cards):
    cy = y1 + 46 + idx * 74
    o.append(
      f'<rect x="{x_s3 + 14}" y="{cy}" width="{w_s3 - 28}" height="64" rx="7" fill="#f8fafc" stroke="{BORDER}"/>'
    )
    o.append(
      f'<text x="{x_s3 + 24}" y="{cy + 18}" font-family="{MONO}" font-size="10.8" font-weight="700" fill="{TEAL_DARK}">{_esc(hdr)}</text>'
    )
    o.append(
      f'<text x="{x_s3 + 24}" y="{cy + 36}" font-family="{MONO}" font-size="10.8" fill="{TEXT}">{_esc(body)}</text>'
    )
    o.append(
      f'<text x="{x_s3 + 24}" y="{cy + 53}" font-family="{FONT}" font-size="10.3" fill="{MUTED}">{_esc(note)}</text>'
    )
    if idx < 2:
      ax = x_s3 + w_s3 / 2
      o.append(
        f'<line x1="{ax:.1f}" y1="{cy + 64}" x2="{ax:.1f}" y2="{cy + 73}" stroke="{MUTED}" stroke-width="1.6" marker-end="url(#arrow-slate)"/>'
      )

  y2, h2 = 408, 354
  x_s4, w_s4 = 28, 594
  x_s5, w_s5 = x_s4 + w_s4 + 38, 592

  mid_y = (y1 + h1 + y2) / 2
  o.append(
    f'<path d="M {x_s3 + w_s3 / 2:.1f} {y1 + h1 + 1} L {x_s3 + w_s3 / 2:.1f} {mid_y:.1f} '
    f'L {x_s4 + w_s4 / 2:.1f} {mid_y:.1f} L {x_s4 + w_s4 / 2:.1f} {y2 - 5}" '
    f'fill="none" stroke="{TEAL}" stroke-width="2.4" stroke-linejoin="round" marker-end="url(#arrow-teal)"/>'
  )
  pill_x, pill_y, pill_w, pill_h = 460, mid_y - 12, 360, 24
  o.append(
    f'<rect x="{pill_x}" y="{pill_y:.1f}" width="{pill_w}" height="{pill_h}" rx="12" fill="{TEAL_BG}" stroke="{TEAL}"/>'
  )
  o.append(
    f'<text x="{pill_x + pill_w / 2:.1f}" y="{mid_y + 4:.1f}" text-anchor="middle" font-family="{FONT}" font-size="11.2" font-weight="700" fill="{TEAL_DARK}">'
    "Operator-Space Algebraic Optimization + Target Scheduling</text>"
  )

  # Stage 4: Algebraic Rewrites & OpSchedule
  o.append(
    f'<rect x="{x_s4}" y="{y2}" width="{w_s4}" height="{h2}" rx="12" fill="{CARD}" stroke="{TEAL_BD}" stroke-width="1.5" filter="url(#shadow)"/>'
  )
  o.append(f'<rect x="{x_s4}" y="{y2}" width="{w_s4}" height="34" rx="12" fill="{TEAL_BG}"/>')
  o.append(f'<rect x="{x_s4}" y="{y2 + 22}" width="{w_s4}" height="12" fill="{TEAL_BG}"/>')
  o.append(f'<circle cx="{x_s4 + 20}" cy="{y2 + 17}" r="10" fill="{TEAL}"/>')
  o.append(
    f'<text x="{x_s4 + 20}" y="{y2 + 21}" text-anchor="middle" font-family="{FONT}" font-size="11.5" font-weight="700" fill="#fff">4</text>'
  )
  o.append(
    f'<text x="{x_s4 + 38}" y="{y2 + 22}" font-family="{FONT}" font-size="13.5" font-weight="700" fill="{TEXT}">'
    "Algebraic Rewrites in Operator Space &amp; OpSchedule</text>"
  )

  passes = [
    (
      "A. Producer-Consumer Fusion (Eliminates 309 GB diff)",
      ["Inline diff[i, j, k] directly into the k-reduction body; dead-buffer elimination deletes diff."],
      BLUE,
      BLUE_BG,
      BLUE_BD,
      48,
    ),
    (
      "B. Online Monoid Tiling (Eliminates 9.66 GB d2)",
      [
        "argmin(d2, j) forms an associative monoid (best_d2, best_j) with first-index tie semantics.",
        "Tile j in blocks of BN=64 so d2 is consumed in registers and never touches HBM.",
      ],
      TEAL_DARK,
      TEAL_BG,
      TEAL_BD,
      62,
    ),
    (
      "C. Decoupled Target Schedule (OpSchedule on NVIDIA A100)",
      ["i -> BlockX x Thread (BM=128) | j -> Tile(BN=64) staged in SMEM | k -> Unroll(D=32, float4)"],
      PURPLE,
      PURPLE_BG,
      PURPLE_BD,
      48,
    ),
  ]
  py_off = y2 + 44
  for title, desc_lines, fg, bg, bd, bh in passes:
    o.append(f'<rect x="{x_s4 + 14}" y="{py_off}" width="{w_s4 - 28}" height="{bh}" rx="7" fill="{bg}" stroke="{bd}"/>')
    o.append(
      f'<text x="{x_s4 + 24}" y="{py_off + 18}" font-family="{FONT}" font-size="11.3" font-weight="700" fill="{fg}">{_esc(title)}</text>'
    )
    for li, dline in enumerate(desc_lines):
      o.append(
        f'<text x="{x_s4 + 24}" y="{py_off + 36 + li * 15}" font-family="{FONT}" font-size="10.6" fill="{TEXT}">{_esc(dline)}</text>'
      )
    py_off += bh + 8

  ir4_y = py_off + 2
  o.append(f'<rect x="{x_s4 + 14}" y="{ir4_y}" width="{w_s4 - 28}" height="114" rx="8" fill="{CODE_BG}"/>')
  fused_lines = [
    [("# Single Fused Tile Operator (0 bytes intermediate HBM)", CODE_CMT, "400")],
    [
      ("IndexTile", CODE_FN, "700"),
      ("(shape=(M,), schedule=OpSchedule(i: BlockX*Thread, j: Tile(64))) {", CODE_FG, "400"),
    ],
    [
      ("  stage ", CODE_KW, "600"),
      ("q_reg[0..31]  = Q[i, 0..31]", CODE_FG, "400"),
      ("         # registers", CODE_CMT, "400"),
    ],
    [
      ("  acc   ", CODE_KW, "600"),
      ("(best_d2, best_j) = (+inf, 0)", CODE_FG, "400"),
      ("      # monoid identity", CODE_CMT, "400"),
    ],
    [("  for_tile ", CODE_KW, "600"), ("j0 in range(0, N, 64):", CODE_FG, "400")],
    [
      ("    stage ", CODE_KW, "600"),
      ("sh_r[64, 32] = R[j0:j0+64, :]", CODE_FG, "400"),
      ("     # coop SMEM load", CODE_CMT, "400"),
    ],
    [("    combine ", CODE_KW, "600"), ("(best_d2, best_j) (+) argmin_tile(q_reg, sh_r)", CODE_FG, "400")],
  ]
  for idx, parts in enumerate(fused_lines):
    o.append(_tspan_line(x_s4 + 24, ir4_y + 18 + idx * 14.5, parts, size=10.3))

  o.append(
    f'<line x1="{x_s4 + w_s4 + 2}" y1="{y2 + h2 / 2:.1f}" x2="{x_s4 + w_s4 + 32}" y2="{y2 + h2 / 2:.1f}" '
    f'stroke="{TEAL}" stroke-width="2.2" marker-end="url(#arrow-teal)"/>'
  )

  # Stage 5: Generated Single-Pass CUDA Kernel
  o.append(
    f'<rect x="{x_s5}" y="{y2}" width="{w_s5}" height="{h2}" rx="12" fill="{CARD}" stroke="{GREEN_BD}" stroke-width="1.5" filter="url(#shadow)"/>'
  )
  o.append(f'<rect x="{x_s5}" y="{y2}" width="{w_s5}" height="34" rx="12" fill="{GREEN_BG}"/>')
  o.append(f'<rect x="{x_s5}" y="{y2 + 22}" width="{w_s5}" height="12" fill="{GREEN_BG}"/>')
  o.append(f'<circle cx="{x_s5 + 20}" cy="{y2 + 17}" r="10" fill="{GREEN_BADGE}"/>')
  o.append(
    f'<text x="{x_s5 + 20}" y="{y2 + 21}" text-anchor="middle" font-family="{FONT}" font-size="11.5" font-weight="700" fill="#fff">5</text>'
  )
  o.append(
    f'<text x="{x_s5 + 38}" y="{y2 + 22}" font-family="{FONT}" font-size="13.5" font-weight="700" fill="{TEXT}">'
    "Generated Single-Pass CUDA Kernel (NVRTC / PTX)</text>"
  )

  kc_x, kc_y, kc_w, kc_h = x_s5 + 14, y2 + 46, w_s5 - 28, 240
  o.append(f'<rect x="{kc_x}" y="{kc_y}" width="{kc_w}" height="{kc_h}" rx="8" fill="{CODE_BG}"/>')
  cuda_lines = [
    [
      ("__global__ void ", CODE_KW, "600"),
      ("parakeet_nearest_1nn", CODE_FN, "700"),
      ("(const float* Q, const float* R, long* out, long M, long N) {", CODE_FG, "400"),
    ],
    [
      ("  __shared__ float ", CODE_KW, "600"),
      ("sh_r[64][36];", CODE_FG, "400"),
      ("  // padded to avoid SMEM bank conflicts", CODE_CMT, "400"),
    ],
    [("  long i = blockIdx.x * 128 + threadIdx.x;", CODE_FG, "400")],
    [("  float q[32];  ", CODE_FG, "400"), ("// 8x LDG.128 coalesced loads, Packed(0,1) => stride=1", CODE_CMT, "400")],
    [
      ("  if (i < M) for ", CODE_KW, "600"),
      ("(int k = 0; k < 32; k += 4) *(float4*)&q[k] = *(const float4*)&Q[i*32+k];", CODE_FG, "400"),
    ],
    [("  float best_d2 = INFINITY;  long best_j = 0;", CODE_FG, "400")],
    [("  for ", CODE_KW, "600"), ("(long j0 = 0; j0 < N; j0 += 64) {", CODE_FG, "400")],
    [("    // Cooperative tile stage R[j0..j0+64, 0..32] into SMEM", CODE_CMT, "400")],
    [("    load_tile_f4(sh_r, R, j0, N);  __syncthreads();", CODE_FG, "400")],
    [("    #pragma unroll", CODE_STR, "600")],
    [("    for ", CODE_KW, "600"), ("(int tj = 0; tj < 64 && j0 + tj < N; ++tj) {", CODE_FG, "400")],
    [("      float d2 = 0.0f;", CODE_FG, "400")],
    [("      #pragma unroll", CODE_STR, "600")],
    [
      ("      for ", CODE_KW, "600"),
      ("(int k = 0; k < 32; ++k) { float d = q[k] - sh_r[tj][k]; d2 = fmaf(d, d, d2); }", CODE_FG, "400"),
    ],
    [("      if (d2 < best_d2) { best_d2 = d2; best_j = j0 + tj; }", CODE_FG, "400")],
    [("    }  __syncthreads();", CODE_FG, "400")],
    [("  }", CODE_FG, "400")],
    [("  if (i < M) out[i] = best_j;", CODE_FG, "400"), ("  // single coalesced store", CODE_CMT, "400")],
    [("}", CODE_FG, "400")],
  ]
  for idx, parts in enumerate(cuda_lines):
    o.append(_tspan_line(kc_x + 10, kc_y + 17 + idx * 11.9, parts, size=9.6))

  ms_y = y2 + 296
  o.append(
    f'<rect x="{x_s5 + 14}" y="{ms_y}" width="{w_s5 - 28}" height="46" rx="8" fill="{GREEN_BG}" stroke="{GREEN_BD}"/>'
  )
  o.append(
    f'<text x="{x_s5 + 24}" y="{ms_y + 19}" font-family="{FONT}" font-size="11.5" font-weight="700" fill="{GREEN_BADGE}">'
    "Measured Result (24,576 x 98,304 x 32, float32):  1 kernel launch, 0 bytes intermediate HBM</text>"
  )
  o.append(
    f'<text x="{x_s5 + 24}" y="{ms_y + 37}" font-family="{FONT}" font-size="10.5" fill="{TEXT}">'
    "A100 GPU: 30.6 ms (4.3x faster than JAX jit)  |  32-core CPU: 372 ms (3.2x vs PyKeOps, 5.6x vs Faiss)</text>"
  )

  o.append("</svg>")
  return "\n".join(o) + "\n"


def main() -> None:
  svg = build_svg()
  OUT.parent.mkdir(parents=True, exist_ok=True)
  OUT.write_text(svg)
  print(f"Wrote {OUT} ({len(svg)} bytes)")


if __name__ == "__main__":
  main()
