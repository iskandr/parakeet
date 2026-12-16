"""Generate crisp, 680px architectural & algorithmic SVG diagrams for docs/.

Usage:
  python tools/gen_doc_diagrams.py
"""

from __future__ import annotations

from html import escape
from pathlib import Path

ASSETS = Path(__file__).resolve().parent.parent / "docs" / "assets"

SANS = "'Source Sans 3', Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif"
MONO = "'IBM Plex Mono', 'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, monospace"

# Cohesive palette matching docs/stylesheets/extra.css and docs/assets/bench-*.svg
INK = "#0f172a"
SUB = "#475569"
MUTED = "#64748b"
BORDER = "#cbd5e1"
LINE = "#94a3b8"
BG_SOFT = "#f8fafc"
BG_LIGHT = "#f1f5f9"

GREEN_DARK = "#245744"
GREEN = "#0d9488"
GREEN_BG = "#edf4ef"
GREEN_BD = "#86c5a8"

BLUE_DARK = "#176083"
BLUE = "#2563eb"
BLUE_BG = "#eff6ff"
BLUE_BD = "#93c5fd"

AMBER_DARK = "#92400e"
AMBER_BG = "#fef3c7"
AMBER_BD = "#f59e0b"

RED_DARK = "#991b1b"
RED = "#dc2626"
RED_BG = "#fef2f2"
RED_BD = "#fca5a5"


def _svg_open(width: int, height: int, aria_label: str, extra_defs: str = "") -> str:
  return (
    f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
    f'width="{width}" height="{height}" role="img" aria-label="{escape(aria_label)}">\n'
    f"<defs>\n"
    f'  <marker id="arr" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">\n'
    f'    <path d="M 1 1.5 L 9 5 L 1 8.5 z" fill="{MUTED}"/>\n'
    f"  </marker>\n"
    f'  <marker id="arr-green" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">\n'
    f'    <path d="M 1 1.5 L 9 5 L 1 8.5 z" fill="{GREEN_DARK}"/>\n'
    f"  </marker>\n"
    f'  <marker id="arr-blue" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">\n'
    f'    <path d="M 1 1.5 L 9 5 L 1 8.5 z" fill="{BLUE_DARK}"/>\n'
    f"  </marker>\n"
    f'  <marker id="arr-red" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">\n'
    f'    <path d="M 1 1.5 L 9 5 L 1 8.5 z" fill="{RED}"/>\n'
    f"  </marker>\n"
    f'  <pattern id="hatch" width="7" height="7" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">\n'
    f'    <line x1="0" y1="0" x2="0" y2="7" stroke="#cbd5e1" stroke-width="1.5"/>\n'
    f"  </pattern>\n"
    f"{extra_defs}"
    f"</defs>\n"
    f'<rect x="0.5" y="0.5" width="{width - 1}" height="{height - 1}" rx="10" fill="#ffffff" stroke="{BORDER}"/>\n'
  )


def _title(title: str, subtitle: str) -> str:
  return (
    f'<text x="20" y="28" font-family="{SANS}" font-size="15.5" font-weight="700" fill="{INK}">{escape(title)}</text>\n'
    f'<text x="20" y="46" font-family="{SANS}" font-size="12" fill="{SUB}">{escape(subtitle)}</text>\n'
  )


def _box(
  x: float,
  y: float,
  w: float,
  h: float,
  *,
  fill: str = BG_SOFT,
  stroke: str = BORDER,
  rx: float = 7,
  stroke_width: float = 1.2,
  dash: str = "",
) -> str:
  d = f' stroke-dasharray="{dash}"' if dash else ""
  return (
    f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" '
    f'rx="{rx}" fill="{fill}" stroke="{stroke}" stroke-width="{stroke_width}"{d}/>\n'
  )


def _text(
  x: float,
  y: float,
  text: str,
  *,
  size: float = 12,
  weight: str = "500",
  fill: str = INK,
  anchor: str = "start",
  mono: bool = False,
) -> str:
  fam = MONO if mono else SANS
  return (
    f'<text x="{x:.1f}" y="{y:.1f}" text-anchor="{anchor}" font-family="{fam}" '
    f'font-size="{size}" font-weight="{weight}" fill="{fill}">{escape(text)}</text>\n'
  )


def _pill(
  x: float,
  y: float,
  w: float,
  h: float,
  label: str,
  *,
  fill: str = GREEN_BG,
  stroke: str = GREEN_BD,
  ink: str = GREEN_DARK,
  mono: bool = False,
  size: float = 10.5,
) -> str:
  return _box(x, y, w, h, fill=fill, stroke=stroke, rx=h / 2, stroke_width=1.0) + _text(
    x + w / 2, y + h / 2 + size * 0.34, label, size=size, weight="600", fill=ink, anchor="middle", mono=mono
  )


def _arrow(
  x1: float, y1: float, x2: float, y2: float, *, color: str = MUTED, marker: str = "arr", width: float = 1.6
) -> str:
  return f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{color}" stroke-width="{width}" marker-end="url(#{marker})"/>\n'


# ---------------------------------------------------------------------------
# 1. Compiler pipeline (docs/internals.md)
# ---------------------------------------------------------------------------


def gen_pipeline() -> str:
  """Visual-abstract compilation flow (docs/assets/diag-pipeline.svg)."""
  w, h = 720, 290
  teal_bg, teal_bd, teal_dark = "#f0fdfa", "#0d9488", "#0f766e"
  out = [_svg_open(w, h, "Parakeet compilation pipeline from Python to CPU, CUDA, and Metal")]
  out.append(
    _title(
      "Parakeet Compilation Pipeline",
      "Python array code lowered through 5-op data-parallel IR into native CPU & GPU kernels.",
    )
  )

  # Top chevron flow: 4 crisp stages with generous whitespace & >=11px typography
  stages = [
    (24, 68, 150, 76, BG_SOFT, BORDER, INK, "Python + NumPy", "loops · par.* · wrappers"),
    (198, 68, 150, 76, BLUE_BG, BLUE_BD, BLUE_DARK, "Elaboration", "types · coords · AD"),
    (372, 68, 162, 76, teal_bg, teal_bd, teal_dark, "Data-Parallel IR", "5 ops · fusion · tiling"),
    (558, 68, 138, 76, GREEN_BG, GREEN_BD, GREEN_DARK, "Verified Loops", "ParLoop · SSA"),
  ]
  for idx, (x, y, bw, bh, fill, stroke, hdr, title, sub) in enumerate(stages):
    out.append(_box(x, y, bw, bh, fill=fill, stroke=stroke, rx=10, stroke_width=1.4))
    out.append(f'<circle cx="{x + 18:.1f}" cy="{y + 20:.1f}" r="9" fill="{hdr}"/>\n')
    out.append(_text(x + 18, y + 23.8, str(idx + 1), size=10.5, weight="700", fill="#ffffff", anchor="middle"))
    out.append(_text(x + 34, y + 24.5, title, size=12.5, weight="700", fill=hdr))
    out.append(_text(x + 16, y + 53, sub, size=11.0, weight="500", fill=SUB))
    if idx < 3:
      nx = stages[idx + 1][0]
      out.append(_arrow(x + bw + 3, y + bh / 2, nx - 4, y + bh / 2, color=MUTED, width=1.8))

  # Inspection hooks strip
  out.append(_text(24, 174, "Inspect:", size=11.5, weight="700", fill=MUTED))
  out.append(
    _pill(212, 158, 122, 24, "spec.operators", fill=BLUE_BG, stroke=BLUE_BD, ink=BLUE_DARK, mono=True, size=10.5)
  )
  out.append(
    _pill(386, 158, 134, 24, "show_rewrite()", fill=teal_bg, stroke=teal_bd, ink=teal_dark, mono=True, size=10.5)
  )
  out.append(_pill(582, 158, 90, 24, "spec.ir", fill=GREEN_BG, stroke=GREEN_BD, ink=GREEN_DARK, mono=True, size=10.5))
  for px in (273, 453, 627):
    out.append(
      f'<line x1="{px}" y1="144" x2="{px}" y2="158" stroke="{LINE}" stroke-width="1.1" stroke-dasharray="3,2"/>\n'
    )

  # Clean branching rail to 3 native targets
  out.append(
    f'<path d="M 627 182 L 627 198 L 130 198 L 130 212" fill="none" stroke="{MUTED}" stroke-width="1.6" marker-end="url(#arr)"/>\n'
  )
  out.append(
    f'<path d="M 360 198 L 360 212" fill="none" stroke="{MUTED}" stroke-width="1.6" marker-end="url(#arr)"/>\n'
  )
  out.append(
    f'<path d="M 590 198 L 590 212" fill="none" stroke="{MUTED}" stroke-width="1.6" marker-end="url(#arr)"/>\n'
  )

  targets = [
    (24, 214, 212, 58, BG_SOFT, BORDER, INK, "Host C / CPU", "SIMD · OpenMP · BLAS"),
    (254, 214, 212, 58, GREEN_BG, GREEN_BD, GREEN_DARK, "NVIDIA CUDA", "NVRTC · PTX · Tensor Cores"),
    (484, 214, 212, 58, BLUE_BG, BLUE_BD, BLUE_DARK, "Apple Metal", "MSL · simdgroup_matrix"),
  ]
  for x, y, bw, bh, fill, stroke, hdr, title, sub in targets:
    out.append(_box(x, y, bw, bh, fill=fill, stroke=stroke, rx=10, stroke_width=1.4))
    out.append(_text(x + bw / 2, y + 25, title, size=13.0, weight="700", fill=hdr, anchor="middle"))
    out.append(_text(x + bw / 2, y + 45, sub, size=11.0, weight="500", fill=SUB, anchor="middle"))

  out.append("</svg>\n")
  return "".join(out)


# ---------------------------------------------------------------------------
# 1b. Indexification: array-driven Python -> coordinate-driven Index* IR
# ---------------------------------------------------------------------------


def gen_indexification() -> str:
  w, h = 680, 316
  out = [
    _svg_open(
      w,
      h,
      "Indexification lowers diverse array-driven Python and NumPy operations onto uniform coordinate-driven Index* primitives",
    )
  ]
  out.append(
    _title(
      "Why the 'Index' Prefix? Array-Driven Python → Coordinate-Driven IR",
      "Views, broadcasts, transposes, and par.* operators disappear into integer index expressions.",
    )
  )

  # Column headers
  out.append(_text(24, 72, "SURFACE PYTHON / NUMPY", size=11.0, weight="700", fill=SUB))
  out.append(_text(334, 72, "COORDINATE-DRIVEN IR", size=11.0, weight="700", fill=GREEN_DARK))

  # Top band: Map family -> Map
  y1 = 82
  out.append(_box(24, y1, 260, 100, fill=BG_SOFT, stroke=BORDER, rx=10))
  for idx, code in enumerate(["x[:, None] - y[None, :]", "x.T * 2.0", "par.allpairs(f, x, y)"]):
    ry = y1 + 12 + idx * 28
    out.append(_pill(34, ry, 240, 22, code, fill="#ffffff", stroke=BORDER, ink=INK, mono=True, size=10.5))

  out.append(_arrow(290, y1 + 50, 326, y1 + 50, color=GREEN_DARK, marker="arr-green", width=2.4))

  out.append(_box(334, y1, 326, 100, fill=GREEN_BG, stroke=GREEN_BD, rx=10, stroke_width=1.4))
  out.append(_text(350, y1 + 26, "Map", size=13.5, weight="700", fill=GREEN_DARK, mono=True))
  out.append(_pill(402, y1 + 10, 134, 22, "box (M, N)", fill="#ffffff", stroke=GREEN_BD, ink=GREEN_DARK, size=10.5))
  out.append(_text(350, y1 + 56, "out[i, j] = body(x[i], y[j])", size=11.2, weight="600", fill=INK, mono=True))
  out.append(_text(350, y1 + 80, "Views & broadcasts become index math", size=10.8, weight="500", fill=SUB))

  # Bottom band: Reduce family -> Reduce
  y2 = 196
  out.append(_box(24, y2, 260, 100, fill=BG_SOFT, stroke=BORDER, rx=10))
  for idx, code in enumerate(["np.sum(x * x, axis=1)", "np.argmin(d2, axis=1)", "par.fold(lift, merge, x)"]):
    ry = y2 + 12 + idx * 28
    out.append(_pill(34, ry, 240, 22, code, fill="#ffffff", stroke=BORDER, ink=INK, mono=True, size=10.5))

  out.append(_arrow(290, y2 + 50, 326, y2 + 50, color=BLUE_DARK, marker="arr-blue", width=2.4))

  out.append(_box(334, y2, 326, 100, fill=BLUE_BG, stroke=BLUE_BD, rx=10, stroke_width=1.4))
  out.append(_text(350, y2 + 26, "Reduce", size=13.5, weight="700", fill=BLUE_DARK, mono=True))
  out.append(_pill(424, y2 + 10, 118, 22, "axis 0..K−1", fill="#ffffff", stroke=BLUE_BD, ink=BLUE_DARK, size=10.5))
  out.append(_text(350, y2 + 56, "acc = combine(acc, body(k))", size=11.2, weight="600", fill=INK, mono=True))
  out.append(_text(350, y2 + 80, "One pass fuses sum, argmin, @ & fold", size=10.8, weight="500", fill=SUB))

  out.append("</svg>\n")
  return "".join(out)


# ---------------------------------------------------------------------------
# 2. Algebraic fusion patterns (docs/primitives.md, docs/rewrites.md)
# ---------------------------------------------------------------------------


def gen_fusion() -> str:
  """Visual-abstract memory-pass collapse diagram (docs/assets/diag-fusion.svg)."""
  w, h = 720, 296
  out = [_svg_open(w, h, "Data-parallel fusion collapses multiple memory passes into single-pass loops")]
  out.append(
    _title(
      "Data-Parallel Fusion",
      "Eliminates temporary buffers by collapsing vertical, filtered, and sibling loops.",
    )
  )

  out.append(_text(24, 72, "UNFUSED  (MULTIPLE PASSES)", size=11.0, weight="700", fill=RED_DARK))
  out.append(_text(426, 72, "FUSED  (SINGLE PASS)", size=11.0, weight="700", fill=GREEN_DARK))

  rows = [
    (
      84,
      "Vertical",
      "tanh(x * a) + b",
      ["x * a", "tanh", "+ b"],
      "tanh(x[i] * a) + b",
      "3 passes → 1",
    ),
    (
      154,
      "Filter-Reduce",
      "sum(x[x > 0])",
      ["compact(x>0)", "sum"],
      "sum(x[i] if x[i] > 0)",
      "0 alloc",
    ),
    (
      224,
      "Sibling",
      "x.min(), x.max()",
      ["read x → lo", "read x → hi"],
      "lo, hi = fold2(x)",
      "1 read",
    ),
  ]
  for ry, label, expr, naive_steps, fused_expr, badge in rows:
    # Left: unfused visual memory bars
    out.append(_box(24, ry, 344, 58, fill=BG_SOFT, stroke=BORDER, rx=9))
    out.append(_text(36, ry + 19, label, size=11.5, weight="700", fill=INK))
    out.append(_text(124, ry + 19, expr, size=11.0, weight="500", fill=SUB, mono=True))
    n = len(naive_steps)
    bw = 96 if n == 3 else 148
    gap = 16
    for j, step in enumerate(naive_steps):
      sx = 36 + j * (bw + gap)
      out.append(_pill(sx, ry + 28, bw, 22, step, fill=RED_BG, stroke=RED_BD, ink=RED_DARK, mono=True, size=10.5))
      if j < n - 1:
        out.append(_arrow(sx + bw + 2, ry + 39, sx + bw + gap - 2, ry + 39, color=RED, marker="arr-red", width=1.4))

    # Big transform arrow
    out.append(_arrow(376, ry + 29, 418, ry + 29, color=GREEN_DARK, marker="arr-green", width=2.4))

    # Right: single fused pass
    out.append(_box(426, ry, 270, 58, fill=GREEN_BG, stroke=GREEN_BD, rx=9, stroke_width=1.4))
    out.append(_text(440, ry + 24, fused_expr, size=11.5, weight="700", fill=GREEN_DARK, mono=True))
    out.append(_pill(606, ry + 30, 80, 20, badge, fill=GREEN_DARK, stroke=GREEN_DARK, ink="#ffffff", size=10.5))
    out.append(_text(440, ry + 45, "0 intermediate arrays", size=10.8, weight="500", fill=SUB))

  out.append("</svg>\n")
  return "".join(out)


# ---------------------------------------------------------------------------
# 3. Causal attention: Naive O(T^2) vs Rescaled-Monoid Tiling + Mask Pruning
# ---------------------------------------------------------------------------


def gen_attention_tiling() -> str:
  w, h = 720, 326
  out = [
    _svg_open(w, h, "Causal self-attention compiled from naive O(T^2) NumPy to O(T) tiled monoid with block skipping")
  ]
  out.append(
    _title(
      "Causal Attention: O(T²) Buffers → Single Tiled Kernel",
      "Online monoid tiling removes 3 quadratic buffers; mask pruning skips future blocks.",
    )
  )

  # Left panel: Naive NumPy (visual stacked T×T blocks)
  out.append(_box(24, 66, 224, 240, fill=RED_BG, stroke=RED_BD, rx=10, stroke_width=1.3))
  out.append(_text(40, 90, "Naive Execution", size=13.0, weight="700", fill=RED_DARK))
  out.append(_text(40, 108, "3 × O(T²) DRAM buffers", size=11.0, weight="500", fill=SUB))

  for idx, lbl in enumerate(["scores (T×T)", "exp_s (T×T)", "weights (T×T)"]):
    py = 124 + idx * 42
    out.append(_pill(40, py, 192, 28, lbl, fill="#ffffff", stroke=RED_BD, ink=RED_DARK, mono=True, size=11.0))
    if idx < 2:
      out.append(_arrow(136, py + 28, 136, py + 40, color=RED, marker="arr-red", width=1.6))
  out.append(_arrow(136, 236, 136, 254, color=MUTED, marker="arr", width=1.6))
  out.append(_pill(40, 256, 192, 30, "Output O (T×D)", fill="#ffffff", stroke=BORDER, ink=INK, mono=True, size=11.0))

  # Transition arrow
  out.append(_arrow(256, 186, 294, 186, color=GREEN_DARK, marker="arr-green", width=2.6))

  # Right panel: Parakeet Tiled Kernel
  out.append(_box(302, 66, 394, 240, fill=GREEN_BG, stroke=GREEN_BD, rx=10, stroke_width=1.4))
  out.append(_text(318, 90, "Tiled Monoid + Causal Mask Pruning", size=13.0, weight="700", fill=GREEN_DARK))
  out.append(_text(318, 108, "1 pass · 0 quadratic buffers · O(T·D) output", size=11.0, weight="500", fill=SUB))

  # 4x4 causal tile grid (clean color-coded graphic, larger cells & legible 10.5px labels)
  gx, gy, cell, gap = 332, 130, 36, 4
  out.append(_text(gx + 78, gy - 8, "K / V tiles →", size=10.5, weight="600", fill=SUB, anchor="middle"))
  out.append(
    f'<text x="{gx - 12}" y="{gy + 78}" text-anchor="middle" font-family="{SANS}" '
    f'font-size="10.5" font-weight="600" fill="{SUB}" transform="rotate(-90 {gx - 12} {gy + 78})">Q tiles →</text>\n'
  )
  for r in range(4):
    for c in range(4):
      cx = gx + c * (cell + gap)
      cy = gy + r * (cell + gap)
      if c > r:
        out.append(_box(cx, cy, cell, cell, fill="url(#hatch)", stroke="#cbd5e1", rx=5, stroke_width=1))
        out.append(
          _text(cx + cell / 2, cy + cell / 2 + 4, "skip", size=10.5, weight="600", fill=MUTED, anchor="middle")
        )
      elif c == r:
        out.append(_box(cx, cy, cell, cell, fill=AMBER_BG, stroke=AMBER_BD, rx=5, stroke_width=1.3))
        out.append(
          _text(cx + cell / 2, cy + cell / 2 + 4, "mask", size=10.5, weight="700", fill=AMBER_DARK, anchor="middle")
        )
      else:
        out.append(_box(cx, cy, cell, cell, fill="#d1fae5", stroke=GREEN, rx=5, stroke_width=1.3))
        out.append(
          _text(cx + cell / 2, cy + cell / 2 + 4, "full", size=10.5, weight="700", fill=GREEN_DARK, anchor="middle")
        )

  # Right side: concise On-Chip SRAM monoid state
  sx, sy = 512, 130
  out.append(_box(sx, sy, 168, 156, fill="#ffffff", stroke=GREEN_BD, rx=8, stroke_width=1.2))
  out.append(_text(sx + 84, sy + 24, "On-Chip SRAM", size=12.0, weight="700", fill=GREEN_DARK, anchor="middle"))
  out.append(_text(sx + 14, sy + 48, "Q tile (BM×D)", size=11.0, fill=SUB, mono=True))
  out.append(_text(sx + 14, sy + 68, "K, V   (BN×D)", size=11.0, fill=SUB, mono=True))
  out.append(
    f'<line x1="{sx + 12}" y1="{sy + 82}" x2="{sx + 156}" y2="{sy + 82}" stroke="{BORDER}" stroke-width="1"/>\n'
  )
  out.append(_text(sx + 14, sy + 104, "m : row max", size=11.0, weight="600", fill=INK, mono=True))
  out.append(_text(sx + 14, sy + 124, "l : exp sum", size=11.0, weight="600", fill=INK, mono=True))
  out.append(_text(sx + 14, sy + 144, "o : output", size=11.0, weight="600", fill=INK, mono=True))

  out.append("</svg>\n")
  return "".join(out)


# ---------------------------------------------------------------------------
# 4. Exact 1-NN pairwise fold tiling (docs/primitives.md, docs/algebra.md)
# ---------------------------------------------------------------------------


def gen_pairwise_1nn() -> str:
  w, h = 720, 268
  out = [_svg_open(w, h, "Exact 1-NN tiled pairwise fold avoids O(Q*R) distance matrix while keeping tie order")]
  out.append(
    _title(
      "Exact 1-NN: Tiled Ordered Pairwise Fold",
      "Streams 16×128 score tiles in L1/SRAM left-to-right, preserving exact NumPy tie order.",
    )
  )

  # Left: Visual streaming strip across virtual Q x R matrix
  out.append(_box(24, 66, 296, 184, fill=BG_SOFT, stroke=BORDER, rx=10))
  out.append(_text(40, 90, "Virtual Q × R Grid", size=13.0, weight="700", fill=INK))
  out.append(_text(40, 108, "Never allocated · 64 MiB saved", size=11.0, fill=RED_DARK))

  gx, gy = 40, 122
  out.append(_box(gx, gy, 264, 86, fill="#ffffff", stroke=BORDER, dash="4,3", rx=6))
  out.append(_box(gx + 4, gy + 24, 256, 36, fill=GREEN_BG, stroke=GREEN_BD, rx=4))
  out.append(_box(gx + 8, gy + 28, 56, 28, fill=BG_LIGHT, stroke=BORDER, rx=4))
  out.append(_text(gx + 36, gy + 46, "done", size=10.5, fill=MUTED, anchor="middle"))
  out.append(_box(gx + 70, gy + 28, 68, 28, fill="#d1fae5", stroke=GREEN, rx=4, stroke_width=1.6))
  out.append(_text(gx + 104, gy + 46, "16×128", size=11.0, weight="700", fill=GREEN_DARK, anchor="middle", mono=True))
  out.append(_arrow(gx + 144, gy + 42, gx + 190, gy + 42, color=GREEN_DARK, marker="arr-green", width=1.8))
  out.append(_text(gx + 226, gy + 46, "r₀+=128", size=10.5, weight="600", fill=GREEN_DARK, anchor="middle", mono=True))
  out.append(_text(40, 232, "8 KiB L1 (CPU) · 16 KiB SRAM (GPU)", size=11.0, weight="600", fill=GREEN_DARK))

  out.append(_arrow(328, 158, 364, 158, color=GREEN_DARK, marker="arr-green", width=2.4))

  # Right: Ordered Carry Reduction
  out.append(_box(372, 66, 324, 184, fill=GREEN_BG, stroke=GREEN_BD, rx=10, stroke_width=1.4))
  out.append(_text(388, 90, "Ordered Carry Reduction", size=13.0, weight="700", fill=GREEN_DARK))
  out.append(_text(388, 108, "Tiles merge strictly left-to-right", size=11.0, fill=SUB))

  for i, val in enumerate(["(d₀, i₀)", "(d₁, i₁)", "(d₂, i₂)"]):
    tx = 388 + i * 100
    out.append(_pill(tx, 126, 88, 32, val, fill="#ffffff", stroke=GREEN_BD, ink=GREEN_DARK, mono=True, size=11.0))
    out.append(_arrow(tx + 44, 160, 534, 190, color=GREEN_DARK, marker="arr-green", width=1.5))

  out.append(_box(392, 192, 284, 44, fill="#ffffff", stroke=GREEN, rx=8, stroke_width=1.5))
  out.append(_text(534, 212, "a if a.d <= b.d else b", size=11.5, weight="700", fill=INK, anchor="middle", mono=True))
  out.append(_text(534, 229, "Exact first-index ties & NaNs", size=10.5, fill=GREEN_DARK, anchor="middle"))

  out.append("</svg>\n")
  return "".join(out)


# ---------------------------------------------------------------------------
# 5. Chunkwise state-space duality (docs/algebra.md)
# ---------------------------------------------------------------------------


def gen_chunkwise_scan() -> str:
  w, h = 720, 286
  out = [_svg_open(w, h, "Chunkwise state-space duality turns an O(T) serial recurrence into parallel 4-step chunks")]
  out.append(
    _title(
      "Chunkwise State-Space Duality",
      "Rewrites a serial O(T) recurrence into a 64× shorter scan + parallel matmuls.",
    )
  )

  # Top strip: Serial recurrence
  out.append(_box(24, 66, 672, 66, fill=RED_BG, stroke=RED_BD, rx=10, stroke_width=1.3))
  out.append(_text(40, 88, "Before: Serial O(T) Loop", size=12.5, weight="700", fill=RED_DARK))
  out.append(
    _text(680, 88, "S = a[t]·S + k[t] ⊗ v[t]", size=11.2, weight="600", fill=RED_DARK, mono=True, anchor="end")
  )
  for i, lbl in enumerate(["t=0", "t=1", "t=2", "…", "t=T−1"]):
    bx = 40 + i * 134
    out.append(_pill(bx, 98, 92, 24, lbl, fill="#ffffff", stroke=RED_BD, ink=RED_DARK, mono=True, size=11.0))
    if i < 4:
      out.append(_arrow(bx + 94, 110, bx + 130, 110, color=RED, marker="arr-red", width=1.6))

  out.append(_arrow(360, 134, 360, 156, color=GREEN_DARK, marker="arr-green", width=2.4))

  # Bottom panel: 4 parallel chunkwise steps
  out.append(_box(24, 160, 672, 110, fill=GREEN_BG, stroke=GREEN_BD, rx=10, stroke_width=1.4))
  out.append(
    _text(
      40,
      184,
      "After: 4-Step Parallel Chunkwise Scan  (C = 64 · Tensor Core Ready)",
      size=12.5,
      weight="700",
      fill=GREEN_DARK,
    )
  )

  steps = [
    (40, "#ffffff", GREEN_BD, GREEN_DARK, "1. Intra-chunk", "Parallel matmul"),
    (204, BLUE_BG, BLUE_BD, BLUE_DARK, "2. Summaries", "B[c] = Kᵀ @ V"),
    (368, AMBER_BG, AMBER_BD, AMBER_DARK, "3. Inter-chunk", "T/64 short scan"),
    (532, "#ffffff", GREEN_BD, GREEN_DARK, "4. Readout", "Y + Q @ S[c]"),
  ]
  for idx, (x, fill, stroke, hdr, title, sub) in enumerate(steps):
    out.append(_box(x, 198, 148, 58, fill=fill, stroke=stroke, rx=8, stroke_width=1.2))
    out.append(_text(x + 74, 222, title, size=12.0, weight="700", fill=hdr, anchor="middle"))
    out.append(_text(x + 74, 244, sub, size=10.8, weight="500", fill=SUB, anchor="middle", mono=(idx in (1, 3))))
    if idx < 3:
      out.append(_arrow(x + 150, 227, x + 162, 227, color=GREEN_DARK, marker="arr-green", width=1.8))

  out.append("</svg>\n")
  return "".join(out)


# ---------------------------------------------------------------------------
# 6. Automatic differentiation: Forward vs Reverse & Algebraic Rematerialization
# ---------------------------------------------------------------------------


def gen_autodiff_modes() -> str:
  """Visual-abstract JVP vs VJP flow (docs/assets/diag-autodiff-modes.svg)."""
  w, h = 720, 232
  out = [_svg_open(w, h, "Forward-mode JVP vs reverse-mode VJP data flow")]
  out.append(
    _title(
      "Forward Mode (JVP) vs. Reverse Mode (VJP)",
      "JVP scales with inputs n (O(1) memory); VJP scales with outputs m (ideal for scalar loss).",
    )
  )

  # Forward lane
  out.append(_box(24, 66, 672, 66, fill=BLUE_BG, stroke=BLUE_BD, rx=10, stroke_width=1.3))
  out.append(_text(40, 92, "Forward (JVP)", size=13.0, weight="700", fill=BLUE_DARK))
  out.append(_text(40, 113, "m ≫ n  ·  O(1) memory", size=11.0, weight="500", fill=SUB))
  out.append(_pill(290, 83, 88, 30, "(x, v)", fill="#ffffff", stroke=BLUE_BD, ink=BLUE_DARK, mono=True, size=11.5))
  out.append(_arrow(382, 98, 424, 98, color=BLUE_DARK, marker="arr-blue", width=2.0))
  out.append(_pill(428, 83, 94, 30, "f  +  df", fill="#ffffff", stroke=BLUE_DARK, ink=INK, mono=True, size=11.5))
  out.append(_arrow(526, 98, 568, 98, color=BLUE_DARK, marker="arr-blue", width=2.0))
  out.append(_pill(572, 83, 102, 30, "(y, J·v)", fill=BLUE_DARK, stroke=BLUE_DARK, ink="#ffffff", mono=True, size=11.5))

  # Reverse lane
  out.append(_box(24, 144, 672, 74, fill=GREEN_BG, stroke=GREEN_BD, rx=10, stroke_width=1.3))
  out.append(_text(40, 174, "Reverse (VJP)", size=13.0, weight="700", fill=GREEN_DARK))
  out.append(_text(40, 195, "n ≫ m  ·  scalar loss", size=11.0, weight="500", fill=SUB))
  out.append(_pill(290, 152, 88, 24, "x", fill="#ffffff", stroke=BORDER, ink=INK, mono=True, size=11.0))
  out.append(_arrow(382, 164, 424, 164, color=MUTED, width=1.6))
  out.append(_pill(428, 152, 94, 24, "forward f", fill="#ffffff", stroke=BORDER, ink=INK, mono=True, size=11.0))
  out.append(_arrow(526, 164, 568, 164, color=MUTED, width=1.6))
  out.append(_pill(572, 152, 102, 24, "y + stats", fill="#ffffff", stroke=BORDER, ink=INK, mono=True, size=11.0))

  out.append(_pill(290, 186, 88, 24, "uᵀ·J", fill=GREEN_DARK, stroke=GREEN_DARK, ink="#ffffff", mono=True, size=11.0))
  out.append(_arrow(424, 198, 382, 198, color=GREEN_DARK, marker="arr-green", width=2.0))
  out.append(
    _pill(428, 186, 94, 24, "pullback", fill="#ffffff", stroke=GREEN_DARK, ink=GREEN_DARK, mono=True, size=11.0)
  )
  out.append(_arrow(568, 198, 526, 198, color=GREEN_DARK, marker="arr-green", width=2.0))
  out.append(
    _pill(572, 186, 102, 24, "seed u", fill="#ffffff", stroke=GREEN_DARK, ink=GREEN_DARK, mono=True, size=11.0)
  )

  out.append("</svg>\n")
  return "".join(out)


def gen_rematerialization() -> str:
  """Visual-abstract memory footprint comparison for algebraic rematerialization."""
  w, h = 720, 224
  out = [
    _svg_open(w, h, "Data-parallel rematerialization replaces O(T^2) backward tapes with O(T*D) sufficient statistics")
  ]
  out.append(
    _title(
      "Rematerialization in Reverse-Mode AD",
      "Saves compact sufficient statistics instead of materializing O(T²) or O(M·V) tapes.",
    )
  )

  # Left visual: huge red T x T matrix block
  out.append(_box(24, 66, 304, 140, fill=RED_BG, stroke=RED_BD, rx=10, stroke_width=1.3))
  out.append(_text(40, 90, "Naive Backward Tape", size=13.0, weight="700", fill=RED_DARK))
  # Big T x T square visual
  out.append(_box(44, 104, 84, 84, fill="#fecaca", stroke=RED, rx=6, stroke_width=1.5))
  out.append(_text(86, 143, "S, P", size=12.5, weight="700", fill=RED_DARK, anchor="middle", mono=True))
  out.append(_text(86, 161, "T × T", size=11.5, weight="600", fill=RED_DARK, anchor="middle", mono=True))
  out.append(_text(144, 134, "O(T²) DRAM", size=12.5, weight="700", fill=RED_DARK))
  out.append(_text(144, 155, "Full score & prob", size=11.0, weight="500", fill=SUB))
  out.append(_text(144, 173, "matrices saved", size=11.0, weight="500", fill=SUB))

  # Center arrow
  out.append(_arrow(336, 136, 382, 136, color=GREEN_DARK, marker="arr-green", width=2.6))

  # Right visual: slim T x D vector + tiny SRAM tile
  out.append(_box(390, 66, 306, 140, fill=GREEN_BG, stroke=GREEN_BD, rx=10, stroke_width=1.4))
  out.append(_text(406, 90, "Parakeet Rematerialized VJP", size=13.0, weight="700", fill=GREEN_DARK))
  # Slim T x D bar + tiny lse strip
  out.append(_box(410, 104, 28, 84, fill="#bbf7d0", stroke=GREEN_DARK, rx=5, stroke_width=1.4))
  out.append(_text(424, 150, "O", size=11.5, weight="700", fill=GREEN_DARK, anchor="middle", mono=True))
  out.append(_box(444, 104, 14, 84, fill=GREEN_DARK, stroke=GREEN_DARK, rx=4, stroke_width=1.0))
  out.append(_text(451, 200, "lse", size=10.5, weight="700", fill=GREEN_DARK, anchor="middle", mono=True))
  # Tiny SRAM tile recompute icon
  out.append(_box(472, 128, 34, 34, fill="#ffffff", stroke=GREEN, rx=5, stroke_width=1.5, dash="3,2"))
  out.append(_text(489, 149, "tile", size=10.5, weight="700", fill=GREEN_DARK, anchor="middle", mono=True))
  out.append(_text(520, 134, "O(T·D) saved", size=12.5, weight="700", fill=GREEN_DARK))
  out.append(_text(520, 155, "Recompute P on-chip", size=11.0, weight="500", fill=SUB))
  out.append(_text(520, 173, "tile-by-tile in SRAM", size=11.0, weight="500", fill=SUB))

  out.append("</svg>\n")
  return "".join(out)


# ---------------------------------------------------------------------------
# 7. Core index-space operator traversal & contour diagrams (docs/primitives.md)
# ---------------------------------------------------------------------------


def _grid_cell(
  x: float,
  y: float,
  w: float,
  h: float,
  label: str = "",
  *,
  fill: str = "#ffffff",
  stroke: str = BORDER,
  ink: str = INK,
  size: float = 9.5,
  mono: bool = True,
  weight: str = "600",
  rx: float = 4,
) -> str:
  s = _box(x, y, w, h, fill=fill, stroke=stroke, rx=rx, stroke_width=1.1)
  if label:
    s += _text(
      x + w / 2, y + h / 2 + size * 0.34, label, size=size, weight=weight, fill=ink, anchor="middle", mono=mono
    )
  return s


def gen_op_index_map() -> str:
  w, h = 680, 220
  out = [_svg_open(w, h, "IndexMap traversal and generation contour: independent parallel N-D coordinate grid")]
  out.append(
    _title(
      "IndexMap: Independent N-D Coordinate Generation",
      "Every coordinate (i, j) evaluates f(i, j) in parallel with zero inter-cell dependencies.",
    )
  )

  # Left: coordinate domain grid (all same wave t=0)
  out.append(_text(28, 76, "COORDINATE BOX  (M × N)", size=9.8, weight="700", fill=SUB))
  gx, gy, cw, ch, gap = 28, 86, 44, 24, 4
  for r in range(3):
    for c in range(4):
      cx = gx + c * (cw + gap)
      cy = gy + r * (ch + gap)
      out.append(_grid_cell(cx, cy, cw, ch, f"({r},{c})", fill=GREEN_BG, stroke=GREEN_BD, ink=GREEN_DARK, size=9.2))
  out.append(_text(28, 190, "Contour: all cells at t = 0 (parallel)", size=9.6, fill=GREEN_DARK, weight="600"))

  # Center: independent parallel mapping arrows
  for r in range(3):
    ym = gy + r * (ch + gap) + ch / 2
    out.append(_arrow(226, ym, 396, ym, color=GREEN_DARK, marker="arr-green", width=1.6))
  out.append(
    _pill(
      243, 113, 136, 26, "out[i, j] = f(i, j)", fill="#ffffff", stroke=GREEN_BD, ink=GREEN_DARK, mono=True, size=9.5
    )
  )
  out.append(_text(311, 174, "independent lanes", size=9.5, fill=SUB, anchor="middle"))

  # Right: generated output array
  out.append(_text(408, 76, "OUTPUT ARRAY  (M × N)", size=9.8, weight="700", fill=BLUE_DARK))
  ox = 408
  for r in range(3):
    for c in range(4):
      cx = ox + c * (cw + gap)
      cy = gy + r * (ch + gap)
      out.append(_grid_cell(cx, cy, cw, ch, f"y{r}{c}", fill=BLUE_BG, stroke=BLUE_BD, ink=BLUE_DARK, size=9.5))
  out.append(_text(408, 190, "1-to-1 shape · order-independent", size=9.6, fill=SUB))

  out.append("</svg>\n")
  return "".join(out)


def gen_op_index_reduce() -> str:
  w, h = 680, 224
  out = [_svg_open(w, h, "IndexReduce traversal contour: parallel binary tree reduction vs ordered fold")]
  out.append(
    _title(
      "IndexReduce: Axis Collapse via Reduction Tree or Ordered Carry",
      "Collapses an axis into a scalar via an associative ⊕ tree or left-to-right carry.",
    )
  )

  # Left half: parallel binary tree reduction (associative ⊕)
  out.append(
    _text(24, 74, "ASSOCIATIVE COMBINER  (+, *, min, max)  →  O(log K) DEPTH", size=9.6, weight="700", fill=GREEN_DARK)
  )
  xs = [28 + k * 44 for k in range(8)]
  for k, x in enumerate(xs):
    out.append(_grid_cell(x, 84, 36, 22, f"x{k}", fill=BG_SOFT, stroke=BORDER, ink=INK, size=9.5))

  # Level 1 pairs
  l1 = []
  for p in range(4):
    mx = (xs[2 * p] + xs[2 * p + 1]) / 2
    l1.append(mx)
    out.append(_grid_cell(mx, 124, 36, 20, "⊕", fill=GREEN_BG, stroke=GREEN_BD, ink=GREEN_DARK, size=10.5))
    out.append(_arrow(xs[2 * p] + 18, 106, mx + 12, 124, color=MUTED, marker="arr", width=1.1))
    out.append(_arrow(xs[2 * p + 1] + 18, 106, mx + 24, 124, color=MUTED, marker="arr", width=1.1))

  # Level 2 pairs
  l2 = []
  for p in range(2):
    mx = (l1[2 * p] + l1[2 * p + 1]) / 2
    l2.append(mx)
    out.append(_grid_cell(mx, 160, 36, 20, "⊕", fill=GREEN_BG, stroke=GREEN_BD, ink=GREEN_DARK, size=10.5))
    out.append(_arrow(l1[2 * p] + 18, 144, mx + 12, 160, color=GREEN_DARK, marker="arr-green", width=1.1))
    out.append(_arrow(l1[2 * p + 1] + 18, 144, mx + 24, 160, color=GREEN_DARK, marker="arr-green", width=1.1))

  # Root
  rx = (l2[0] + l2[1]) / 2
  out.append(_grid_cell(rx - 14, 192, 64, 22, "acc", fill=BLUE_BG, stroke=BLUE_BD, ink=BLUE_DARK, size=10))
  out.append(_arrow(l2[0] + 18, 180, rx + 8, 192, color=BLUE_DARK, marker="arr-blue", width=1.3))
  out.append(_arrow(l2[1] + 18, 180, rx + 28, 192, color=BLUE_DARK, marker="arr-blue", width=1.3))

  # Divider
  out.append(f'<line x1="400" y1="68" x2="400" y2="210" stroke="{BORDER}" stroke-width="1" stroke-dasharray="4,3"/>\n')

  # Right half: ordered carry fold (left-to-right merge)
  out.append(_text(418, 74, "ORDERED CARRY  (argmin, par.fold)", size=9.6, weight="700", fill=AMBER_DARK))
  out.append(_text(418, 92, "Tiles merge strictly left-to-right:", size=9.8, fill=SUB))
  for k in range(4):
    bx = 420 + k * 60
    out.append(_grid_cell(bx, 108, 42, 26, f"s{k}", fill=AMBER_BG, stroke=AMBER_BD, ink=AMBER_DARK, size=9.8))
    if k < 3:
      out.append(_arrow(bx + 42, 121, bx + 58, 121, color=AMBER_DARK, marker="arr", width=1.4))
  out.append(_box(420, 152, 236, 56, fill=BG_SOFT, stroke=BORDER, rx=6))
  out.append(_text(432, 171, "State = (best_val, best_idx)", size=9.6, weight="600", fill=INK, mono=True))
  out.append(_text(432, 188, "Preserves exact first-index ties & NaNs", size=9.5, fill=SUB))
  out.append(_text(432, 201, "while still streaming in O(1) registers.", size=9.5, fill=SUB))

  out.append("</svg>\n")
  return "".join(out)


def gen_op_index_scan() -> str:
  w, h = 680, 240
  out = [_svg_open(w, h, "IndexScan traversal contour: prefix dependency chain and 3-stage parallel chunk scan")]
  out.append(
    _title(
      "IndexScan: Prefix Propagation & 3-Stage Parallel Chunk Scan",
      "Each y[i] depends on x[0..i]; associative combiners run in 3 parallel stages.",
    )
  )

  # Top row: inputs split into 2 chunks
  out.append(_text(24, 74, "INPUT  x[0..7]  (PARTITIONED INTO PARALLEL CHUNKS)", size=9.5, weight="700", fill=SUB))
  out.append(_box(22, 82, 304, 52, fill=BG_SOFT, stroke=BORDER, rx=6, dash="4,2"))
  out.append(_box(348, 82, 304, 52, fill=BG_SOFT, stroke=BORDER, rx=6, dash="4,2"))
  out.append(
    _text(174, 95, "Chunk 0  (local scan in parallel)", size=9.2, weight="600", fill=GREEN_DARK, anchor="middle")
  )
  out.append(
    _text(500, 95, "Chunk 1  (local scan in parallel)", size=9.2, weight="600", fill=GREEN_DARK, anchor="middle")
  )

  c0x = [34 + k * 72 for k in range(4)]
  c1x = [360 + k * 72 for k in range(4)]
  for k, x in enumerate(c0x):
    out.append(_grid_cell(x, 102, 52, 24, f"x{k}", fill="#ffffff", stroke=GREEN_BD, ink=INK, size=9.5))
    if k < 3:
      out.append(_arrow(x + 52, 114, x + 70, 114, color=GREEN_DARK, marker="arr-green", width=1.3))
  for k, x in enumerate(c1x):
    out.append(_grid_cell(x, 102, 52, 24, f"x{k + 4}", fill="#ffffff", stroke=GREEN_BD, ink=INK, size=9.5))
    if k < 3:
      out.append(_arrow(x + 52, 114, x + 70, 114, color=GREEN_DARK, marker="arr-green", width=1.3))

  # Vertical arrows drawn BEFORE pill, with x3 arrow kept clear of pill
  for x in c0x:
    out.append(_arrow(x + 26, 126, x + 26, 174, color=MUTED, marker="arr", width=1.0))
  for k, x in enumerate(c1x):
    if k > 0:
      out.append(_arrow(x + 26, 126, x + 26, 174, color=MUTED, marker="arr", width=1.0))

  # Stage 2 carry bridge from chunk 0 total (right edge of x3) -> chunk 1 offset
  out.append(
    f'<path d="M 294 126 L 294 150 L 386 150 L 386 174" fill="none" stroke="{AMBER_BD}" stroke-width="1.8" marker-end="url(#arr)"/>\n'
  )
  out.append(_pill(302, 139, 142, 22, "Stage 2: carry C₀", fill=AMBER_BG, stroke=AMBER_BD, ink=AMBER_DARK, size=9.4))

  # Bottom row: outputs y[0..7] with label cleanly BELOW the row
  for k, x in enumerate(c0x):
    out.append(_grid_cell(x, 176, 52, 24, f"y{k}", fill=BLUE_BG, stroke=BLUE_BD, ink=BLUE_DARK, size=9.5))
  for k, x in enumerate(c1x):
    out.append(_grid_cell(x, 176, 52, 24, f"y{k + 4}", fill=BLUE_BG, stroke=BLUE_BD, ink=BLUE_DARK, size=9.5))

  out.append(
    _text(
      340,
      218,
      "OUTPUT  y[i] = x₀ ⊕ … ⊕ xᵢ  (Stage 3 adds C₀ in parallel · chunkwise scan for affine loops)",
      size=9.3,
      weight="600",
      fill=BLUE_DARK,
      anchor="middle",
    )
  )
  out.append("</svg>\n")
  return "".join(out)


def gen_op_index_filter() -> str:
  w, h = 680, 228
  out = [_svg_open(w, h, "IndexFilter traversal contour: boolean predicate mask compacted via prefix offsets")]
  out.append(
    _title(
      "IndexFilter: Boolean Predicate Compaction",
      "Evaluates pred(i) in parallel, scans kept flags for offsets, and compacts in order.",
    )
  )

  xs = [28 + k * 78 for k in range(8)]
  mask = [1, 0, 1, 1, 0, 0, 1, 0]
  offs = [0, 1, 1, 2, 3, 3, 3, 4]

  out.append(_text(28, 74, "INPUT  x[0..7]   &   PREDICATE  pred(i) ∈ {0, 1}", size=9.5, weight="700", fill=SUB))
  for k, (x, keep, off) in enumerate(zip(xs, mask, offs)):
    if keep:
      out.append(_grid_cell(x, 82, 64, 26, f"x{k}  ✓", fill=GREEN_BG, stroke=GREEN_BD, ink=GREEN_DARK, size=9.5))
      out.append(
        _text(x + 32, 122, f"pos = {off}", size=9.0, fill=GREEN_DARK, anchor="middle", mono=True, weight="600")
      )
    else:
      out.append(_box(x, 82, 64, 26, fill="url(#hatch)", stroke=BORDER, rx=4, stroke_width=1.0))
      out.append(_text(x + 32, 99, f"x{k}  ✗", size=9.5, fill=MUTED, anchor="middle", mono=True))
      out.append(_text(x + 32, 122, "drop", size=9.0, fill=MUTED, anchor="middle"))

  # Output compacted array of length 4 (label placed cleanly BELOW boxes)
  kept_items = [k for k, m in enumerate(mask) if m]
  oxs = [132 + idx * 108 for idx in range(len(kept_items))]
  for out_idx, (src_k, ox) in enumerate(zip(kept_items, oxs)):
    out.append(_arrow(xs[src_k] + 32, 128, ox + 44, 162, color=GREEN_DARK, marker="arr-green", width=1.4))
    out.append(
      _grid_cell(ox, 164, 88, 28, f"out[{out_idx}] = x{src_k}", fill=BLUE_BG, stroke=BLUE_BD, ink=BLUE_DARK, size=9.4)
    )

  out.append(
    _text(
      340,
      210,
      "COMPACTED OUTPUT (K = 4 ≤ N, order preserved): fuses with Reduce into a guarded loop",
      size=9.3,
      weight="600",
      fill=BLUE_DARK,
      anchor="middle",
    )
  )
  out.append("</svg>\n")
  return "".join(out)


def gen_op_index_expand() -> str:
  w, h = 680, 232
  out = [
    _svg_open(w, h, "IndexExpand traversal contour: two-pass count, prefix offsets, and parallel 1-to-K ragged emit")
  ]
  out.append(
    _title(
      "IndexExpand: Two-Pass 1-to-K Ragged Emission",
      "Pass 1 counts outputs and scans CSR offsets; Pass 2 emits each slice in parallel.",
    )
  )

  # Pass 1: input items with counts
  out.append(
    _text(
      24,
      72,
      "PASS 1:  COUNT cᵢ = count_fn(i)   →   PREFIX SUM  offsets = [0, 2, 2, 5, 6]",
      size=9.4,
      weight="700",
      fill=SUB,
    )
  )
  counts = [2, 0, 3, 1]
  starts = [0, 2, 2, 5]
  ixs = [34, 194, 354, 514]
  for i, (ix, c, st) in enumerate(zip(ixs, counts, starts)):
    fill = GREEN_BG if c > 0 else BG_LIGHT
    stroke = GREEN_BD if c > 0 else BORDER
    ink = GREEN_DARK if c > 0 else MUTED
    out.append(_grid_cell(ix, 82, 132, 32, f"i={i}  →  c={c}  (off={st})", fill=fill, stroke=stroke, ink=ink, size=9.3))

  # Pass 2: emitted RaggedArray values buffer of length 6 (label cleanly BELOW boxes)
  slots = [(0, 0), (0, 1), (2, 0), (2, 1), (2, 2), (3, 0)]
  s_colors = {
    0: (GREEN_BG, GREEN_BD, GREEN_DARK),
    2: (BLUE_BG, BLUE_BD, BLUE_DARK),
    3: (AMBER_BG, AMBER_BD, AMBER_DARK),
  }
  sx0 = 40
  sw = 96
  for pos, (src_i, k) in enumerate(slots):
    sx = sx0 + pos * (sw + 5)
    fl, st, ik = s_colors[src_i]
    out.append(_arrow(ixs[src_i] + 66, 114, sx + sw / 2, 162, color=ik, marker="arr", width=1.2))
    out.append(_grid_cell(sx, 164, sw, 28, f"e({src_i}, {k})", fill=fl, stroke=st, ink=ik, size=9.6))

  out.append(
    _text(
      340,
      212,
      "PASS 2: PARALLEL EMIT emit_fn(i, k) → RaggedArray(values, offsets)  (generalizes Filter)",
      size=9.3,
      weight="600",
      fill=BLUE_DARK,
      anchor="middle",
    )
  )
  out.append("</svg>\n")
  return "".join(out)


def gen_op_index_scatter() -> str:
  w, h = 680, 230
  out = [_svg_open(w, h, "IndexScatter traversal contour: irregular data-dependent writes merging into shared bins")]
  out.append(
    _title(
      "IndexScatter: Data-Dependent Indexed Accumulation",
      "Reads (idx[i], val[i]) in parallel and folds colliding writes into bins via ⊕.",
    )
  )

  # Top: source items (idx, val)
  out.append(_text(24, 74, "PARALLEL INPUT STREAM  (idx[i], val[i])", size=9.5, weight="700", fill=SUB))
  items = [(2, "v0"), (0, "v1"), (2, "v2"), (4, "v3"), (0, "v4"), (2, "v5")]
  ixs = [28 + k * 106 for k in range(6)]
  for k, (b, v) in enumerate(items):
    out.append(_grid_cell(ixs[k], 84, 92, 26, f"b={b}, {v}", fill=BG_SOFT, stroke=BORDER, ink=INK, size=9.4))

  # Crossing irregular arrows terminate cleanly above destination bins
  bxs = [44 + b * 124 for b in range(5)]
  hits = {0: 2, 1: 0, 2: 3, 3: 0, 4: 1}
  for k, (b, _) in enumerate(items):
    col = AMBER_DARK if hits[b] > 1 else BLUE_DARK
    mk = "arr" if hits[b] > 1 else "arr-blue"
    out.append(_arrow(ixs[k] + 46, 110, bxs[b] + 54, 162, color=col, marker=mk, width=1.35))

  # Bottom: 5 destination bins (label cleanly BELOW boxes)
  for b in range(5):
    if hits[b] > 1:
      fl, st, ik, lbl = AMBER_BG, AMBER_BD, AMBER_DARK, f"bin[{b}]  ({hits[b]}× ⊕)"
    elif hits[b] == 1:
      fl, st, ik, lbl = BLUE_BG, BLUE_BD, BLUE_DARK, f"bin[{b}]  (1×)"
    else:
      fl, st, ik, lbl = "#ffffff", BORDER, MUTED, f"bin[{b}]  (0)"
    out.append(_grid_cell(bxs[b], 164, 108, 28, lbl, fill=fl, stroke=st, ink=ik, size=9.4))

  out.append(
    _text(
      340,
      212,
      "DESTINATION BINS out[0..B-1]: privatized on CPU · atomicAdd on CUDA · gather adjoint",
      size=9.3,
      weight="600",
      fill=BLUE_DARK,
      anchor="middle",
    )
  )
  out.append("</svg>\n")
  return "".join(out)


def gen_op_index_wavefront() -> str:
  w, h = 680, 266
  out = [
    _svg_open(
      w, h, "IndexWavefront traversal contour: anti-diagonal hyperplanes i+j=d with 3-neighbor causal dependencies"
    )
  ]
  out.append(
    _title(
      "IndexWavefront: Anti-Diagonal Hyperplane Recurrences",
      "Sweeps diagonals d = i + j in order; cells on each diagonal run in parallel in O(M) RAM.",
    )
  )

  # Left: 5x5 grid with 7px gap so all 3 causal arrows have visible shafts
  out.append(_text(24, 72, "2D GRID  (CONTOURS  d = i + j)", size=9.5, weight="700", fill=SUB))
  gx, gy, sz, gap = 24, 82, 28, 7
  active_d = 4
  for i in range(5):
    for j in range(5):
      d = i + j
      cx = gx + j * (sz + gap)
      cy = gy + i * (sz + gap)
      if d < active_d:
        fl, st, ik = BLUE_BG, BLUE_BD, BLUE_DARK
      elif d == active_d:
        fl, st, ik = GREEN_BG, GREEN, GREEN_DARK
      else:
        fl, st, ik = BG_SOFT, BORDER, MUTED
      out.append(_grid_cell(cx, cy, sz, sz, f"d={d}", fill=fl, stroke=st, ink=ik, size=8.4))

  # Draw 3 causal arrows into highlighted cell (2, 2) on active diagonal d=4
  tx = gx + 2 * (sz + gap) + sz / 2
  ty = gy + 2 * (sz + gap) + sz / 2
  out.append(_arrow(tx, gy + 1 * (sz + gap) + sz, tx, gy + 2 * (sz + gap), color=RED, marker="arr-red", width=1.1))
  out.append(_arrow(gx + 1 * (sz + gap) + sz, ty, gx + 2 * (sz + gap), ty, color=RED, marker="arr-red", width=1.1))
  out.append(
    _arrow(
      gx + 1 * (sz + gap) + sz - 1,
      gy + 1 * (sz + gap) + sz - 1,
      gx + 2 * (sz + gap) + 1,
      gy + 2 * (sz + gap) + 1,
      color=RED,
      marker="arr-red",
      width=1.1,
    )
  )

  # Right side: Legend, rolling ring buffer, and N-D note
  rx = 224
  out.append(_box(rx, 82, 434, 76, fill=GREEN_BG, stroke=GREEN_BD, rx=6))
  out.append(
    _text(
      rx + 14,
      102,
      "Active anti-diagonal  d = 4  (all green cells run in parallel)",
      size=10.5,
      weight="700",
      fill=GREEN_DARK,
    )
  )
  out.append(_text(rx + 14, 121, "Each cell (i, j) reads only 3 already-finished neighbors:", size=9.8, fill=INK))
  out.append(
    _text(
      rx + 14,
      140,
      "top (i−1, j)   ·   left (i, j−1)   ·   diag (i−1, j−1)   ∈  {d−1, d−2}",
      size=9.5,
      fill=RED_DARK,
      mono=True,
      weight="600",
    )
  )

  # Rolling ring buffer box
  out.append(_box(rx, 168, 434, 46, fill=BLUE_BG, stroke=BLUE_BD, rx=6))
  out.append(
    _text(
      rx + 14,
      187,
      "Rolling 3-diagonal ring buffer:  O(M) memory (never allocates M × N)",
      size=10.0,
      weight="700",
      fill=BLUE_DARK,
    )
  )
  out.append(
    _text(rx + 14, 203, "Slot d mod 3 writes current wave; reads (d−1) mod 3 and (d−2) mod 3.", size=9.4, fill=SUB)
  )

  # Generalization note
  out.append(_box(rx, 224, 434, 28, fill=AMBER_BG, stroke=AMBER_BD, rx=6))
  out.append(
    _text(
      rx + 14,
      242,
      "N-D generalization: hyperplane  i₀ + i₁ + … + iₖ₋₁ = d  (Issue #116)",
      size=9.4,
      weight="600",
      fill=AMBER_DARK,
    )
  )

  out.append("</svg>\n")
  return "".join(out)


def gen_op_index_tile() -> str:
  w, h = 680, 234
  out = [_svg_open(w, h, "IndexTile traversal contour: coarse parallel output tiles with blocked K-strip SRAM staging")]
  out.append(
    _title(
      "IndexTile: Optimizer-Emitted Blocked Traversal (Hielscher 2013)",
      "Rewrites Map(Reduce) into parallel output tiles staging K-strips in L1 / SRAM.",
    )
  )

  # Left: A strip (BM x BK sliding right) and B strip (BK x BN sliding down)
  out.append(_text(24, 72, "1. STREAM BLOCKED STRIPS  k = 0, Bₖ, 2Bₖ, …", size=9.4, weight="700", fill=SUB))
  # Matrix A with highlighted tile
  out.append(_box(28, 84, 132, 84, fill=BG_SOFT, stroke=BORDER, rx=5))
  out.append(_text(36, 98, "A (M×K)", size=9.2, weight="700", fill=SUB))
  out.append(_box(28, 108, 132, 26, fill=BLUE_BG, stroke=BLUE_BD, rx=3, stroke_width=1.0))
  out.append(_box(68, 108, 36, 26, fill=GREEN_BG, stroke=GREEN, rx=3, stroke_width=1.4))
  out.append(_text(86, 124, "Aₖ", size=9.5, weight="700", fill=GREEN_DARK, anchor="middle", mono=True))
  out.append(_arrow(106, 121, 148, 121, color=GREEN_DARK, marker="arr-green", width=1.4))

  # Matrix B with highlighted tile
  out.append(_box(176, 84, 96, 114, fill=BG_SOFT, stroke=BORDER, rx=5))
  out.append(_text(184, 98, "B (K×N)", size=9.2, weight="700", fill=SUB))
  out.append(_box(212, 104, 28, 94, fill=BLUE_BG, stroke=BLUE_BD, rx=3, stroke_width=1.0))
  out.append(_box(212, 124, 28, 34, fill=GREEN_BG, stroke=GREEN, rx=3, stroke_width=1.4))
  out.append(_text(226, 144, "Bₖ", size=9.5, weight="700", fill=GREEN_DARK, anchor="middle", mono=True))
  out.append(_arrow(226, 160, 226, 190, color=GREEN_DARK, marker="arr-green", width=1.4))

  # Center: Fast memory TileStage box
  out.append(_arrow(278, 138, 306, 138, color=GREEN_DARK, marker="arr-green", width=1.8))
  out.append(_box(310, 84, 174, 114, fill=AMBER_BG, stroke=AMBER_BD, rx=7))
  out.append(_text(397, 104, "TileStage  (L1 / SRAM)", size=10.5, weight="700", fill=AMBER_DARK, anchor="middle"))
  out.append(_box(326, 116, 142, 42, fill="#ffffff", stroke=AMBER_BD, rx=5))
  out.append(_text(397, 134, "acc += Aₖ ⊗ Bₖ", size=10.5, weight="700", fill=INK, anchor="middle", mono=True))
  out.append(_text(397, 149, "register / WMMA / SIMD", size=9.2, fill=SUB, anchor="middle"))
  out.append(_text(397, 178, "Reuses Aₖ Bₙ× and Bₖ Bₘ×", size=9.3, fill=AMBER_DARK, anchor="middle", weight="600"))
  out.append(_text(397, 191, "before touching DRAM again", size=9.3, fill=AMBER_DARK, anchor="middle"))

  # Right: Output matrix C partitioned into parallel tiles
  out.append(_arrow(488, 138, 514, 138, color=BLUE_DARK, marker="arr-blue", width=1.8))
  out.append(_text(520, 72, "2. PARALLEL OUTPUT TILES", size=9.4, weight="700", fill=BLUE_DARK))
  out.append(_box(520, 84, 136, 114, fill=BG_SOFT, stroke=BORDER, rx=5))
  for r in range(3):
    for c in range(3):
      tx = 530 + c * 40
      ty = 96 + r * 32
      is_cur = r == 1 and c == 1
      fl = GREEN_BG if is_cur else BLUE_BG
      st = GREEN if is_cur else BLUE_BD
      ik = GREEN_DARK if is_cur else BLUE_DARK
      out.append(_grid_cell(tx, ty, 36, 28, "Cᵢⱼ" if is_cur else "", fill=fl, stroke=st, ink=ik, size=9.4))

  out.append(
    _text(
      340,
      218,
      "Never written by users: emitted automatically for @, einsum, 1-NN, attention, CCE, and RBF kernels.",
      size=9.3,
      fill=SUB,
      anchor="middle",
    )
  )
  out.append("</svg>\n")
  return "".join(out)


def gen_operator_basis() -> str:
  """Visual-abstract 5-op data-parallel basis with topology glyphs (docs/assets/diag-operator-basis.svg)."""
  w, h = 720, 266
  teal_bg, teal_bd, teal_dark = "#f0fdfa", "#0d9488", "#0f766e"
  out = [_svg_open(w, h, "Parakeet 5-operator data-parallel basis with topology glyphs and IndexTile schedule")]
  out.append(
    _title(
      "The 5-Operator Data-Parallel Basis",
      "Five core dependence patterns cover dense, ragged, recursive, and sparse kernels.",
    )
  )

  ops_spec = [
    ("Map", "1-to-1", "parallel grid", GREEN_BG, GREEN_BD, GREEN_DARK, "map"),
    ("Reduce", "N-to-1", "monoid fold", GREEN_BG, GREEN_BD, GREEN_DARK, "reduce"),
    ("Recur", "causal", "scan & wave", teal_bg, teal_bd, teal_dark, "recur"),
    ("Expand", "1-to-K", "filter & CSR", BLUE_BG, BLUE_BD, BLUE_DARK, "expand"),
    ("Scatter", "N-to-M", "indexed fold", BLUE_BG, BLUE_BD, BLUE_DARK, "scatter"),
  ]
  cw, ch, gap = 124, 128, 13
  for i, (name, tag, sub, fill, stroke, ink, kind) in enumerate(ops_spec):
    x = 24 + i * (cw + gap)
    y = 66
    out.append(_box(x, y, cw, ch, fill=fill, stroke=stroke, rx=10, stroke_width=1.4))
    out.append(_text(x + cw / 2, y + 24, name, size=13.5, weight="700", fill=ink, anchor="middle", mono=True))
    # Crisp miniature topology glyph (y = 98..136)
    gx, gy = x + 22, y + 40
    if kind == "map":
      for k in range(4):
        xx = gx + 10 + k * 20
        out.append(f'<circle cx="{xx}" cy="{gy}" r="3.5" fill="{ink}"/>\n')
        out.append(f'<line x1="{xx}" y1="{gy + 5}" x2="{xx}" y2="{gy + 26}" stroke="{ink}" stroke-width="1.8"/>\n')
        out.append(f'<circle cx="{xx}" cy="{gy + 31}" r="3.5" fill="{ink}"/>\n')
    elif kind == "reduce":
      for k in range(4):
        xx = gx + 10 + k * 20
        out.append(f'<circle cx="{xx}" cy="{gy}" r="3.5" fill="{ink}"/>\n')
        out.append(f'<line x1="{xx}" y1="{gy + 4}" x2="{gx + 40}" y2="{gy + 28}" stroke="{ink}" stroke-width="1.6"/>\n')
      out.append(f'<circle cx="{gx + 40}" cy="{gy + 31}" r="5.5" fill="{ink}"/>\n')
    elif kind == "recur":
      for k in range(4):
        xx = gx + 10 + k * 20
        out.append(f'<circle cx="{xx}" cy="{gy + 16}" r="4" fill="{ink}"/>\n')
        if k < 3:
          out.append(
            f'<line x1="{xx + 5}" y1="{gy + 16}" x2="{xx + 14}" y2="{gy + 16}" stroke="{ink}" stroke-width="2.0"/>\n'
          )
    elif kind == "expand":
      out.append(f'<circle cx="{gx + 18}" cy="{gy}" r="4" fill="{ink}"/>\n')
      out.append(f'<circle cx="{gx + 60}" cy="{gy}" r="4" fill="{ink}" fill-opacity="0.35"/>\n')
      for tx in (gx + 6, gx + 20, gx + 34):
        out.append(f'<line x1="{gx + 18}" y1="{gy + 5}" x2="{tx}" y2="{gy + 27}" stroke="{ink}" stroke-width="1.6"/>\n')
        out.append(f'<circle cx="{tx}" cy="{gy + 31}" r="3.5" fill="{ink}"/>\n')
      out.append(
        f'<line x1="{gx + 60}" y1="{gy + 5}" x2="{gx + 64}" y2="{gy + 27}" stroke="{ink}" stroke-width="1.6"/>\n'
      )
      out.append(f'<circle cx="{gx + 64}" cy="{gy + 31}" r="3.5" fill="{ink}"/>\n')
    else:  # scatter
      src_x = (gx + 10, gx + 30, gx + 50, gx + 70)
      dst_x = (gx + 54, gx + 18, gx + 54, gx + 36)
      for sx, dx in zip(src_x, dst_x):
        out.append(f'<circle cx="{sx}" cy="{gy}" r="3.5" fill="{ink}"/>\n')
        out.append(f'<line x1="{sx}" y1="{gy + 4}" x2="{dx}" y2="{gy + 27}" stroke="{ink}" stroke-width="1.6"/>\n')
      for dx in (gx + 18, gx + 36, gx + 54):
        out.append(f'<circle cx="{dx}" cy="{gy + 31}" r="4.5" fill="{ink}"/>\n')

    out.append(_text(x + cw / 2, y + 98, tag, size=11.5, weight="700", fill=INK, anchor="middle"))
    out.append(_text(x + cw / 2, y + 116, sub, size=10.8, weight="500", fill=SUB, anchor="middle"))

  # Bottom schedule ribbon
  out.append(_box(24, 210, 672, 40, fill=AMBER_BG, stroke=AMBER_BD, rx=9, stroke_width=1.3))
  out.append(_text(42, 234, "IndexTile", size=12.5, weight="700", fill=AMBER_DARK, mono=True))
  out.append(
    _text(
      132,
      234,
      "Optimizer schedule · cache, SRAM & tensor-core blocking (not a 6th op)",
      size=11.5,
      weight="600",
      fill=INK,
    )
  )

  out.append("</svg>\n")
  return "".join(out)


def gen_arrow_wrappers() -> str:
  """Visual-abstract funnel from ecosystem libraries to 5-op IR (docs/assets/diag-arrow-wrappers.svg)."""
  w, h = 720, 296
  teal_bg, teal_bd, teal_dark = "#f0fdfa", "#0d9488", "#0f766e"
  out = [
    _svg_open(w, h, "Library adapters lower NumPy, SciPy, PyTorch, Arrow, and pandas into records and 5 core operators")
  ]
  out.append(
    _title(
      "Library Adapters → 5-Op Core IR",
      "Thin frontends dissolve external containers into zero-copy records — zero library-specific IR.",
    )
  )

  # Top row: 5 clean library pills converging via smooth Bezier curves
  libs = [
    ("NumPy", "arrays"),
    ("PyTorch", "tensors"),
    ("SciPy", "linalg"),
    ("Arrow", "PyCapsule"),
    ("pandas", "frames"),
  ]
  lw, lh, lgap = 124, 48, 13
  for i, (name, sub) in enumerate(libs):
    x = 24 + i * (lw + lgap)
    out.append(_box(x, 66, lw, lh, fill=BLUE_BG, stroke=BLUE_BD, rx=9, stroke_width=1.3))
    out.append(_text(x + lw / 2, 87, name, size=12.5, weight="700", fill=BLUE_DARK, anchor="middle"))
    out.append(_text(x + lw / 2, 104, sub, size=10.8, weight="500", fill=SUB, anchor="middle"))
    cx = x + lw / 2
    out.append(
      f'<path d="M {cx:.1f} 114 C {cx:.1f} 136, 360 128, 360 144" fill="none" stroke="{BLUE_BD}" stroke-width="1.6"/>\n'
    )

  out.append(_arrow(360, 136, 360, 146, color=BLUE_DARK, marker="arr-blue", width=1.8))

  # Middle tier: Zero-copy compile-time records
  out.append(_box(64, 148, 592, 48, fill=AMBER_BG, stroke=AMBER_BD, rx=10, stroke_width=1.3))
  out.append(
    _text(360, 168, "Compile-Time Zero-Copy Records", size=12.0, weight="700", fill=AMBER_DARK, anchor="middle")
  )
  out.append(
    _text(
      360,
      186,
      "Table  ·  MaskedArray  ·  RaggedArray  ·  EncodedArray",
      size=11.2,
      weight="600",
      fill=INK,
      anchor="middle",
      mono=True,
    )
  )

  out.append(_arrow(360, 196, 360, 218, color=teal_dark, marker="arr-teal", width=2.2))

  # Bottom tier: 5-op IR pills
  out.append(_box(24, 220, 672, 60, fill=teal_bg, stroke=teal_bd, rx=10, stroke_width=1.5))
  out.append(
    _text(
      360,
      240,
      "5-Op Data-Parallel Kernel IR  (CPU · CUDA · Metal)",
      size=11.5,
      weight="700",
      fill=teal_dark,
      anchor="middle",
    )
  )
  ops = ("Map", "Reduce", "Recur", "Expand", "Scatter")
  for i, op in enumerate(ops):
    ox = 52 + i * 126
    out.append(_pill(ox, 248, 112, 24, op, fill="#ffffff", stroke=teal_bd, ink=teal_dark, mono=True, size=11.5))

  out.append("</svg>\n")
  return "".join(out)


def gen_compiler_overview() -> str:
  """Visual-abstract compiler architecture (docs/assets/diag-compiler-overview.svg)."""
  w, h = 720, 444
  teal_bg, teal_bd, teal_dark = "#f0fdfa", "#0d9488", "#0f766e"
  extra_defs = (
    '  <marker id="arr-teal" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" '
    'markerHeight="6.5" orient="auto-start-reverse">\n'
    f'    <path d="M 1 1.5 L 9 5 L 1 8.5 z" fill="{teal_dark}"/>\n'
    "  </marker>\n"
  )
  out = [
    _svg_open(
      w,
      h,
      "Parakeet compiler architecture visual abstract: Python frontends through 5-op SSA IR, autodiff, fusion and tiling to CPU, Metal, and CUDA",
      extra_defs=extra_defs,
    )
  ]
  out.append(
    _title(
      "Parakeet Compiler Architecture",
      "Clean five-stage flow from Python array code to native CPU & GPU kernels.",
    )
  )

  # Stage 1: Frontends (clean single strip, 4 pills)
  out.append(_text(24, 72, "1 · SOURCE", size=11.0, weight="700", fill=MUTED))
  src_pills = ("NumPy & views", "Python loops", "par.* adverbs", "PyTorch · pandas · Arrow")
  sx = 128
  for label, pw in zip(src_pills, (124, 112, 118, 184)):
    out.append(_pill(sx, 56, pw, 28, label, fill=BG_SOFT, stroke=BORDER, ink=INK, size=11.0))
    sx += pw + 10
  out.append(_arrow(360, 86, 360, 102, color=MUTED, width=1.8))

  # Stage 2: Type Specialization & Coordinate Lowering
  out.append(_box(24, 104, 672, 54, fill=BLUE_BG, stroke=BLUE_BD, rx=10, stroke_width=1.3))
  out.append(_text(42, 127, "2 · Specialize & Lower to Coordinates", size=13.0, weight="700", fill=BLUE_DARK))
  out.append(
    _text(
      42,
      146,
      "Slices, broadcasts & structs → coordinate maps  ·  Repeated layers → CallSub",
      size=11.0,
      weight="500",
      fill=SUB,
    )
  )
  out.append(_arrow(360, 158, 360, 174, color=teal_dark, marker="arr-teal", width=2.0))

  # Stage 3: 5-Op Value-Level SSA IR & Autodiff (the visual centerpiece!)
  out.append(_box(24, 176, 672, 86, fill=teal_bg, stroke=teal_bd, rx=10, stroke_width=1.6))
  out.append(_text(42, 200, "3 · 5-Op SSA IR & Autodiff", size=13.5, weight="700", fill=teal_dark))
  out.append(
    _pill(
      516, 184, 164, 24, "grad · jvp · vjp · hvp", fill="#ffffff", stroke=teal_bd, ink=teal_dark, mono=True, size=10.8
    )
  )
  for idx, (op_name, desc) in enumerate(
    [
      ("Map", "N-D grid"),
      ("Reduce", "monoid"),
      ("Recur", "scan/wave"),
      ("Expand", "filter/CSR"),
      ("Scatter", "indexed"),
    ]
  ):
    ox = 42 + idx * 129
    out.append(_box(ox, 214, 119, 38, fill="#ffffff", stroke=teal_bd, rx=7, stroke_width=1.2))
    out.append(_text(ox + 59.5, 231, op_name, size=12.0, weight="700", fill=teal_dark, anchor="middle", mono=True))
    out.append(_text(ox + 59.5, 246, desc, size=10.5, weight="500", fill=SUB, anchor="middle"))
  out.append(_arrow(360, 262, 360, 278, color=GREEN_DARK, marker="arr-green", width=2.0))

  # Stage 4: Data-Parallel Fusion & Tiling (2 bold visual cards)
  out.append(_box(24, 280, 326, 64, fill=GREEN_BG, stroke=GREEN_BD, rx=10, stroke_width=1.3))
  out.append(_text(42, 304, "4a · Data-Parallel Fusion", size=13.0, weight="700", fill=GREEN_DARK))
  out.append(_text(42, 325, "Monoid & semiring laws · 0 temp arrays", size=11.0, weight="500", fill=SUB))

  out.append(_box(370, 280, 326, 64, fill=GREEN_BG, stroke=GREEN_BD, rx=10, stroke_width=1.3))
  out.append(_text(388, 304, "4b · Cache & SRAM Tiling", size=13.0, weight="700", fill=GREEN_DARK))
  out.append(_text(388, 325, "FlashAttention · CCE · Tensor Cores", size=11.0, weight="500", fill=SUB))

  out.append(_arrow(360, 344, 360, 362, color=MUTED, width=1.8))

  # Stage 5: Native Targets
  out.append(_text(24, 378, "5 · NATIVE CODEGEN", size=11.0, weight="700", fill=MUTED))
  targets = [
    ("CPU / SIMD", "C · OpenMP", BG_SOFT, BORDER, INK),
    ("CUDA / PTX", "NVRTC · MMA", teal_bg, teal_bd, teal_dark),
    ("Apple Metal", "MSL · GPU", BLUE_BG, BLUE_BD, BLUE_DARK),
    ("BLAS (opt.)", "cublasLt", AMBER_BG, AMBER_BD, AMBER_DARK),
  ]
  for idx, (head, sub, tfill, tstroke, tink) in enumerate(targets):
    tx = 24 + idx * 171
    out.append(_box(tx, 386, 159, 44, fill=tfill, stroke=tstroke, rx=8, stroke_width=1.3))
    out.append(_text(tx + 79.5, 405, head, size=12.0, weight="700", fill=tink, anchor="middle"))
    out.append(_text(tx + 79.5, 422, sub, size=10.8, weight="500", fill=SUB, anchor="middle"))

  out.append("</svg>\n")
  return "".join(out)


# ---------------------------------------------------------------------------
# 16. ExecutionEngine & ExecutionPlan visual abstract (docs/execution-engine.md)
# ---------------------------------------------------------------------------


def gen_execution_engine_diagram() -> str:
  """Visual-abstract ExecutionEngine dispatch, VRAM ladder & I/O boundary."""
  w, h = 720, 446
  teal_bg, teal_bd, teal_dark = "#f0fdfa", "#0d9488", "#0f766e"

  extra_defs = (
    f'  <marker id="arr-teal" viewBox="0 0 10 10" refX="8.5" refY="5" '
    f'markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">\n'
    f'    <path d="M 1 1.5 L 9 5 L 1 8.5 z" fill="{teal_dark}"/>\n'
    f"  </marker>\n"
    f'  <marker id="arr-amber" viewBox="0 0 10 10" refX="8.5" refY="5" '
    f'markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">\n'
    f'    <path d="M 1 1.5 L 9 5 L 1 8.5 z" fill="{AMBER_DARK}"/>\n'
    f"  </marker>\n"
  )

  out = [
    _svg_open(
      w,
      h,
      "ExecutionEngine visual abstract: VRAM budget gauge dispatching direct, 1-stream, and 2-stream modes, smooth degradation ladder, and strict boundary between streaming I/O and the 5-op kernel IR",
      extra_defs=extra_defs,
    )
  ]
  out.append(
    _title(
      "ExecutionEngine: VRAM-Aware Dispatch & I/O Boundary",
      "Matches kernel footprint against live VRAM, degrades smoothly under pressure, keeps I/O out of IR.",
    )
  )

  # --- Zone 1: VRAM Gauge -> 3 Visual Dispatch Modes (y=64..228) ---
  # Left gauge panel (x=24..206)
  out.append(_box(24, 66, 178, 154, fill=BG_SOFT, stroke=BORDER, rx=10, stroke_width=1.3))
  out.append(_text(113, 89, "Live VRAM Check", size=12.5, weight="700", fill=INK, anchor="middle"))
  # Visual vertical VRAM tank gauge
  out.append(_box(48, 102, 46, 98, fill="#ffffff", stroke=BORDER, rx=6, stroke_width=1.3))
  out.append(_box(51, 152, 40, 45, fill=GREEN_BG, stroke=GREEN_BD, rx=3, stroke_width=1.0))
  out.append(_box(51, 134, 40, 16, fill=AMBER_BG, stroke=AMBER_BD, rx=3, stroke_width=1.0))
  # 80% budget dashed line
  out.append(f'<line x1="42" y1="122" x2="100" y2="122" stroke="{RED}" stroke-width="1.6" stroke-dasharray="4,2"/>\n')
  out.append(_text(106, 125, "80% cap", size=10.8, weight="700", fill=RED_DARK))
  out.append(_text(106, 146, "Workspace", size=10.8, weight="600", fill=AMBER_DARK))
  out.append(_text(106, 176, "Footprint", size=10.8, weight="600", fill=GREEN_DARK))
  out.append(_text(113, 214, "IR · Target · VRAM", size=10.5, weight="500", fill=SUB, anchor="middle"))

  # Arrow from gauge to modes
  out.append(_arrow(204, 143, 228, 143, color=GREEN_DARK, marker="arr-green", width=2.2))

  # Right: 3 graphic mode cards with real timeline/block icons (no text walls!)
  modes = [
    (232, "direct", "Fits VRAM · resident", GREEN_BG, GREEN_BD, GREEN_DARK, "direct"),
    (390, "chunked_1stream", "Out-of-core · 1 stream", BLUE_BG, BLUE_BD, BLUE_DARK, "1s"),
    (548, "chunked_2stream", "Overlap · 2 streams", teal_bg, teal_bd, teal_dark, "2s"),
  ]
  for mx, mname, msub, mfill, mstroke, mink, mkind in modes:
    out.append(_box(mx, 66, 148, 154, fill="#ffffff", stroke=mstroke, rx=10, stroke_width=1.4))
    out.append(_pill(mx + 10, 76, 128, 24, mname, fill=mfill, stroke=mstroke, ink=mink, mono=True, size=10.6))
    # Visual graphic in y=112..180
    if mkind == "direct":
      out.append(_box(mx + 22, 118, 104, 48, fill=GREEN_BG, stroke=GREEN_DARK, rx=7, stroke_width=1.5))
      out.append(_text(mx + 74, 146, "Full GPU", size=12.0, weight="700", fill=GREEN_DARK, anchor="middle"))
    elif mkind == "1s":
      for c in range(3):
        cx = mx + 14 + c * 42
        out.append(_box(cx, 126, 32, 32, fill=BLUE_BG, stroke=BLUE_DARK, rx=5, stroke_width=1.3))
        out.append(_text(cx + 16, 146, f"c{c}", size=11.0, weight="700", fill=BLUE_DARK, anchor="middle", mono=True))
        if c < 2:
          out.append(_arrow(cx + 33, 142, cx + 41, 142, color=BLUE_DARK, marker="arr-blue", width=1.3))
    else:
      # Staggered dual-stream H2D / Compute / D2H overlap timeline!
      tracks = [
        (114, 16, 46, AMBER_BG, AMBER_BD, AMBER_DARK, "H2D"),
        (134, 44, 58, teal_bg, teal_bd, teal_dark, "GPU"),
        (154, 78, 46, BLUE_BG, BLUE_BD, BLUE_DARK, "D2H"),
      ]
      for ty, dx, tw, tf, ts, ti, tlbl in tracks:
        out.append(_box(mx + dx, ty, tw, 17, fill=tf, stroke=ts, rx=4, stroke_width=1.1))
        out.append(
          _text(mx + dx + tw / 2, ty + 12.2, tlbl, size=10.5, weight="700", fill=ti, anchor="middle", mono=True)
        )
    out.append(_text(mx + 74, 204, msub, size=10.8, weight="600", fill=SUB, anchor="middle"))

  # --- Zone 2: Smooth VRAM Degradation Ladder (y=236..308) ---
  out.append(_box(24, 236, 672, 68, fill=AMBER_BG, stroke=AMBER_BD, rx=10, stroke_width=1.3))
  out.append(
    _text(40, 257, "Under VRAM Pressure  (Degrade Smoothly, Never OOM)", size=12.0, weight="700", fill=AMBER_DARK)
  )
  steps = [
    (40, "1 · Evict idle arenas"),
    (258, "2 · 2-stream → 1-stream"),
    (488, "3 · Shrink chunk size"),
  ]
  for idx, (sx, label) in enumerate(steps):
    sw = 190 if idx != 1 else 202
    out.append(_pill(sx, 267, sw, 26, label, fill="#ffffff", stroke=AMBER_BD, ink=AMBER_DARK, size=11.0))
    if idx < 2:
      nx = steps[idx + 1][0]
      out.append(_arrow(sx + sw + 4, 280, nx - 4, 280, color=AMBER_DARK, marker="arr-amber", width=1.8))

  # --- Zone 3: Strict Boundary — Host Streaming I/O  |  5-Op Kernel IR (y=324..428) ---
  out.append(_box(24, 326, 262, 100, fill=BG_SOFT, stroke=BORDER, rx=10, stroke_width=1.3, dash="5,3"))
  out.append(_text(155, 349, "Host Streaming I/O", size=12.5, weight="700", fill=INK, anchor="middle"))
  out.append(_text(155, 368, "Outside IR · feeds row batches", size=10.8, weight="500", fill=SUB, anchor="middle"))
  out.append(_pill(42, 382, 72, 26, "Parquet", fill="#ffffff", stroke=BORDER, ink=INK, size=11.0))
  out.append(_pill(120, 382, 70, 26, "Arrow", fill="#ffffff", stroke=BORDER, ink=INK, size=11.0))
  out.append(_pill(196, 382, 72, 26, "BAM", fill="#ffffff", stroke=BORDER, ink=INK, size=11.0))

  # Vertical dashed boundary line + bold arrow across it
  out.append(f'<line x1="312" y1="322" x2="312" y2="430" stroke="{LINE}" stroke-width="1.6" stroke-dasharray="5,4"/>\n')
  out.append(_arrow(288, 376, 338, 376, color=teal_dark, marker="arr-teal", width=2.4))
  out.append(_text(312, 363, "batch", size=10.5, weight="700", fill=teal_dark, anchor="middle"))

  out.append(_box(342, 326, 354, 100, fill=teal_bg, stroke=teal_bd, rx=10, stroke_width=1.5))
  out.append(_text(519, 349, "5-Op Kernel IR  (In-Memory)", size=12.5, weight="700", fill=teal_dark, anchor="middle"))
  out.append(
    _text(519, 368, "Zero file I/O or container schemas in IR", size=10.8, weight="500", fill=SUB, anchor="middle")
  )
  for i, op in enumerate(("Map", "Reduce", "Recur", "Expand", "Scatter")):
    ox = 354 + i * 67
    out.append(_pill(ox, 382, 62, 26, op, fill="#ffffff", stroke=teal_bd, ink=teal_dark, mono=True, size=10.5))

  out.append("</svg>\n")
  return "".join(out)


def main() -> None:
  ASSETS.mkdir(parents=True, exist_ok=True)
  diagrams = {
    "diag-compiler-overview.svg": gen_compiler_overview(),
    "diag-execution-engine.svg": gen_execution_engine_diagram(),
    "diag-pipeline.svg": gen_pipeline(),
    "diag-indexification.svg": gen_indexification(),
    "diag-operator-basis.svg": gen_operator_basis(),
    "diag-arrow-wrappers.svg": gen_arrow_wrappers(),
    "diag-fusion.svg": gen_fusion(),
    "diag-attention-tiling.svg": gen_attention_tiling(),
    "diag-pairwise-1nn.svg": gen_pairwise_1nn(),
    "diag-chunkwise-scan.svg": gen_chunkwise_scan(),
    "diag-autodiff-modes.svg": gen_autodiff_modes(),
    "diag-rematerialization.svg": gen_rematerialization(),
    "op-index-map.svg": gen_op_index_map(),
    "op-index-reduce.svg": gen_op_index_reduce(),
    "op-index-scan.svg": gen_op_index_scan(),
    "op-index-filter.svg": gen_op_index_filter(),
    "op-index-expand.svg": gen_op_index_expand(),
    "op-index-scatter.svg": gen_op_index_scatter(),
    "op-index-wavefront.svg": gen_op_index_wavefront(),
    "op-index-tile.svg": gen_op_index_tile(),
  }
  for name, svg in diagrams.items():
    path = ASSETS / name
    path.write_text(svg, encoding="utf-8")
    print(f"wrote {path} ({len(svg)} bytes)")


if __name__ == "__main__":
  main()
