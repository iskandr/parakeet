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
  w, h = 680, 316
  out = [_svg_open(w, h, "Parakeet compiler pipeline from Python to CPU, Metal, and CUDA")]
  out.append(
    _title(
      "Parakeet Compilation Pipeline",
      "Staged elaboration, algebraic operator optimization, loop lowering, and multi-target codegen.",
    )
  )

  # Top row: 4 main stages
  stages = [
    (
      20,
      66,
      134,
      88,
      BG_SOFT,
      BORDER,
      INK,
      "1. Python Source",
      ["@par.jit function", "NumPy, loops, par.*", "+ argument type key"],
    ),
    (
      176,
      66,
      146,
      88,
      BLUE_BG,
      BLUE_BD,
      BLUE_DARK,
      "2. Elaboration",
      ["Staged interpreter", "Delayed arrays", "AD tape (grad / jvp)"],
    ),
    (
      344,
      66,
      156,
      88,
      GREEN_BG,
      GREEN_BD,
      GREEN_DARK,
      "3. Operator Algebra",
      ["Index* operator IR", "Algebraic rewrite passes", "Fusion & monoidal tiling"],
    ),
    (
      522,
      66,
      138,
      88,
      BG_SOFT,
      BORDER,
      INK,
      "4. Lowered Loop IR",
      ["ParLoop & ForRange", "Flat buffer offsets", "Verified static SSA"],
    ),
  ]
  for x, y, bw, bh, fill, stroke, hdr, title, lines in stages:
    out.append(_box(x, y, bw, bh, fill=fill, stroke=stroke))
    out.append(_text(x + bw / 2, y + 22, title, size=12, weight="700", fill=hdr, anchor="middle"))
    out.append(
      f'<line x1="{x + 10:.1f}" y1="{y + 30:.1f}" x2="{x + bw - 10:.1f}" y2="{y + 30:.1f}" stroke="{stroke}" stroke-opacity="0.7" stroke-width="1"/>\n'
    )
    for idx, line in enumerate(lines):
      out.append(_text(x + bw / 2, y + 48 + idx * 15, line, size=10.8, weight="400", fill=SUB, anchor="middle"))

  out.append(_arrow(154, 110, 174, 110))
  out.append(_arrow(322, 110, 342, 110))
  out.append(_arrow(500, 110, 520, 110))

  # Inspection hooks strip
  out.append(_text(20, 178, "Inspect:", size=11, weight="600", fill=MUTED))
  out.append(
    _pill(205, 164, 108, 22, "spec.operators", fill=BLUE_BG, stroke=BLUE_BD, ink=BLUE_DARK, mono=True, size=10)
  )
  out.append(
    _pill(348, 164, 148, 22, "par.show_rewrite()", fill=GREEN_BG, stroke=GREEN_BD, ink=GREEN_DARK, mono=True, size=10)
  )
  out.append(_pill(550, 164, 82, 22, "spec.ir", fill=BG_LIGHT, stroke=BORDER, ink=INK, mono=True, size=10))

  # Dashed connectors down from stages to inspect pills
  for px in (259, 422, 591):
    out.append(
      f'<line x1="{px}" y1="154" x2="{px}" y2="164" stroke="{LINE}" stroke-width="1" stroke-dasharray="2,2"/>\n'
    )

  # Branching arrows from stage 4 down to 3 codegen backends
  out.append(
    f'<path d="M 591 186 L 591 208 L 122 208 L 122 222" fill="none" stroke="{MUTED}" stroke-width="1.5" marker-end="url(#arr)"/>\n'
  )
  out.append(
    f'<path d="M 340 208 L 340 222" fill="none" stroke="{MUTED}" stroke-width="1.5" marker-end="url(#arr)"/>\n'
  )
  out.append(
    f'<path d="M 558 208 L 558 222" fill="none" stroke="{MUTED}" stroke-width="1.5" marker-end="url(#arr)"/>\n'
  )
  out.append(_text(20, 200, "Codegen & runtime:", size=11, weight="600", fill=MUTED))

  # Bottom row: 3 targets
  backends = [
    (
      20,
      224,
      204,
      74,
      BG_SOFT,
      BORDER,
      INK,
      "Host C (CPU & Orchestration)",
      "Thread pool · OpenMP · GCD · BLAS",
      "spec.source  →  cached .so / .dylib",
    ),
    (
      238,
      224,
      204,
      74,
      GREEN_BG,
      GREEN_BD,
      GREEN_DARK,
      "NVIDIA CUDA",
      "NVRTC · Shared SRAM · TF32 WMMA",
      "spec.kernels  →  device-resident",
    ),
    (
      456,
      224,
      204,
      74,
      BLUE_BG,
      BLUE_BD,
      BLUE_DARK,
      "Apple Metal",
      "MSL · Threadgroup · simdgroup_matrix",
      "spec.kernels  →  unified memory",
    ),
  ]
  for x, y, bw, bh, fill, stroke, hdr, title, sub1, sub2 in backends:
    out.append(_box(x, y, bw, bh, fill=fill, stroke=stroke))
    out.append(_text(x + bw / 2, y + 22, title, size=11.8, weight="700", fill=hdr, anchor="middle"))
    out.append(_text(x + bw / 2, y + 41, sub1, size=10.5, weight="400", fill=SUB, anchor="middle"))
    out.append(_text(x + bw / 2, y + 59, sub2, size=9.8, weight="500", fill=MUTED, anchor="middle", mono=True))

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
  out.append(_text(20, 72, "SURFACE PYTHON / NUMPY / PAR.*", size=10.2, weight="700", fill=SUB))
  out.append(_text(324, 72, "INDEX-SPACE PRIMITIVE", size=10.2, weight="700", fill=GREEN_DARK))

  # Top band: Map family -> IndexMap
  y1 = 82
  out.append(_box(20, y1, 260, 108, fill=BG_SOFT, stroke=BORDER))
  map_inputs = [
    ("x[:, None] - y[None, :]", "broadcast"),
    ("x.T * 2.0", "transpose + ufunc"),
    ("par.allpairs(f, x, y)", "pairwise map"),
    ("[f(xi) for xi in x]", "comprehension"),
  ]
  for idx, (code, tag) in enumerate(map_inputs):
    ry = y1 + 10 + idx * 23
    out.append(_box(28, ry, 244, 19, fill="#ffffff", stroke=BORDER, rx=4, stroke_width=1.0))
    out.append(_text(35, ry + 13, code, size=9.6, weight="600", fill=INK, mono=True))
    out.append(_text(265, ry + 13, tag, size=9.2, fill=MUTED, anchor="end"))

  out.append(_arrow(284, y1 + 54, 316, y1 + 54, color=GREEN_DARK, marker="arr-green", width=2.0))

  out.append(_box(324, y1, 336, 108, fill=GREEN_BG, stroke=GREEN_BD))
  out.append(_text(338, y1 + 21, "IndexMap", size=12.5, weight="700", fill=GREEN_DARK, mono=True))
  out.append(
    _pill(422, y1 + 7, 134, 20, "coordinate box (M, N)", fill="#ffffff", stroke=GREEN_BD, ink=GREEN_DARK, size=9.5)
  )
  out.append(_box(338, y1 + 34, 308, 42, fill="#ffffff", stroke=GREEN_BD, rx=5, stroke_width=1.0))
  out.append(_text(348, y1 + 51, "for (i, j) in (0..M-1, 0..N-1):", size=9.8, weight="600", fill=INK, mono=True))
  out.append(_text(348, y1 + 67, "  out[i, j] = body(x[i], y[j])", size=9.8, fill=SUB, mono=True))
  out.append(
    _text(
      338,
      y1 + 95,
      "No array operands: broadcasts & views become index math",
      size=9.5,
      weight="500",
      fill=GREEN_DARK,
    )
  )

  # Bottom band: Reduce family -> IndexReduce
  y2 = 202
  out.append(_box(20, y2, 260, 96, fill=BG_SOFT, stroke=BORDER))
  red_inputs = [
    ("np.sum(x * x, axis=1)", "reduction"),
    ("np.argmin(d2, axis=1)", "value + index"),
    ("par.fold(lift, merge, x)", "ordered carry"),
    ("par.ireduce(f, (K,))", "index reduction"),
  ]
  for idx, (code, tag) in enumerate(red_inputs):
    ry = y2 + 7 + idx * 21
    out.append(_box(28, ry, 244, 18, fill="#ffffff", stroke=BORDER, rx=4, stroke_width=1.0))
    out.append(_text(35, ry + 12.5, code, size=9.4, weight="600", fill=INK, mono=True))
    out.append(_text(265, ry + 12.5, tag, size=9.0, fill=MUTED, anchor="end"))

  out.append(_arrow(284, y2 + 48, 316, y2 + 48, color=BLUE_DARK, marker="arr-blue", width=2.0))

  out.append(_box(324, y2, 336, 96, fill=BLUE_BG, stroke=BLUE_BD))
  out.append(_text(338, y2 + 21, "IndexReduce", size=12.5, weight="700", fill=BLUE_DARK, mono=True))
  out.append(
    _pill(444, y2 + 7, 134, 20, "reduction axis (0..K-1)", fill="#ffffff", stroke=BLUE_BD, ink=BLUE_DARK, size=9.5)
  )
  out.append(_box(338, y2 + 32, 308, 38, fill="#ffffff", stroke=BLUE_BD, rx=5, stroke_width=1.0))
  out.append(_text(348, y2 + 48, "fold (⊕, carries) over k in 0..K-1:", size=9.8, weight="600", fill=INK, mono=True))
  out.append(_text(348, y2 + 63, "  acc = combine(acc, body(k))", size=9.8, fill=SUB, mono=True))
  out.append(
    _text(
      338,
      y2 + 86,
      "One fusion & tiling pass handles sum, argmin, @, einsum & fold",
      size=9.5,
      weight="500",
      fill=BLUE_DARK,
    )
  )

  out.append("</svg>\n")
  return "".join(out)


# ---------------------------------------------------------------------------
# 2. Algebraic fusion patterns (docs/primitives.md, docs/rewrites.md)
# ---------------------------------------------------------------------------


def gen_fusion() -> str:
  w, h = 680, 294
  out = [_svg_open(w, h, "Vertical, filter-reduce, and sibling fusion eliminate intermediate arrays")]
  out.append(
    _title(
      "Algebraic Fusion: Collapsing Memory Passes",
      "Producer-consumer chains, boolean filters, and sibling passes merge before loop lowering.",
    )
  )

  # Column headers
  out.append(_text(20, 72, "NAIVE NUMPY (ALLOCATES INTERMEDIATES)", size=10.2, weight="700", fill=RED_DARK))
  out.append(_text(404, 72, "PARAKEET FUSED (SINGLE PASS)", size=10.2, weight="700", fill=GREEN_DARK))

  # Row 1: Vertical fusion
  r1 = 82
  out.append(_box(20, r1, 344, 58, fill=BG_SOFT, stroke=BORDER))
  out.append(_text(30, r1 + 16, "Vertical:", size=10.5, weight="700", fill=SUB))
  out.append(_text(82, r1 + 16, "np.tanh(x * a) + b", size=10.5, weight="600", fill=INK, mono=True))
  out.append(_pill(30, r1 + 26, 42, 22, "x", fill="#ffffff", stroke=BORDER, ink=INK, mono=True))
  out.append(_arrow(72, r1 + 37, 88, r1 + 37, width=1.3))
  out.append(_pill(90, r1 + 26, 74, 22, "tmp1 = x*a", fill=RED_BG, stroke=RED_BD, ink=RED_DARK, mono=True, size=9.5))
  out.append(_arrow(164, r1 + 37, 180, r1 + 37, width=1.3))
  out.append(_pill(182, r1 + 26, 86, 22, "tmp2 = tanh", fill=RED_BG, stroke=RED_BD, ink=RED_DARK, mono=True, size=9.5))
  out.append(_arrow(268, r1 + 37, 284, r1 + 37, width=1.3))
  out.append(_pill(286, r1 + 26, 68, 22, "y = + b", fill="#ffffff", stroke=BORDER, ink=INK, mono=True, size=9.5))

  out.append(_arrow(368, r1 + 29, 398, r1 + 29, color=GREEN_DARK, marker="arr-green", width=2.0))

  out.append(_box(404, r1, 256, 58, fill=GREEN_BG, stroke=GREEN_BD))
  out.append(
    _pill(
      416,
      r1 + 10,
      174,
      22,
      "y[i] = tanh(x[i]*a) + b",
      fill="#ffffff",
      stroke=GREEN_BD,
      ink=GREEN_DARK,
      mono=True,
      size=9.6,
    )
  )
  out.append(_pill(596, r1 + 10, 54, 22, "1 pass", fill=GREEN_DARK, stroke=GREEN_DARK, ink="#ffffff", size=9.8))
  out.append(_text(416, r1 + 48, "0 temporaries · 3 memory passes → 1", size=10.5, weight="500", fill=GREEN_DARK))

  # Row 2: Filter + Reduce fusion
  r2 = 152
  out.append(_box(20, r2, 344, 58, fill=BG_SOFT, stroke=BORDER))
  out.append(_text(30, r2 + 16, "Filter-Reduce:", size=10.5, weight="700", fill=SUB))
  out.append(_text(112, r2 + 16, "np.sum(x[x > 0])", size=10.5, weight="600", fill=INK, mono=True))
  out.append(_pill(30, r2 + 26, 42, 22, "x", fill="#ffffff", stroke=BORDER, ink=INK, mono=True))
  out.append(_arrow(72, r2 + 37, 90, r2 + 37, width=1.3))
  out.append(
    _pill(92, r2 + 26, 134, 22, "kept = compact(x>0)", fill=RED_BG, stroke=RED_BD, ink=RED_DARK, mono=True, size=9.5)
  )
  out.append(_arrow(226, r2 + 37, 244, r2 + 37, width=1.3))
  out.append(_pill(246, r2 + 26, 108, 22, "sum(kept)", fill="#ffffff", stroke=BORDER, ink=INK, mono=True, size=9.5))

  out.append(_arrow(368, r2 + 29, 398, r2 + 29, color=GREEN_DARK, marker="arr-green", width=2.0))

  out.append(_box(404, r2, 256, 58, fill=GREEN_BG, stroke=GREEN_BD))
  out.append(
    _pill(
      416, r2 + 10, 174, 22, "sum(x[i] if x[i]>0)", fill="#ffffff", stroke=GREEN_BD, ink=GREEN_DARK, mono=True, size=9.6
    )
  )
  out.append(_pill(596, r2 + 10, 54, 22, "0 alloc", fill=GREEN_DARK, stroke=GREEN_DARK, ink="#ffffff", size=9.8))
  out.append(_text(416, r2 + 48, "No index array · no gather bounds check", size=10.5, weight="500", fill=GREEN_DARK))

  # Row 3: Sibling fusion
  r3 = 222
  out.append(_box(20, r3, 344, 58, fill=BG_SOFT, stroke=BORDER))
  out.append(_text(30, r3 + 16, "Sibling:", size=10.5, weight="700", fill=SUB))
  out.append(_text(80, r3 + 16, "x.min(), x.max()", size=10.5, weight="600", fill=INK, mono=True))
  out.append(
    _pill(30, r3 + 26, 148, 22, "Pass 1: read x → lo", fill=RED_BG, stroke=RED_BD, ink=RED_DARK, mono=True, size=9.5)
  )
  out.append(
    _pill(190, r3 + 26, 162, 22, "Pass 2: read x → hi", fill=RED_BG, stroke=RED_BD, ink=RED_DARK, mono=True, size=9.5)
  )

  out.append(_arrow(368, r3 + 29, 398, r3 + 29, color=GREEN_DARK, marker="arr-green", width=2.0))

  out.append(_box(404, r3, 256, 58, fill=GREEN_BG, stroke=GREEN_BD))
  out.append(
    _pill(
      416, r3 + 10, 174, 22, "lo, hi = fold2(x)", fill="#ffffff", stroke=GREEN_BD, ink=GREEN_DARK, mono=True, size=9.6
    )
  )
  out.append(_pill(596, r3 + 10, 54, 22, "1 read", fill=GREEN_DARK, stroke=GREEN_DARK, ink="#ffffff", size=9.8))
  out.append(
    _text(416, r3 + 48, "Also fuses sibling maps & same-key scatters", size=10.5, weight="500", fill=GREEN_DARK)
  )

  out.append("</svg>\n")
  return "".join(out)


# ---------------------------------------------------------------------------
# 3. Causal attention: Naive O(T^2) vs Rescaled-Monoid Tiling + Mask Pruning
# ---------------------------------------------------------------------------


def gen_attention_tiling() -> str:
  w, h = 680, 338
  out = [
    _svg_open(w, h, "Causal self-attention compiled from naive O(T^2) NumPy to O(T) tiled monoid with block skipping")
  ]
  out.append(
    _title(
      "Causal Attention: O(T²) Buffers → Single Tiled Kernel",
      "Rescaled-monoid tiling drops 3 quadratic buffers; mask pruning skips upper-triangle blocks.",
    )
  )

  # Left panel: Naive NumPy
  out.append(_box(20, 62, 232, 258, fill=BG_SOFT, stroke=BORDER))
  out.append(_text(34, 83, "Naive NumPy Execution", size=12.5, weight="700", fill=RED_DARK))
  out.append(_text(34, 99, "4 passes · 3 × O(T²) buffers in RAM", size=10.8, fill=SUB))

  out.append(
    _pill(36, 112, 200, 24, "Inputs: Q, K, V  (T × D)", fill="#ffffff", stroke=BORDER, ink=INK, mono=True, size=10)
  )
  out.append(_arrow(136, 136, 136, 150, color=RED, marker="arr-red", width=1.4))
  out.append(
    _pill(36, 152, 200, 26, "1. scores  (T × T)  alloc", fill=RED_BG, stroke=RED_BD, ink=RED_DARK, mono=True, size=10)
  )
  out.append(_arrow(136, 178, 136, 192, color=RED, marker="arr-red", width=1.4))
  out.append(
    _pill(36, 194, 200, 26, "2. exp_s   (T × T)  alloc", fill=RED_BG, stroke=RED_BD, ink=RED_DARK, mono=True, size=10)
  )
  out.append(_arrow(136, 220, 136, 234, color=RED, marker="arr-red", width=1.4))
  out.append(
    _pill(36, 236, 200, 26, "3. weights (T × T)  alloc", fill=RED_BG, stroke=RED_BD, ink=RED_DARK, mono=True, size=10)
  )
  out.append(_arrow(136, 262, 136, 276, color=MUTED, marker="arr", width=1.4))
  out.append(
    _pill(36, 278, 200, 26, "4. Output O  (T × D)", fill="#ffffff", stroke=BORDER, ink=INK, mono=True, size=10)
  )

  # Transition arrow
  out.append(_arrow(258, 190, 286, 190, color=GREEN_DARK, marker="arr-green", width=2.2))

  # Right panel: Parakeet Tiled + Affine Tile-Interval Mask Pruning
  out.append(_box(294, 62, 366, 258, fill=GREEN_BG, stroke=GREEN_BD))
  out.append(_text(310, 83, "Parakeet Tiled Kernel (Monoid + Mask Pruning)", size=12.2, weight="700", fill=GREEN_DARK))
  out.append(_text(310, 99, "1 pass · 0 quadratic buffers · only O(T · D) output", size=10.8, fill=GREEN_DARK))

  # 4x4 tile grid showing causal block structure
  gx, gy, cell, gap = 312, 124, 34, 4
  out.append(_text(gx + 74, gy - 8, "Key / Value tiles  j₀  →", size=10, weight="600", fill=SUB, anchor="middle"))
  out.append(
    f'<text x="{gx - 8}" y="{gy + 74}" text-anchor="middle" font-family="{SANS}" '
    f'font-size="10" font-weight="600" fill="{SUB}" transform="rotate(-90 {gx - 8} {gy + 74})">Query tiles  i₀  →</text>\n'
  )

  for r in range(4):
    for c in range(4):
      cx = gx + c * (cell + gap)
      cy = gy + r * (cell + gap)
      if c > r:
        # Upper triangle: skipped by affine tile-interval mask pruning
        out.append(_box(cx, cy, cell, cell, fill="url(#hatch)", stroke="#cbd5e1", rx=4, stroke_width=1))
        out.append(_text(cx + cell / 2, cy + cell / 2 + 3.5, "skip", size=9, weight="600", fill=MUTED, anchor="middle"))
      elif c == r:
        # Diagonal: masked tile
        out.append(_box(cx, cy, cell, cell, fill=AMBER_BG, stroke=AMBER_BD, rx=4, stroke_width=1.2))
        out.append(
          _text(cx + cell / 2, cy + cell / 2 + 3.5, "mask", size=9, weight="600", fill=AMBER_DARK, anchor="middle")
        )
      else:
        # Interior: branchless tile
        out.append(_box(cx, cy, cell, cell, fill="#d1fae5", stroke=GREEN, rx=4, stroke_width=1.2))
        out.append(
          _text(cx + cell / 2, cy + cell / 2 + 3.5, "full", size=9.2, weight="700", fill=GREEN_DARK, anchor="middle")
        )

  # On-chip SRAM state box to the right of the grid
  sx, sy = 478, 124
  out.append(_box(sx, sy, 168, 148, fill="#ffffff", stroke=GREEN_BD, rx=7))
  out.append(_text(sx + 84, sy + 20, "On-Chip SRAM / Cache", size=11, weight="700", fill=GREEN_DARK, anchor="middle"))
  out.append(_text(sx + 12, sy + 40, "Stage Q_tile  (BM × D)", size=10, fill=SUB, mono=True))
  out.append(_text(sx + 12, sy + 56, "Stream K, V   (BN × D)", size=10, fill=SUB, mono=True))
  out.append(
    f'<line x1="{sx + 10}" y1="{sy + 68}" x2="{sx + 158}" y2="{sy + 68}" stroke="{BORDER}" stroke-width="1"/>\n'
  )
  out.append(_text(sx + 12, sy + 85, "Running Monoid State:", size=10.2, weight="700", fill=INK))
  out.append(_text(sx + 12, sy + 103, "m : row max", size=10, fill=SUB, mono=True))
  out.append(_text(sx + 12, sy + 118, "l : exp normalizer", size=10, fill=SUB, mono=True))
  out.append(_text(sx + 12, sy + 133, "o : weighted output", size=10, fill=SUB, mono=True))

  # Legend at bottom of right panel
  ly = 294
  out.append(_box(310, ly, 12, 12, fill="#d1fae5", stroke=GREEN, rx=2.5))
  out.append(_text(327, ly + 10, "Branchless (j₀+BN ≤ i₀)", size=9.8, fill=INK))
  out.append(_box(448, ly, 12, 12, fill=AMBER_BG, stroke=AMBER_BD, rx=2.5))
  out.append(_text(465, ly + 10, "Masked diag", size=9.8, fill=INK))
  out.append(_box(544, ly, 12, 12, fill="url(#hatch)", stroke="#cbd5e1", rx=2.5))
  out.append(_text(561, ly + 10, "Skipped (not loaded)", size=9.8, fill=MUTED))

  out.append("</svg>\n")
  return "".join(out)


# ---------------------------------------------------------------------------
# 4. Exact 1-NN pairwise fold tiling (docs/primitives.md, docs/algebra.md)
# ---------------------------------------------------------------------------


def gen_pairwise_1nn() -> str:
  w, h = 680, 276
  out = [_svg_open(w, h, "Exact 1-NN tiled pairwise fold avoids O(Q*R) distance matrix while keeping tie order")]
  out.append(
    _title(
      "Exact 1-NN: Tiled Ordered Pairwise Fold",
      "Streams 16×128 score tiles in L1/SRAM left-to-right, preserving exact NumPy tie order.",
    )
  )

  # Left: Conceptual Q x R matrix never allocated
  out.append(_box(20, 64, 272, 194, fill=BG_SOFT, stroke=BORDER))
  out.append(_text(34, 84, "Logical Q × R Distance Grid (never allocated)", size=11.5, weight="700", fill=INK))
  out.append(_text(34, 100, "At Q=1,024, R=16,384: 64 MiB eliminated", size=10.5, fill=RED_DARK))

  # Draw tiled strips across R
  gx, gy = 36, 114
  out.append(_box(gx, gy, 240, 108, fill="#ffffff", stroke=BORDER, dash="4,3", rx=5))
  # Active query strip (row band)
  out.append(_box(gx + 2, gy + 24, 236, 30, fill=GREEN_BG, stroke=GREEN_BD, rx=3))
  # Active tile inside strip
  out.append(_box(gx + 60, gy + 26, 56, 26, fill="#d1fae5", stroke=GREEN, rx=3, stroke_width=1.5))
  out.append(_text(gx + 88, gy + 43, "16×128", size=9.5, weight="700", fill=GREEN_DARK, anchor="middle", mono=True))
  # Completed tile to the left
  out.append(_box(gx + 4, gy + 26, 52, 26, fill=BG_LIGHT, stroke=BORDER, rx=3))
  out.append(_text(gx + 30, gy + 43, "done", size=9, fill=MUTED, anchor="middle"))
  # Arrow moving right across reference blocks
  out.append(_arrow(gx + 120, gy + 39, gx + 174, gy + 39, color=GREEN_DARK, marker="arr-green", width=1.6))
  out.append(_text(gx + 206, gy + 42, "r₀ += 128", size=9.2, weight="600", fill=GREEN_DARK, anchor="middle", mono=True))

  out.append(
    _text(gx + 120, gy + 74, "One query strip (16 rows) per thread / block", size=10, fill=SUB, anchor="middle")
  )
  out.append(
    _text(gx + 120, gy + 92, "Left-to-right reference order keeps first-index ties", size=10, fill=SUB, anchor="middle")
  )

  out.append(_text(34, 244, "Scratch: 8 KiB L1 (CPU) · 16 KiB SRAM (GPU)", size=10.3, weight="600", fill=GREEN_DARK))

  # Arrow to right panel
  out.append(_arrow(298, 160, 326, 160, color=GREEN_DARK, marker="arr-green", width=2.0))

  # Right: Ordered Carry Merge
  out.append(_box(334, 64, 326, 194, fill=GREEN_BG, stroke=GREEN_BD))
  out.append(_text(350, 84, "Ordered Carry Reduction", size=12, weight="700", fill=GREEN_DARK))
  out.append(_text(350, 100, "Each tile produces local winner (d_tile, r₀ + arg);", size=10.5, fill=SUB))
  out.append(_text(350, 115, "merged strictly left-to-right in global index order.", size=10.5, fill=SUB))

  # 3 tile summary pills merging into final winner
  tiles = [("Tile 0", "(d₀, idx₀)"), ("Tile 1", "(d₁, idx₁)"), ("Tile 2", "(d₂, idx₂)")]
  for i, (lbl, val) in enumerate(tiles):
    tx = 350 + i * 102
    out.append(_box(tx, 128, 92, 46, fill="#ffffff", stroke=GREEN_BD, rx=6))
    out.append(_text(tx + 46, 146, lbl, size=10, weight="700", fill=GREEN_DARK, anchor="middle"))
    out.append(_text(tx + 46, 163, val, size=9.8, fill=SUB, anchor="middle", mono=True))
    out.append(_arrow(tx + 46, 174, 497, 200, color=GREEN_DARK, marker="arr-green", width=1.3))

  out.append(_box(363, 202, 268, 42, fill="#ffffff", stroke=GREEN, rx=6, stroke_width=1.5))
  out.append(
    _text(
      497, 220, "merge(a, b):  a if a.d <= b.d else b", size=10.2, weight="700", fill=INK, anchor="middle", mono=True
    )
  )
  out.append(_text(497, 236, "Exact NumPy argmin tie & NaN semantics", size=10, fill=GREEN_DARK, anchor="middle"))

  out.append("</svg>\n")
  return "".join(out)


# ---------------------------------------------------------------------------
# 5. Chunkwise state-space duality (docs/algebra.md)
# ---------------------------------------------------------------------------


def gen_chunkwise_scan() -> str:
  w, h = 680, 290
  out = [_svg_open(w, h, "Chunkwise state-space duality turns an O(T) serial recurrence into parallel 4-step chunks")]
  out.append(
    _title(
      "Chunkwise State-Space Duality",
      "Rewrites a serial O(T) recurrence into 64× shorter inter-chunk scan + parallel matmuls (C = 64).",
    )
  )

  # Top strip: Serial recurrence
  out.append(_box(20, 62, 640, 62, fill=RED_BG, stroke=RED_BD))
  out.append(_text(34, 80, "Before: Serial for-loop  (O(T) depth · 1 core)", size=11.5, weight="700", fill=RED_DARK))
  out.append(
    _text(644, 80, "S = a[t]·S + k[t] ⊗ v[t]", size=10.2, weight="600", fill=RED_DARK, mono=True, anchor="end")
  )
  serial_labels = ["t = 0", "t = 1", "t = 2", "t = 3", "…", "t = T−1"]
  for i, lbl in enumerate(serial_labels):
    bx = 34 + i * 106
    out.append(_pill(bx, 90, 76, 24, lbl, fill="#ffffff", stroke=RED_BD, ink=RED_DARK, mono=True, size=9.8))
    if i < len(serial_labels) - 1:
      out.append(_arrow(bx + 76, 102, bx + 104, 102, color=RED, marker="arr-red", width=1.4))

  # Down arrow
  out.append(_arrow(340, 124, 340, 144, color=GREEN_DARK, marker="arr-green", width=2.0))

  # Bottom panel: 4 parallel chunkwise steps
  out.append(_box(20, 148, 640, 126, fill=GREEN_BG, stroke=GREEN_BD))
  out.append(
    _text(
      34,
      168,
      "After: Parallel 4-Step Chunkwise Scan  (C = 64 · division-free · Tensor Core ready)",
      size=11.5,
      weight="700",
      fill=GREEN_DARK,
    )
  )

  steps = [
    (
      34,
      180,
      142,
      80,
      "#ffffff",
      GREEN_BD,
      GREEN_DARK,
      "Step 1 · Parallel",
      "Intra-chunk matmul",
      "Y_intra = (Q@Kᵀ·L)@V",
      "All T/C chunks at once",
    ),
    (
      190,
      180,
      142,
      80,
      BLUE_BG,
      BLUE_BD,
      BLUE_DARK,
      "Step 2 · Parallel",
      "Chunk summaries",
      "B[c] = K_s[c]ᵀ @ V[c]",
      "One matmul per chunk",
    ),
    (
      346,
      180,
      142,
      80,
      AMBER_BG,
      AMBER_BD,
      AMBER_DARK,
      "Step 3 · 64× Shorter",
      "Inter-chunk scan",
      "S[c+1] = A·S[c] + B[c]",
      "Tiny T/64 recurrence",
    ),
    (
      502,
      180,
      144,
      80,
      "#ffffff",
      GREEN_BD,
      GREEN_DARK,
      "Step 4 · Parallel",
      "Off-diag readout",
      "Y = Y_intra + Q@S[c]",
      "Flows into WMMA/SIMD",
    ),
  ]
  for x, y, bw, bh, fill, stroke, hdr, k, t, eq, note in steps:
    out.append(_box(x, y, bw, bh, fill=fill, stroke=stroke, rx=6))
    out.append(_text(x + bw / 2, y + 17, k, size=9.5, weight="700", fill=hdr, anchor="middle"))
    out.append(_text(x + bw / 2, y + 33, t, size=10.8, weight="700", fill=INK, anchor="middle"))
    out.append(_text(x + bw / 2, y + 51, eq, size=9.2, fill=SUB, anchor="middle", mono=True))
    out.append(_text(x + bw / 2, y + 69, note, size=9.5, fill=MUTED, anchor="middle"))

  out.append(_arrow(176, 220, 188, 220, color=GREEN_DARK, marker="arr-green", width=1.4))
  out.append(_arrow(332, 220, 344, 220, color=GREEN_DARK, marker="arr-green", width=1.4))
  out.append(_arrow(488, 220, 500, 220, color=GREEN_DARK, marker="arr-green", width=1.4))

  out.append("</svg>\n")
  return "".join(out)


# ---------------------------------------------------------------------------
# 6. Automatic differentiation: Forward vs Reverse & Algebraic Rematerialization
# ---------------------------------------------------------------------------


def gen_autodiff_modes() -> str:
  w, h = 680, 236
  out = [_svg_open(w, h, "Forward-mode JVP vs reverse-mode VJP data flow")]
  out.append(
    _title(
      "Forward Mode (JVP) vs. Reverse Mode (VJP)",
      "Choose forward mode when outputs m >> inputs n, and reverse mode when inputs n >> outputs m.",
    )
  )

  # Forward mode row
  out.append(_box(20, 62, 640, 70, fill=BG_SOFT, stroke=BORDER))
  out.append(_text(36, 84, "Forward Mode  (par.jvp / par.jacfwd)", size=12, weight="700", fill=BLUE_DARK))
  out.append(_text(36, 100, "Cost scales with inputs n · O(1) memory, no backward tape", size=10.5, fill=SUB))
  out.append(_pill(340, 82, 82, 28, "(x, v)", fill=BLUE_BG, stroke=BLUE_BD, ink=BLUE_DARK, mono=True, size=10.5))
  out.append(_arrow(422, 96, 450, 96, color=BLUE_DARK, marker="arr-blue", width=1.6))
  out.append(_pill(452, 82, 80, 28, "f  +  df", fill="#ffffff", stroke=BLUE_BD, ink=INK, mono=True, size=10.5))
  out.append(_arrow(532, 96, 560, 96, color=BLUE_DARK, marker="arr-blue", width=1.6))
  out.append(_pill(562, 82, 84, 28, "(y, J·v)", fill=BLUE_BG, stroke=BLUE_BD, ink=BLUE_DARK, mono=True, size=10.5))

  # Reverse mode row
  out.append(_box(20, 144, 640, 78, fill=GREEN_BG, stroke=GREEN_BD))
  out.append(_text(36, 166, "Reverse Mode  (par.grad / par.vjp / par.jacrev)", size=12, weight="700", fill=GREEN_DARK))
  out.append(_text(36, 182, "Cost scales with outputs m · ideal for scalar training losses", size=10.5, fill=SUB))
  out.append(_pill(340, 154, 82, 24, "x", fill="#ffffff", stroke=BORDER, ink=INK, mono=True, size=10))
  out.append(_arrow(422, 166, 450, 166, color=MUTED, marker="arr", width=1.4))
  out.append(_pill(452, 154, 80, 24, "forward f", fill="#ffffff", stroke=BORDER, ink=INK, mono=True, size=9.8))
  out.append(_arrow(532, 166, 560, 166, color=MUTED, marker="arr", width=1.4))
  out.append(_pill(562, 154, 84, 24, "y (+ stats)", fill="#ffffff", stroke=BORDER, ink=INK, mono=True, size=9.5))

  out.append(_pill(340, 188, 82, 24, "uᵀ · J", fill="#ffffff", stroke=GREEN, ink=GREEN_DARK, mono=True, size=10))
  out.append(_arrow(450, 200, 424, 200, color=GREEN_DARK, marker="arr-green", width=1.5))
  out.append(_pill(452, 188, 80, 24, "pullback", fill="#ffffff", stroke=GREEN, ink=GREEN_DARK, mono=True, size=9.8))
  out.append(_arrow(560, 200, 534, 200, color=GREEN_DARK, marker="arr-green", width=1.5))
  out.append(_pill(562, 188, 84, 24, "seed u", fill="#ffffff", stroke=GREEN, ink=GREEN_DARK, mono=True, size=9.8))

  out.append("</svg>\n")
  return "".join(out)


def gen_rematerialization() -> str:
  w, h = 680, 204
  out = [_svg_open(w, h, "Algebraic rematerialization replaces O(T^2) backward tapes with on-chip tile recomputation")]
  out.append(
    _title(
      "Algebraic Rematerialization in Reverse-Mode AD",
      "Substitutes sufficient-statistic adjoints so backward never allocates O(T²) or O(M·V) tapes.",
    )
  )

  # Left box: Naive tape
  out.append(_box(20, 64, 294, 122, fill=RED_BG, stroke=RED_BD))
  out.append(_text(36, 86, "Naive Reverse-Mode Tape", size=12, weight="700", fill=RED_DARK))
  out.append(_text(36, 108, "Saves full score & probability matrices:", size=10.5, fill=SUB))
  out.append(
    _pill(
      36,
      118,
      260,
      26,
      "S (T×T), P (T×T)  or  logits (M×V)",
      fill="#ffffff",
      stroke=RED_BD,
      ink=RED_DARK,
      mono=True,
      size=9.8,
    )
  )
  out.append(_text(36, 168, "O(T²) / O(M·V) DRAM traffic & memory blow-up", size=10.2, weight="600", fill=RED_DARK))

  out.append(_arrow(318, 125, 358, 125, color=GREEN_DARK, marker="arr-green", width=2.2))

  # Right box: Algebraic VJP
  out.append(_box(364, 64, 296, 122, fill=GREEN_BG, stroke=GREEN_BD))
  out.append(_text(380, 86, "Parakeet Algebraic VJP / HVP", size=12, weight="700", fill=GREEN_DARK))
  out.append(_text(380, 108, "Saves only compact O(T·D) sufficient stats:", size=10.5, fill=SUB))
  out.append(
    _pill(
      380,
      118,
      264,
      26,
      "(Q, K, V, O, lse)  or  (H, W, y, lse)",
      fill="#ffffff",
      stroke=GREEN,
      ink=INK,
      mono=True,
      size=9.8,
    )
  )
  out.append(
    _text(380, 168, "Recomputes P = exp(S − lse) tile-by-tile on-chip", size=10.2, weight="600", fill=GREEN_DARK)
  )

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
  w, h = 680, 316
  out = [
    _svg_open(
      w,
      h,
      "Parakeet index-space operator basis: six irreducible dependence patterns, IndexFilter shortcut, and IndexTile schedule",
    )
  ]
  out.append(
    _title(
      "The Index-Space Operator Basis",
      "Six irreducible patterns, one 0/1 shortcut (IndexFilter), and one optimizer schedule (IndexTile).",
    )
  )

  # Band 1: Regular & Associative Basis (Green)
  out.append(_text(20, 74, "REGULAR & ASSOCIATIVE BASIS  (IRREDUCIBLE)", size=9.4, weight="700", fill=GREEN_DARK))
  row1 = [
    ("IndexMap", "0 deps · N-D 1-to-1", "Independent parallel grid", "Any rank · pure body"),
    ("IndexReduce", "N-to-1 · N-D + Carry", "Tree / ordered fold + where", "Multi-fold · multi-carry"),
    ("IndexScan", "1D causal prefix chain", "3-stage / chunked GEMM", "Nests in Map for N-D"),
  ]
  cw, ch, gap = 204, 74, 14
  for i, (name, topo, desc, gen) in enumerate(row1):
    x = 20 + i * (cw + gap)
    out.append(_box(x, 82, cw, ch, fill=GREEN_BG, stroke=GREEN_BD, rx=7))
    out.append(_text(x + 12, 100, name, size=11.5, weight="700", fill=GREEN_DARK, mono=True))
    out.append(_text(x + 12, 116, topo, size=9.6, weight="600", fill=INK))
    out.append(_text(x + 12, 131, desc, size=9.4, fill=SUB))
    out.append(_text(x + 12, 146, gen, size=9.0, fill=GREEN_DARK, mono=True))

  # Band 2: Irregular & Multi-Axis Basis (Blue)
  out.append(
    _text(20, 174, "IRREGULAR & MULTI-AXIS BASIS  (IRREDUCIBLE + 0/1 SHORTCUT)", size=9.4, weight="700", fill=BLUE_DARK)
  )
  row2 = [
    ("IndexExpand", "1-to-K ragged CSR", "Count → scan → parallel emit", "IndexFilter = 0/1 shortcut"),
    ("IndexScatter", "N-D colliding writes", "Privatized CPU / GPU atomic", "Multi-channel · gather adj."),
    ("IndexWavefront", "Multi-axis causal cone", "Parallel anti-diag ring buffer", "2D today · N-D (#116)"),
  ]
  for i, (name, topo, desc, gen) in enumerate(row2):
    x = 20 + i * (cw + gap)
    out.append(_box(x, 182, cw, ch, fill=BLUE_BG, stroke=BLUE_BD, rx=7))
    out.append(_text(x + 12, 200, name, size=11.5, weight="700", fill=BLUE_DARK, mono=True))
    out.append(_text(x + 12, 216, topo, size=9.6, weight="600", fill=INK))
    out.append(_text(x + 12, 231, desc, size=9.4, fill=SUB))
    out.append(_text(x + 12, 246, gen, size=9.0, fill=BLUE_DARK, mono=True))

  # Band 3: Optimizer-derived schedule (Amber)
  out.append(_box(20, 268, 640, 36, fill=AMBER_BG, stroke=AMBER_BD, rx=7))
  out.append(_text(34, 290, "IndexTile", size=11.5, weight="700", fill=AMBER_DARK, mono=True))
  out.append(
    _text(
      112,
      290,
      "Derived from Map + Reduce · N-D composable cache / SRAM / matrix-unit blocking (TileStage)",
      size=9.5,
      weight="600",
      fill=INK,
    )
  )

  out.append("</svg>\n")
  return "".join(out)


def gen_arrow_wrappers() -> str:
  w, h = 680, 320
  out = [
    _svg_open(
      w,
      h,
      "Thin library wrappers (numpy, scipy, arrow, pandas) lower onto Parakeet compile-time records and core Index* primitives",
    )
  ]
  out.append(
    _title(
      "Library Adapters → Core Index* Primitives",
      "Thin wrappers map NumPy, SciPy, Arrow, and pandas onto records and existing IR.",
    )
  )

  # Tier 1: Explicit Wrapper Submodules (Blue)
  out.append(
    _text(
      20,
      74,
      "1. EXPLICIT WRAPPER MODULES  (CLEAR SUPPORTED / UNSUPPORTED BOUNDARIES)",
      size=9.2,
      weight="700",
      fill=BLUE_DARK,
    )
  )
  wrappers = [
    ("parakeet.numpy", "ufuncs · linalg · random"),
    ("parakeet.scipy", "special · linalg · cdist · lfilter"),
    ("parakeet.arrow", "C Data PyCapsule · zero-copy"),
    ("parakeet.pandas", "Series · DataFrame · GroupBy"),
  ]
  ww, wh, wgap = 151, 46, 12
  for i, (name, sub) in enumerate(wrappers):
    x = 20 + i * (ww + wgap)
    out.append(_box(x, 82, ww, wh, fill=BLUE_BG, stroke=BLUE_BD, rx=6))
    out.append(_text(x + ww / 2, 101, name, size=10.0, weight="700", fill=BLUE_DARK, mono=True, anchor="middle"))
    out.append(_text(x + ww / 2, 117, sub, size=8.6, fill=SUB, anchor="middle"))
    out.append(_arrow(x + ww / 2, 128, x + ww / 2, 152, color=BLUE_DARK, marker="arr-blue", width=1.4))

  # Tier 2: General Compile-Time Records & Protocols (Amber)
  out.append(_box(20, 154, 640, 52, fill=AMBER_BG, stroke=AMBER_BD, rx=7))
  out.append(
    _text(
      34,
      173,
      "2. GENERAL COMPILE-TIME RECORDS & PROTOCOLS  (NO LIBRARY-SPECIFIC IR)",
      size=9.2,
      weight="700",
      fill=AMBER_DARK,
    )
  )
  out.append(
    _text(
      34,
      193,
      "Record + Python dunders  ·  MaskedArray(data, valid)  ·  Table(columns)  ·  RaggedArray  ·  FrozenHashTable",
      size=9.5,
      weight="600",
      fill=INK,
    )
  )
  out.append(_arrow(340, 206, 340, 230, color=GREEN_DARK, marker="arr-green", width=1.8))

  # Tier 3: Core Index* Primitives (Green)
  out.append(_box(20, 232, 640, 74, fill=GREEN_BG, stroke=GREEN_BD, rx=7))
  out.append(
    _text(
      34,
      251,
      "3. CORE INDEX-SPACE PRIMITIVES  (CPU · APPLE METAL · NVIDIA CUDA)",
      size=9.2,
      weight="700",
      fill=GREEN_DARK,
    )
  )
  out.append(
    _text(
      340,
      272,
      "IndexMap  ·  IndexReduce(where=)  ·  IndexScan  ·  IndexFilter / IndexExpand",
      size=9.4,
      weight="700",
      fill=GREEN_DARK,
      mono=True,
      anchor="middle",
    )
  )
  out.append(
    _text(
      340,
      291,
      "IndexScatter(op, where=)  ·  IndexWavefront  ·  IndexTile",
      size=9.4,
      weight="700",
      fill=GREEN_DARK,
      mono=True,
      anchor="middle",
    )
  )

  out.append("</svg>\n")
  return "".join(out)


def gen_compiler_overview() -> str:
  """Render the compiler architecture visual abstract (docs/assets/diag-compiler-overview.svg).

  Accurately depicts today's shipping execution order on master (Stages 1-5) plus a
  clearly labeled dashed footer band for the in-progress Wave 6 target architecture (#253 / #133).
  """
  w, h = 680, 646
  teal_bg = "#f0fdfa"
  teal_bd = "#0d9488"
  teal_dark = "#0f766e"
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
      "Parakeet compiler visual abstract: today's shipping pipeline from Python array syntax through direct staged elaboration and autodiff, opt-in 5-op SSA bridge, Index* algebraic optimization and tiling, to C/OpenMP, Metal, CUDA/PTX, and optional vendor BLAS, plus the in-progress Wave 6 target architecture",
      extra_defs=extra_defs,
    )
  ]
  out.append(
    _title(
      "Parakeet Compiler Architecture",
      "Shipping pipeline on master: direct staged elaboration, Index* algebra & tiling, opt-in 5-op SSA bridge, and native targets.",
    )
  )

  def _stage_badge(x: float, y: float, num: str, fill: str) -> str:
    return f'<circle cx="{x:.1f}" cy="{y:.1f}" r="9.5" fill="{fill}"/>\n' + _text(
      x, y + 3.6, num, size=10.5, weight="700", fill="#ffffff", anchor="middle"
    )

  # --- Stage 1: Surface Syntax (y=62..130) ---
  out.append(_box(20, 62, 640, 68, fill=BG_SOFT, stroke=BORDER, rx=8))
  out.append(_stage_badge(38, 79, "1", INK))
  out.append(_text(55, 83, "Python, NumPy, PyTorch & pandas Syntax", size=11.8, weight="700", fill=INK))
  s1_cards = [
    ("NumPy & views", "x[:, None] - y"),
    ("Comprehensions", "loops & control flow"),
    ("par.* operators", "ireduce · fold · scan"),
    ("Python libraries", "PyTorch · pandas · Arrow"),
  ]
  for idx, (head, detail) in enumerate(s1_cards):
    cx = 32 + idx * 156
    out.append(_box(cx, 93, 148, 29, fill="#ffffff", stroke=BORDER, rx=5, stroke_width=1.0))
    out.append(_text(cx + 74, 105.0, head, size=9.6, weight="700", fill=INK, anchor="middle"))
    out.append(_text(cx + 74, 117.5, detail, size=8.6, weight="500", fill=SUB, anchor="middle", mono=(idx in (0, 2))))

  out.append(_arrow(340, 132, 340, 145, color=MUTED, marker="arr", width=1.6))

  # --- Stage 2: Staged Elaboration & Autodiff (y=147..225) ---
  out.append(_box(20, 147, 640, 78, fill=BLUE_BG, stroke=BLUE_BD, rx=8))
  out.append(_stage_badge(38, 164, "2", BLUE_DARK))
  out.append(
    _text(
      55,
      168,
      "Direct Staged Elaboration & Autodiff  (No Separate indexify Pass)",
      size=11.5,
      weight="700",
      fill=BLUE_DARK,
    )
  )
  out.append(
    _text(
      32,
      185,
      "Delayed arrays elaborate directly into Index* IR; structs dissolve; grad / jvp / hvp & algebraic VJP emit Index* ops.",
      size=9.6,
      weight="500",
      fill=SUB,
    )
  )
  out.append(_box(32, 193, 304, 24, fill="#ffffff", stroke=BLUE_BD, rx=4, stroke_width=0.9))
  out.append(
    _text(
      184,
      208.5,
      "par.ireduce · np.sum · loops → IndexReduce",
      size=8.6,
      weight="600",
      fill=BLUE_DARK,
      anchor="middle",
      mono=True,
    )
  )
  out.append(_box(344, 193, 304, 24, fill="#ffffff", stroke=BLUE_BD, rx=4, stroke_width=0.9))
  out.append(
    _text(
      496,
      208.5,
      "outline_repeated_blocks → CallSub  (O(1) depth)",
      size=8.6,
      weight="600",
      fill=BLUE_DARK,
      anchor="middle",
      mono=True,
    )
  )

  out.append(_arrow(340, 227, 340, 240, color=teal_dark, marker="arr-teal", width=1.8))

  # --- Stage 3: Opt-In 5-Op Value-Level SSA Bridge (y=242..338) ---
  out.append(_box(20, 242, 640, 96, fill=teal_bg, stroke=teal_bd, rx=8, stroke_width=1.4, dash="5,3"))
  out.append(_stage_badge(38, 259, "3", teal_bd))
  out.append(_text(55, 263, "Opt-In 5-Op Value-Level SSA Bridge", size=11.8, weight="700", fill=teal_dark))
  out.append(
    _text(262, 263, "parakeet/ssa/ · ssa_ir=True (default False)", size=9.4, weight="600", fill=teal_bd, mono=True)
  )
  ssa_ops = [
    ("SSAMap", "0-dep N-D grid"),
    ("SSAReduce", "Fold + Carry"),
    ("SSARecur", "Scan ∪ Wavefront"),
    ("SSAExpand", "1-to-K & 0/1 filter"),
    ("SSAScatter", "Fold or ordered ="),
  ]
  for idx, (op_name, desc) in enumerate(ssa_ops):
    ox = 32 + idx * 125
    out.append(_box(ox, 275, 116, 39, fill="#ffffff", stroke=teal_bd, rx=6, stroke_width=1.1))
    out.append(_text(ox + 58, 291.0, op_name, size=9.6, weight="700", fill=teal_dark, anchor="middle", mono=True))
    out.append(_text(ox + 58, 305.5, desc, size=8.7, weight="500", fill=SUB, anchor="middle"))
  out.append(
    _text(
      340,
      329.0,
      "When enabled: lift_ir_to_ssa → verify_ssa → ssa_algebraic_simplify → bufferize_ssa_to_ir (before middle-end passes)",
      size=8.6,
      weight="600",
      fill=teal_dark,
      anchor="middle",
    )
  )

  out.append(_arrow(340, 340, 340, 353, color=GREEN_DARK, marker="arr-green", width=1.8))

  # --- Stage 4: Algebraic Graph, Middle-End Passes & IndexTile Scheduling (y=355..431) ---
  out.append(_box(20, 355, 640, 76, fill=GREEN_BG, stroke=GREEN_BD, rx=8))
  out.append(_stage_badge(38, 372, "4", GREEN_DARK))
  out.append(
    _text(
      55,
      376,
      "Algebraic Graph, Fusion, Monoidal Tiling & OpSchedule  (Index* Middle-End)",
      size=11.4,
      weight="700",
      fill=GREEN_DARK,
    )
  )
  out.append(_box(32, 385, 303, 37, fill="#ffffff", stroke=GREEN_BD, rx=5, stroke_width=1.0))
  out.append(
    _text(183.5, 399.5, "AlgebraicGraph & Rewrite Passes", size=9.8, weight="700", fill=GREEN_DARK, anchor="middle")
  )
  out.append(
    _text(
      183.5,
      413.5,
      "Fold / Semiring / Homomorphism · GVE · reassoc · fusion",
      size=8.7,
      weight="500",
      fill=SUB,
      anchor="middle",
    )
  )
  out.append(_box(345, 385, 303, 37, fill="#ffffff", stroke=GREEN_BD, rx=5, stroke_width=1.0))
  out.append(
    _text(
      496.5, 399.5, "Monoidal & Cache Tiling + OpSchedule", size=9.8, weight="700", fill=GREEN_DARK, anchor="middle"
    )
  )
  out.append(
    _text(
      496.5,
      413.5,
      "monoid_tile (Flash/CCE) · tile_scan · IndexTile · schedule_ops",
      size=8.7,
      weight="500",
      fill=SUB,
      anchor="middle",
    )
  )

  out.append(_arrow(340, 433, 340, 446, color=MUTED, marker="arr", width=1.6))

  # --- Stage 5: Loop Lowering, Target Hull & Multi-Target Codegen (y=448..540) ---
  out.append(_box(20, 448, 640, 92, fill=BG_SOFT, stroke=BORDER, rx=8))
  out.append(_stage_badge(38, 465, "5", INK))
  out.append(
    _text(55, 469, "Loop Lowering, Target-Hull Verification & Optional Vendor BLAS", size=11.5, weight="700", fill=INK)
  )
  out.append(
    _text(
      32,
      485,
      "lowering.lower → ParLoop / ForRange → verify_target_hull → vram_budget_bytes streaming → native codegen:",
      size=9.2,
      weight="500",
      fill=SUB,
    )
  )
  targets = [
    ("Host C / OpenMP", "threads · GCD · SIMD", "#ffffff", BORDER, INK),
    ("Apple Metal", "MSL · simdgroup_matrix", BLUE_BG, BLUE_BD, BLUE_DARK),
    ("NVIDIA CUDA / PTX", "NVRTC · Direct PTX · DAG", teal_bg, teal_bd, teal_dark),
    ("Vendor BLAS (opt.)", "cblas_?gemm · cublasLt", AMBER_BG, AMBER_BD, AMBER_DARK),
  ]
  for idx, (head, detail, tfill, tstroke, tink) in enumerate(targets):
    tx = 32 + idx * 156
    out.append(_box(tx, 492, 148, 32, fill=tfill, stroke=tstroke, rx=5, stroke_width=1.0))
    out.append(_text(tx + 74, 505.0, head, size=9.5, weight="700", fill=tink, anchor="middle"))
    out.append(_text(tx + 74, 518.0, detail, size=8.4, weight="500", fill=SUB, anchor="middle"))
  out.append(
    _text(
      340,
      534.5,
      "Late-matched cblas_?gemm & cublasLt accelerate eligible dense contractions unless compiled fusion wins.",
      size=8.6,
      weight="600",
      fill=SUB,
      anchor="middle",
    )
  )

  # --- Footer Callout: In-Progress Wave 6 Target Architecture (#253 / #133) (y=554..632) ---
  out.append(_box(20, 554, 640, 78, fill=AMBER_BG, stroke=AMBER_BD, rx=8, stroke_width=1.2, dash="6,3"))
  out.append(
    _pill(
      32,
      563,
      154,
      19,
      "IN-PROGRESS · #253 / #133",
      fill="#ffffff",
      stroke=AMBER_BD,
      ink=AMBER_DARK,
      size=8.8,
    )
  )
  out.append(
    _text(
      196,
      576,
      "Wave 6 Target Architecture  (Not Yet Default on master)",
      size=10.8,
      weight="700",
      fill=AMBER_DARK,
    )
  )
  out.append(_box(32, 588, 616, 34, fill="#ffffff", stroke=AMBER_BD, rx=5, stroke_width=0.9))
  out.append(
    _text(
      340,
      602.0,
      "Direct 5-Op SSA Elaboration  →  Incremental AnalysisContext  →  SSA Autodiff (JVP / VJP + general remat)",
      size=8.8,
      weight="600",
      fill=AMBER_DARK,
      anchor="middle",
      mono=True,
    )
  )
  out.append(
    _text(
      340,
      616.0,
      "→  Unified IndexTile Scheduling (forward + backward)  →  Late alias-safe bufferize (in-place / CoW)",
      size=8.8,
      weight="600",
      fill=SUB,
      anchor="middle",
      mono=True,
    )
  )

  out.append("</svg>\n")
  return "".join(out)


# ---------------------------------------------------------------------------
# 16. ExecutionEngine & ExecutionPlan architecture (docs/execution-engine.md)
# ---------------------------------------------------------------------------


def gen_execution_engine_diagram() -> str:
  w, h = 680, 594
  teal_bg = "#f0fdfa"
  teal_bd = "#0d9488"
  teal_dark = "#0f766e"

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
      "ExecutionEngine and ExecutionPlan architecture: inputs, direct and chunked dispatch modes, VRAM pressure degradation ladder, and streaming I/O boundary outside the 5-op kernel IR",
      extra_defs=extra_defs,
    )
  ]
  out.append(
    _title(
      "ExecutionEngine & ExecutionPlan Architecture",
      "Runtime dispatch, live VRAM budgeting, vendor-library accounting, and streaming I/O boundary.",
    )
  )

  def _stage_badge(x: float, y: float, num: str, fill: str) -> str:
    return f'<circle cx="{x:.1f}" cy="{y:.1f}" r="9.5" fill="{fill}"/>\n' + _text(
      x, y + 3.6, num, size=10.5, weight="700", fill="#ffffff", anchor="middle"
    )

  # --- Band 1: Inputs to ExecutionEngine (y=62..140) ---
  out.append(_box(20, 62, 640, 78, fill=BG_SOFT, stroke=BORDER, rx=8))
  out.append(_stage_badge(38, 79, "1", INK))
  out.append(_text(55, 83, "Inputs to ExecutionEngine", size=11.5, weight="700", fill=INK))
  inputs = [
    ("Compiled IR + Footprint", "5-op kernels · FootprintReport", BLUE_BG, BLUE_BD, BLUE_DARK),
    ("TargetProfile", "SMs · cache · SRAM · PCIe", "#ffffff", BORDER, INK),
    ("VendorLibRegistry", "Post-fusion cost · workspace", AMBER_BG, AMBER_BD, AMBER_DARK),
    ("Live VRAM & Budget", "cuMemGetInfo · memory_budget", teal_bg, teal_bd, teal_dark),
  ]
  for idx, (head, detail, cfill, cstroke, cink) in enumerate(inputs):
    cx = 32 + idx * 156
    out.append(_box(cx, 93, 148, 38, fill=cfill, stroke=cstroke, rx=5, stroke_width=1.0))
    out.append(_text(cx + 74, 108.0, head, size=9.4, weight="700", fill=cink, anchor="middle"))
    out.append(_text(cx + 74, 122.5, detail, size=8.3, weight="500", fill=SUB, anchor="middle"))

  out.append(_arrow(340, 140, 340, 155, color=GREEN_DARK, marker="arr-green", width=1.8))

  # --- Band 2: Decision & ExecutionPlan Dispatch (y=157..327) ---
  out.append(_box(20, 157, 640, 170, fill=GREEN_BG, stroke=GREEN_BD, rx=8))
  out.append(_stage_badge(38, 174, "2", GREEN_DARK))
  out.append(
    _text(55, 178, "ExecutionEngine Decision & ExecutionPlan Dispatch", size=11.5, weight="700", fill=GREEN_DARK)
  )
  out.append(
    _text(
      32,
      195,
      "Compares FootprintReport + vendor workspace (e.g. 32 MiB cublasLt) against 80% live free VRAM & roofline:",
      size=9.2,
      weight="500",
      fill=SUB,
    )
  )

  modes = [
    (
      32,
      "direct",
      GREEN_BG,
      GREEN_BD,
      GREEN_DARK,
      [
        "Fits inside active VRAM budget",
        "Hot device arenas & CUDA Graphs",
        "Zero eviction, zero chunking",
        "Fastest resident path (default)",
      ],
      "peak + workspace <= budget",
    ),
    (
      241,
      "chunked_1stream",
      BLUE_BG,
      BLUE_BD,
      BLUE_DARK,
      [
        "Out-of-core across all 5 ops",
        "Algebraic combiners & carry chain",
        "Single stream (minimal staging)",
        "Re-checks VRAM between chunks",
      ],
      "Map·Reduce·Recur·Expand·Scatter",
    ),
    (
      450,
      "chunked_2stream",
      teal_bg,
      teal_bd,
      teal_dark,
      [
        "2x headroom + roofline eligible",
        "Double-buffered pinned host pool",
        "H2D(i+1) || Compute(i) || D2H(i)",
        "Explicit CUDA event ordering",
      ],
      "2 non-blocking CUDA streams",
    ),
  ]
  for mx, mname, pfill, pstroke, pink, bullets, footer in modes:
    out.append(_box(mx, 205, 198, 112, fill="#ffffff", stroke=pstroke, rx=6, stroke_width=1.1))
    out.append(_pill(mx + 10, 212, 178, 20, mname, fill=pfill, stroke=pstroke, ink=pink, mono=True, size=9.4))
    for bidx, line in enumerate(bullets):
      out.append(_text(mx + 12, 246 + bidx * 14, line, size=8.6, weight="500", fill=SUB))
    out.append(f'<line x1="{mx + 10}" y1="296" x2="{mx + 188}" y2="296" stroke="{BORDER}" stroke-width="0.9"/>\n')
    out.append(_text(mx + 99, 309, footer, size=8.0, weight="600", fill=pink, anchor="middle", mono=True))

  out.append(_arrow(340, 327, 340, 342, color=AMBER_DARK, marker="arr-amber", width=1.8))

  # --- Band 3: Smooth VRAM Pressure Degradation Ladder (y=344..424) ---
  out.append(_box(20, 344, 640, 80, fill=AMBER_BG, stroke=AMBER_BD, rx=8))
  out.append(_stage_badge(38, 361, "3", AMBER_DARK))
  out.append(_text(55, 365, "Smooth VRAM Pressure Degradation Ladder", size=11.4, weight="700", fill=AMBER_DARK))
  out.append(
    _text(
      648,
      365,
      "Triggered by live cuMemGetInfo between calls or chunks",
      size=8.6,
      weight="500",
      fill=AMBER_DARK,
      anchor="end",
    )
  )

  ladder = [
    (32, "1. Evict idle arenas", "Free cached pools & Split-K"),
    (246, "2. Drop 2-stream → 1-stream", "Reclaim double-buffer staging"),
    (460, "3. Shrink chunk size", "Reduce N_chunk (or MemoryError)"),
  ]
  for idx, (lx, title, detail) in enumerate(ladder):
    out.append(_box(lx, 375, 188, 39, fill="#ffffff", stroke=AMBER_BD, rx=5, stroke_width=1.0))
    out.append(_text(lx + 94, 391.0, title, size=9.2, weight="700", fill=AMBER_DARK, anchor="middle"))
    out.append(_text(lx + 94, 405.0, detail, size=8.3, weight="500", fill=SUB, anchor="middle"))
    if idx < 2:
      out.append(_arrow(lx + 190, 394.5, lx + 212, 394.5, color=AMBER_DARK, marker="arr-amber", width=1.6))

  # --- Boundary Separator (y=439) ---
  out.append(f'<line x1="20" y1="440" x2="660" y2="440" stroke="{LINE}" stroke-width="1.2" stroke-dasharray="5,4"/>\n')
  out.append(
    _pill(
      188,
      431,
      304,
      18,
      "EXECUTION BOUNDARY  ·  OUTSIDE 5-OP KERNEL IR",
      fill="#ffffff",
      stroke=LINE,
      ink=SUB,
      size=8.3,
    )
  )

  # --- Band 4: Streaming I/O Boundary vs 5-Op Kernel IR (y=458..578) ---
  out.append(_box(20, 458, 398, 120, fill=BG_SOFT, stroke=BORDER, rx=8, dash="5,3"))
  out.append(_text(32, 476, "Streaming I/O & Adapter Boundary  (Host / Outside IR)", size=10.4, weight="700", fill=INK))
  boundary_cards = [
    (32, 486, "Streaming I/O Readers", "Parquet · Arrow · BAM batches"),
    (222, 486, "Column Pruning (Planned #284)", "Dead-param elim → required cols"),
    (32, 530, "Predicate Pushdown (#283)", "Planned row-group skip on host"),
    (222, 530, "Multi-GPU Scheduling", "Planned work-stealing dispatch"),
  ]
  for bx, by, btitle, bsub in boundary_cards:
    out.append(_box(bx, by, 184, 36, fill="#ffffff", stroke=BORDER, rx=5, stroke_width=1.0))
    out.append(_text(bx + 92, by + 15.0, btitle, size=9.1, weight="700", fill=INK, anchor="middle"))
    out.append(_text(bx + 92, by + 28.5, bsub, size=8.2, weight="500", fill=SUB, anchor="middle"))

  out.append(_arrow(418, 518, 439, 518, color=teal_dark, marker="arr-teal", width=1.8))

  out.append(_box(442, 458, 218, 120, fill=teal_bg, stroke=teal_bd, rx=8, stroke_width=1.2))
  out.append(_text(551, 476, "5-Op Kernel IR (In-Memory)", size=10.4, weight="700", fill=teal_dark, anchor="middle"))
  out.append(_text(551, 492, "Compiled kernel sees batch N_chunk", size=8.6, weight="500", fill=SUB, anchor="middle"))
  out.append(_box(454, 502, 194, 44, fill="#ffffff", stroke=teal_bd, rx=5, stroke_width=1.0))
  out.append(
    _text(551, 519.0, "Map · Reduce · Recur", size=9.0, weight="700", fill=teal_dark, anchor="middle", mono=True)
  )
  out.append(_text(551, 535.5, "Expand · Scatter", size=9.0, weight="700", fill=teal_dark, anchor="middle", mono=True))
  out.append(
    _text(
      551,
      564,
      "Zero file I/O or schema logic in IR",
      size=8.6,
      weight="600",
      fill=teal_dark,
      anchor="middle",
    )
  )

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
