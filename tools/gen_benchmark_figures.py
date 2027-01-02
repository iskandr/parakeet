"""Run the current report generator or render historical charts separately.

The CLI delegates to tools.render_release_benchmarks. Call generate_all()
with an explicit output directory to render the archived Colab and M1 data.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

if not __package__:
  sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tools.benchmark_charts import (
  BASE_BLUE,
  BASE_PURPLE,
  BASE_SLATE,
  BG,
  CARD_BORDER,
  CARD_W,
  FONT,
  GRID,
  GRID_SUB,
  MONO,
  MUTED,
  PAR_ALT,
  PAR_LEGACY,
  PAR_MAIN,
  SUBTLE,
  TEXT,
  _esc,
  _fmt_ms,
  _jitter,
  _log_ticks,
  _stats,
)
from tools.benchmark_charts import _make_combined_gpu_cpu_dot_svg as _make_combined_gpu_cpu_dot_svg
from tools.benchmark_charts import _make_compiler_two_panel_svg as _make_compiler_two_panel_svg

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA = ROOT / "docs" / "assets" / "colab-l4-0dcb7d5.json"
DEFAULT_NANOGPT_DATA = ROOT / "docs" / "assets" / "colab-l4-nanogpt.json"
DEFAULT_BIO_DATA = ROOT / "docs" / "assets" / "bio-benchmarks-m1pro.json"


def _find_rows(data: dict) -> dict[tuple[str, str, str, str], dict]:
  """Index provider rows by (provider_group, task, shape_tag, method)."""
  idx: dict[tuple[str, str, str, str], dict] = {}
  for prov_key, pval in data["providers"].items():
    device = "cpu" if prov_key == "cpu" else "gpu"
    for row in pval["rows"]:
      shapes = row["shapes"]
      if row["task"] in ("nn", "rbf"):
        size = "small" if shapes[0][0] == 256 else "large"
      else:
        size = "default"
      idx[(device, row["task"], size, row["method"])] = row
  return idx


def _make_single_dot_svg(
  *,
  title: str,
  subtitle: str,
  footer: str,
  arms: list[tuple[str, list[float], str, bool]],
  vmin: float,
  vmax: float,
  x_label: str = "Latency (ms, log scale, lower is better)",
  show_legacy_legend: bool = False,
  legacy_label: str | None = None,
  slate_label: str | None = None,
) -> str:
  """Render one 680px single-panel log-scale scatter + IQR + median chart."""
  w = CARD_W
  row_h = 38.0
  header_h = 84.0
  footer_h = 60.0
  plot_h = len(arms) * row_h
  h = int(header_h + plot_h + footer_h)

  max_lbl = max((len(a[0]) for a in arms), default=20)
  label_w = max(200.0, min(254.0, max_lbl * 8.0 + 18.0))
  val_w = 132.0
  plot_x0 = 18.0 + label_w
  plot_w = w - 36.0 - label_w - val_w
  plot_y0 = header_h

  log_min = math.log10(vmin)
  log_max = math.log10(vmax)

  def sx(v: float) -> float:
    clamped = max(vmin, min(vmax, v))
    return plot_x0 + (math.log10(clamped) - log_min) / (log_max - log_min) * plot_w

  out = [
    f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img" '
    f'aria-label="{_esc(title)}">',
    f'<rect x="0.5" y="0.5" width="{w - 1}" height="{h - 1}" rx="10" fill="{BG}" stroke="{CARD_BORDER}"/>',
    f'<text x="20" y="28" font-family="{FONT}" font-size="16" font-weight="700" fill="{TEXT}">{_esc(title)}</text>',
    f'<text x="20" y="48" font-family="{FONT}" font-size="12.5" fill="{MUTED}">{_esc(subtitle)}</text>',
  ]

  # Clean dynamic legend row underneath subtitle matching the actual colors plotted
  used_colors = {c for _, _, c, _ in arms}
  legend_items = [(PAR_MAIN, "Parakeet")]
  if show_legacy_legend:
    legend_items.append((PAR_LEGACY, "Parakeet 1.0.0"))
  elif PAR_LEGACY in used_colors:
    legend_items.append((PAR_LEGACY, legacy_label or "Parakeet ablation / PTX"))
  if BASE_BLUE in used_colors:
    legend_items.append((BASE_BLUE, "Compiled / Specialist"))
  if BASE_PURPLE in used_colors:
    legend_items.append((BASE_PURPLE, "JAX jit"))
  if BASE_SLATE in used_colors:
    if slate_label is not None:
      slate_lbl = slate_label
    elif any("PyTorch (eager" in n or "PyTorch eager" in n for n, _, c, _ in arms if c == BASE_SLATE):
      slate_lbl = "PyTorch eager"
    elif any("pandas" in n.lower() for n, _, c, _ in arms if c == BASE_SLATE):
      slate_lbl = "pandas eager"
    else:
      slate_lbl = "NumPy / CuPy"
    legend_items.append((BASE_SLATE, slate_lbl))
  lx = 20.0
  for color, lbl in legend_items:
    out.append(f'<rect x="{lx:.1f}" y="61" width="12" height="10" rx="2.5" fill="{color}" fill-opacity="0.88"/>')
    out.append(
      f'<text x="{lx + 16:.1f}" y="70" font-family="{FONT}" font-size="12" '
      f'font-weight="{"600" if color == PAR_MAIN else "500"}" fill="{PAR_ALT if color == PAR_MAIN else TEXT}">{_esc(lbl)}</text>'
    )
    lx += len(lbl) * 6.8 + 34.0

  # Plot frame
  out.append(
    f'<rect x="{plot_x0:.1f}" y="{plot_y0:.1f}" width="{plot_w:.1f}" height="{plot_h:.1f}" '
    f'rx="5" fill="#fafbfc" stroke="{GRID}" stroke-width="1"/>'
  )

  # Gridlines & ticks (avoid overlapping tick labels on wide GPU-to-CPU spans)
  decades = log_max - log_min
  ticks = _log_ticks(vmin, vmax)
  last_lbl_x = -1e9
  for t in ticks:
    tx = sx(t)
    is_decade = abs(math.log10(t) - round(math.log10(t))) < 1e-6
    stroke = GRID if is_decade else GRID_SUB
    out.append(
      f'<line x1="{tx:.1f}" y1="{plot_y0:.1f}" x2="{tx:.1f}" y2="{plot_y0 + plot_h:.1f}" '
      f'stroke="{stroke}" stroke-width="1"/>'
    )
    show_lbl = is_decade or (decades <= 2.4)
    if show_lbl and (tx - last_lbl_x) >= 34.0:
      if t >= 1000.0:
        lbl = f"{t / 1000.0:g}k"
      else:
        lbl = f"{t:g}"
      out.append(
        f'<text x="{tx:.1f}" y="{plot_y0 + plot_h + 18:.1f}" text-anchor="middle" '
        f'font-family="{MONO}" font-size="11.5" fill="{SUBTLE}">{lbl}</text>'
      )
      last_lbl_x = tx

  out.append(
    f'<text x="{plot_x0 + plot_w / 2:.1f}" y="{plot_y0 + plot_h + 36:.1f}" text-anchor="middle" '
    f'font-family="{FONT}" font-size="12" fill="{SUBTLE}">{_esc(x_label)}</text>'
  )

  for i, (name, samples, color, is_pk) in enumerate(arms):
    cy = plot_y0 + (i + 0.5) * row_h
    lo, q1, med, q3, hi = _stats(samples)
    iqr = q3 - q1

    if is_pk:
      bg_fill = "#fffbeb" if color == PAR_LEGACY else "#f0fdfa"
      out.append(
        f'<rect x="{plot_x0 + 1:.1f}" y="{cy - row_h * 0.44:.1f}" '
        f'width="{plot_w - 2:.1f}" height="{row_h * 0.88:.1f}" rx="3" fill="{bg_fill}"/>'
      )

    if i > 0:
      sy_sep = plot_y0 + i * row_h
      out.append(
        f'<line x1="{plot_x0:.1f}" y1="{sy_sep:.1f}" x2="{plot_x0 + plot_w:.1f}" y2="{sy_sep:.1f}" '
        f'stroke="{GRID_SUB}" stroke-width="1"/>'
      )

    weight = "700" if is_pk else "500"
    label_fill = PAR_LEGACY if color == PAR_LEGACY else (PAR_ALT if is_pk else TEXT)
    out.append(
      f'<text x="{plot_x0 - 10:.1f}" y="{cy + 4.8:.1f}" text-anchor="end" '
      f'font-family="{FONT}" font-size="13.5" font-weight="{weight}" fill="{label_fill}">{_esc(name)}</text>'
    )

    bw = max(6.0, sx(med) - plot_x0)
    out.append(
      f'<rect x="{plot_x0:.1f}" y="{cy - 10.0:.1f}" width="{bw:.1f}" height="20.0" '
      f'rx="3.5" fill="{color}" fill-opacity="0.88"/>'
    )
    for sv in samples:
      dx = min(plot_x0 + plot_w - 3.0, sx(sv))
      out.append(f'<circle cx="{dx:.1f}" cy="{cy:.1f}" r="2.6" fill="{TEXT}" fill-opacity="0.44"/>')

    med_txt = f"{_fmt_ms(med)} ms"
    iqr_txt = f"±{_fmt_ms(iqr / 2)}" if iqr >= 0.002 else ""
    out.append(
      f'<text x="{plot_x0 + plot_w + 10:.1f}" y="{cy + 4.8:.1f}" '
      f'font-family="{MONO}" font-size="12.5" font-weight="{weight}" fill="{label_fill}">'
      f"{_esc(med_txt)}"
      f'<tspan dx="3" font-weight="400" font-size="11" fill="{SUBTLE}">{iqr_txt}</tspan></text>'
    )

  out.append(f'<text x="20" y="{h - 10}" font-family="{FONT}" font-size="11" fill="{SUBTLE}">{_esc(footer)}</text>')
  out.append("</svg>")
  return "\n".join(out) + "\n"


def make_scaling_latency_svg(data: dict) -> str:
  w, h = CARD_W, 360
  base_rows = {
    r["references"]: r for r in data["baseline_scaling"]["rows"] if r["source"] == "numpy" and "samples_ms" in r
  }
  cur_np = {
    r["references"]: r
    for r in data["pairwise_scaling"]["rows"]
    if r["source"] == "numpy" and r["enabled"] and "samples_ms" in r
  }
  cur_dsl = {
    r["references"]: r
    for r in data["pairwise_scaling"]["rows"]
    if r["source"] == "dsl" and r["enabled"] and "samples_ms" in r
  }
  refs = [1024, 4096, 16384]

  out = [
    f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img" '
    'aria-label="GPU exact 1-NN latency scaling from 1,024 to 16,384 references on NVIDIA L4">',
    f'<rect x="0.5" y="0.5" width="{w - 1}" height="{h - 1}" rx="10" fill="{BG}" stroke="{CARD_BORDER}"/>',
    f'<text x="20" y="28" font-family="{FONT}" font-size="16" font-weight="700" fill="{TEXT}">'
    "Exact 1-NN Latency Scaling on NVIDIA L4 (1.0.0 vs. Tiled Fold)</text>",
    f'<text x="20" y="48" font-family="{FONT}" font-size="12.5" fill="{MUTED}">'
    "1,024 queries × R references × 32 float32 features, GPU-resident, n=21 replicates.</text>",
  ]

  lx0, ly0, lw, lh = 66.0, 68.0, w - 92.0, 218.0
  out.append(
    f'<rect x="{lx0:.1f}" y="{ly0:.1f}" width="{lw:.1f}" height="{lh:.1f}" rx="5" fill="#fafbfc" stroke="{GRID}"/>'
  )

  def sx(r: int) -> float:
    idx = math.log2(r / 1024.0) / 4.0
    return lx0 + 58.0 + idx * (lw - 116.0)

  ymax = 2.95

  def sy(v: float) -> float:
    return ly0 + lh - (v / ymax) * (lh - 16.0) - 4.0

  for ytick in (0.0, 0.5, 1.0, 1.5, 2.0, 2.5):
    yy = sy(ytick)
    out.append(f'<line x1="{lx0:.1f}" y1="{yy:.1f}" x2="{lx0 + lw:.1f}" y2="{yy:.1f}" stroke="{GRID}"/>')
    out.append(
      f'<text x="{lx0 - 10:.1f}" y="{yy + 4.5:.1f}" text-anchor="end" font-family="{MONO}" '
      f'font-size="12" fill="{SUBTLE}">{ytick:.1f}</text>'
    )

  for r in refs:
    xx = sx(r)
    out.append(f'<line x1="{xx:.1f}" y1="{ly0:.1f}" x2="{xx:.1f}" y2="{ly0 + lh:.1f}" stroke="{GRID_SUB}"/>')
    out.append(
      f'<text x="{xx:.1f}" y="{ly0 + lh + 20:.1f}" text-anchor="middle" font-family="{MONO}" '
      f'font-size="12.5" fill="{TEXT}">R = {r:,}</text>'
    )

  out.append(
    f'<text x="{lx0 + lw / 2:.1f}" y="{ly0 + lh + 40:.1f}" text-anchor="middle" font-family="{FONT}" '
    f'font-size="12.5" fill="{SUBTLE}">Number of reference rows R (log2 spacing)</text>'
  )
  out.append(
    f'<text x="20" y="{ly0 + lh / 2:.1f}" text-anchor="middle" transform="rotate(-90 20 {ly0 + lh / 2:.1f})" '
    f'font-family="{FONT}" font-size="12.5" fill="{SUBTLE}">Latency (ms)</text>'
  )

  series = [
    ("Parakeet 1.0.0 (full Q×R score matrix)", base_rows, PAR_LEGACY, "0", -6.0),
    ("Parakeet tiled fold (broadcasting NumPy)", cur_np, PAR_MAIN, "0", 0.0),
    ("Parakeet tiled fold (nested par.map)", cur_dsl, PAR_ALT, "5,3", 6.0),
  ]

  for label, rdict, color, dash, xoff in series:
    pts = []
    for r in refs:
      s = rdict[r]["samples_ms"]
      _, q1, med, q3, _ = _stats(s)
      xx = sx(r) + xoff
      pts.append((xx, sy(med), med, r))
      out.append(
        f'<line x1="{xx:.1f}" y1="{sy(q1):.1f}" x2="{xx:.1f}" y2="{sy(q3):.1f}" '
        f'stroke="{color}" stroke-width="5.5" stroke-opacity="0.35" stroke-linecap="round"/>'
      )
      for j, sv in enumerate(s):
        jx = xx + _jitter(f"{label}:{r}", j, amplitude=3.8)
        out.append(f'<circle cx="{jx:.1f}" cy="{sy(sv):.1f}" r="2.4" fill="{color}" fill-opacity="0.35"/>')
    d_attr = " ".join(f"{'M' if k == 0 else 'L'}{p[0]:.1f},{p[1]:.1f}" for k, p in enumerate(pts))
    dash_str = f' stroke-dasharray="{dash}"' if dash != "0" else ""
    out.append(f'<path d="{d_attr}" fill="none" stroke="{color}" stroke-width="2.8"{dash_str}/>')
    for xx, yy, _med, _ in pts:
      out.append(f'<circle cx="{xx:.1f}" cy="{yy:.1f}" r="5.0" fill="{color}" stroke="#ffffff" stroke-width="1.5"/>')

  x16 = sx(16384)
  out.append(
    f'<text x="{x16 - 14:.1f}" y="{sy(base_rows[16384]["median_ms"]) - 10:.1f}" text-anchor="end" '
    f'font-family="{MONO}" font-size="12.5" font-weight="700" fill="{PAR_LEGACY}">2.60 ms (1.0.0)</text>'
  )
  out.append(
    f'<text x="{x16 - 14:.1f}" y="{sy(cur_np[16384]["median_ms"]) - 12:.1f}" text-anchor="end" '
    f'font-family="{MONO}" font-size="12.5" font-weight="700" fill="{PAR_ALT}">0.54 ms (4.8× faster)</text>'
  )

  # Legend box top-left
  out.append(
    f'<rect x="{lx0 + 12:.1f}" y="{ly0 + 12:.1f}" width="298" height="76" rx="6" fill="#ffffff" fill-opacity="0.95" stroke="{GRID}"/>'
  )
  for k, (label, _, color, dash, _) in enumerate(series):
    yy = ly0 + 30 + k * 22
    dash_str = f' stroke-dasharray="{dash}"' if dash != "0" else ""
    out.append(
      f'<line x1="{lx0 + 22:.1f}" y1="{yy:.1f}" x2="{lx0 + 46:.1f}" y2="{yy:.1f}" stroke="{color}" stroke-width="3"{dash_str}/>'
    )
    out.append(
      f'<text x="{lx0 + 54:.1f}" y="{yy + 4.5:.1f}" font-family="{FONT}" font-size="12.5" fill="{TEXT}">{_esc(label)}</text>'
    )

  out.append(
    f'<text x="20" y="{h - 10}" font-family="{FONT}" font-size="11" fill="{SUBTLE}">'
    "Source: docs/assets/colab-l4-0dcb7d5.json (rev 0dcb7d5 vs 1.0.0 baseline 7ddd90a)</text>"
  )
  out.append("</svg>")
  return "\n".join(out) + "\n"


def make_scaling_memory_svg() -> str:
  w, h = CARD_W, 330
  refs = [1024, 4096, 16384]
  mem_old = [4.0, 16.0, 64.0]
  mem_new = [0.1875, 0.75, 3.0]
  mmax = 74.0

  out = [
    f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img" '
    'aria-label="Global device scratch memory scaling for exact 1-NN on NVIDIA L4">',
    f'<rect x="0.5" y="0.5" width="{w - 1}" height="{h - 1}" rx="10" fill="{BG}" stroke="{CARD_BORDER}"/>',
    f'<text x="20" y="28" font-family="{FONT}" font-size="16" font-weight="700" fill="{TEXT}">'
    "Exact 1-NN Global Device Scratch Memory (21× Reduction)</text>",
    f'<text x="20" y="48" font-family="{FONT}" font-size="12.5" fill="{MUTED}">'
    "Full Q × R score matrix (1.0.0) vs. tiled partial winners (+ 16 KiB shared tile per block).</text>",
  ]

  rx0, ry0, rw, rh = 66.0, 68.0, w - 92.0, 192.0
  out.append(
    f'<rect x="{rx0:.1f}" y="{ry0:.1f}" width="{rw:.1f}" height="{rh:.1f}" rx="5" fill="#fafbfc" stroke="{GRID}"/>'
  )

  def smy(m: float) -> float:
    return ry0 + rh - (m / mmax) * (rh - 22.0) - 2.0

  for mt in (0, 16, 32, 48, 64):
    yy = smy(mt)
    out.append(f'<line x1="{rx0:.1f}" y1="{yy:.1f}" x2="{rx0 + rw:.1f}" y2="{yy:.1f}" stroke="{GRID}"/>')
    out.append(
      f'<text x="{rx0 - 10:.1f}" y="{yy + 4.5:.1f}" text-anchor="end" font-family="{MONO}" '
      f'font-size="12" fill="{SUBTLE}">{mt}</text>'
    )
  out.append(
    f'<text x="20" y="{ry0 + rh / 2:.1f}" text-anchor="middle" transform="rotate(-90 20 {ry0 + rh / 2:.1f})" '
    f'font-family="{FONT}" font-size="12.5" fill="{SUBTLE}">Global scratch (MiB)</text>'
  )

  bar_w = 50.0
  for i, r in enumerate(refs):
    cx = rx0 + (i + 0.5) * (rw / 3.0)
    y1 = smy(mem_old[i])
    out.append(
      f'<rect x="{cx - bar_w - 5:.1f}" y="{y1:.1f}" width="{bar_w:.1f}" height="{smy(0) - y1:.1f}" '
      f'rx="4" fill="{PAR_LEGACY}" fill-opacity="0.88"/>'
    )
    out.append(
      f'<text x="{cx - bar_w / 2 - 5:.1f}" y="{y1 - 6:.1f}" text-anchor="middle" font-family="{MONO}" '
      f'font-size="12" font-weight="700" fill="{PAR_LEGACY}">{mem_old[i]:.0f} MiB</text>'
    )
    y2 = smy(mem_new[i])
    h2 = max(4.0, smy(0) - y2)
    out.append(
      f'<rect x="{cx + 5:.1f}" y="{smy(0) - h2:.1f}" width="{bar_w:.1f}" height="{h2:.1f}" rx="4" fill="{PAR_MAIN}"/>'
    )
    lbl_new = "192 KiB" if r == 1024 else ("768 KiB" if r == 4096 else "3.0 MiB")
    out.append(
      f'<text x="{cx + bar_w / 2 + 5:.1f}" y="{smy(0) - h2 - 6:.1f}" text-anchor="middle" font-family="{MONO}" '
      f'font-size="12" font-weight="700" fill="{PAR_ALT}">{lbl_new}</text>'
    )
    out.append(
      f'<text x="{cx:.1f}" y="{ry0 + rh + 22:.1f}" text-anchor="middle" font-family="{MONO}" '
      f'font-size="12.5" fill="{TEXT}">R = {r:,}</text>'
    )

  out.append(
    f'<rect x="{rx0 + 12:.1f}" y="{ry0 + 12:.1f}" width="266" height="54" rx="6" fill="#ffffff" fill-opacity="0.95" stroke="{GRID}"/>'
  )
  out.append(f'<rect x="{rx0 + 22:.1f}" y="{ry0 + 23:.1f}" width="14" height="12" rx="2" fill="{PAR_LEGACY}"/>')
  out.append(
    f'<text x="{rx0 + 44:.1f}" y="{ry0 + 33:.1f}" font-family="{FONT}" font-size="12.5" fill="{TEXT}">Parakeet 1.0.0 (full Q×R matrix)</text>'
  )
  out.append(f'<rect x="{rx0 + 22:.1f}" y="{ry0 + 44:.1f}" width="14" height="12" rx="2" fill="{PAR_MAIN}"/>')
  out.append(
    f'<text x="{rx0 + 44:.1f}" y="{ry0 + 54:.1f}" font-family="{FONT}" font-size="12.5" fill="{TEXT}">Parakeet tiled partial winners</text>'
  )

  out.append(
    f'<text x="20" y="{h - 10}" font-family="{FONT}" font-size="11" fill="{SUBTLE}">'
    "Source: docs/assets/colab-l4-0dcb7d5.json · Exact scratch sizes from CUDA allocator</text>"
  )
  out.append("</svg>")
  return "\n".join(out) + "\n"


def _make_nanogpt_single_svg(
  *,
  title: str,
  subtitle: str,
  cfg_d: dict,
  vmax: float,
  ticks: tuple[int, ...],
  footer: str,
) -> str:
  """Render one crisp 680px single-panel horizontal bar chart for a nanoGPT config."""
  order = [
    ("JAX (jit, XLA)", "jax_jit", BASE_PURPLE, False),
    ("torch.compile", "torch_compile", BASE_BLUE, False),
    ("Parakeet (TF32, WMMA)", "parakeet_tf32_wmma", PAR_MAIN, True),
    ("Parakeet (FP32)", "parakeet_fp32", PAR_ALT, True),
    ("Parakeet 0dcb7d5 (TF32)", "parakeet_prev_tf32", PAR_LEGACY, True),
    ("PyTorch (eager)", "torch_eager", BASE_SLATE, False),
  ]
  rows = [(lbl, float(cfg_d[key]["median_ms"]), col, is_pk) for lbl, key, col, is_pk in order if key in cfg_d]
  rows.sort(key=lambda r: r[1])

  w = CARD_W
  row_h = 38.0
  header_h = 64.0
  footer_h = 58.0
  plot_h = len(rows) * row_h
  h = int(header_h + plot_h + footer_h)

  lbl_w = 186.0
  val_w = 88.0
  px0 = 18.0 + lbl_w
  pw = w - 36.0 - lbl_w - val_w
  py0 = header_h

  out = [
    f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img" '
    f'aria-label="{_esc(title)}">',
    f'<rect x="0.5" y="0.5" width="{w - 1}" height="{h - 1}" rx="10" fill="{BG}" stroke="{CARD_BORDER}"/>',
    f'<text x="20" y="28" font-family="{FONT}" font-size="16" font-weight="700" fill="{TEXT}">{_esc(title)}</text>',
    f'<text x="20" y="48" font-family="{FONT}" font-size="12.5" fill="{MUTED}">{_esc(subtitle)}</text>',
    f'<rect x="{px0:.1f}" y="{py0:.1f}" width="{pw:.1f}" height="{plot_h:.1f}" rx="5" fill="#fafbfc" stroke="{GRID}"/>',
  ]

  for t in ticks:
    tx = px0 + (t / vmax) * pw
    out.append(f'<line x1="{tx:.1f}" y1="{py0:.1f}" x2="{tx:.1f}" y2="{py0 + plot_h:.1f}" stroke="{GRID}"/>')
    out.append(
      f'<text x="{tx:.1f}" y="{py0 + plot_h + 18:.1f}" text-anchor="middle" font-family="{MONO}" '
      f'font-size="12" fill="{SUBTLE}">{t}</text>'
    )
  out.append(
    f'<text x="{px0 + pw / 2:.1f}" y="{py0 + plot_h + 36:.1f}" text-anchor="middle" font-family="{FONT}" '
    f'font-size="12" fill="{SUBTLE}">Step time (ms, lower is better)</text>'
  )

  for i, (label, val, color, is_pk) in enumerate(rows):
    cy = py0 + (i + 0.5) * row_h
    if is_pk:
      bg_fill = "#fffbeb" if color == PAR_LEGACY else "#f0fdfa"
      out.append(
        f'<rect x="{px0 + 1:.1f}" y="{cy - row_h * 0.44:.1f}" width="{pw - 2:.1f}" '
        f'height="{row_h * 0.88:.1f}" rx="3" fill="{bg_fill}"/>'
      )
    if i > 0:
      out.append(
        f'<line x1="{px0:.1f}" y1="{py0 + i * row_h:.1f}" x2="{px0 + pw:.1f}" y2="{py0 + i * row_h:.1f}" stroke="{GRID_SUB}"/>'
      )
    weight = "700" if is_pk else "500"
    lfill = PAR_LEGACY if color == PAR_LEGACY else (PAR_ALT if is_pk else TEXT)
    out.append(
      f'<text x="{px0 - 10:.1f}" y="{cy + 4.8:.1f}" text-anchor="end" font-family="{FONT}" '
      f'font-size="13.5" font-weight="{weight}" fill="{lfill}">{_esc(label)}</text>'
    )
    bw = max(4.0, (val / vmax) * pw)
    bh = 22.0
    out.append(
      f'<rect x="{px0:.1f}" y="{cy - bh / 2:.1f}" width="{bw:.1f}" height="{bh:.1f}" '
      f'rx="3.5" fill="{color}" fill-opacity="0.88"/>'
    )
    out.append(
      f'<text x="{px0 + pw + 10:.1f}" y="{cy + 4.8:.1f}" font-family="{MONO}" '
      f'font-size="13" font-weight="{weight}" fill="{lfill}">{val:.2f} ms</text>'
    )

  out.append(f'<text x="20" y="{h - 10}" font-family="{FONT}" font-size="11" fill="{SUBTLE}">{_esc(footer)}</text>')
  out.append("</svg>")
  return "\n".join(out) + "\n"


def make_bio_individual_svgs(bio_data: dict, *, suffix: str = "m1pro") -> list[tuple[str, str]]:
  """Render one dedicated 680px SVG per bioinformatics workload (always 2 Parakeet variants)."""
  workloads = bio_data["workloads"]
  rna_label = workloads.get("patro_longread_rna", {}).get("label", "SSHash + Delta-Map Long-Read RNA")
  specs = [
    (
      f"bench-bio-myers-{suffix}.svg",
      "edit_distance_1000x256",
      "Myers 64-Bit Edit Distance (1,000 × 256 bp)",
      "Exact bit-parallel Levenshtein distance vs. C++ edlib.",
    ),
    (
      f"bench-bio-gotoh-{suffix}.svg",
      "gotoh_align_200x128",
      "Affine-Gap Gotoh Alignment + Traceback (200 × 128 bp)",
      "Full 3-state traceback + RLE CIGAR vs. Biopython (score-only) & Biotite.",
    ),
    (
      f"bench-bio-rna-{suffix}.svg",
      "patro_longread_rna",
      rna_label,
      "Unitig collapse + SSHash fast-path k-mer extension + delta-map.",
    ),
    (
      f"bench-bio-tanimoto-{suffix}.svg",
      "tanimoto_256x8192",
      "2048-Bit Tanimoto 1-NN Search (256 × 8,192)",
      "Tiled POPCNT bit-vector search vs. C++ RDKit BulkTanimoto.",
    ),
    (
      f"bench-bio-kabsch-{suffix}.svg",
      "kabsch_rmsd_2000x128",
      "Batched Kabsch 3D Protein RMSD (2,000 × 128 CA)",
      "Compiled 3×3 SVD + determinant vs. Biotite (f32) & NumPy batched SVD (f64).",
    ),
    (
      f"bench-bio-pileup-{suffix}.svg",
      "bam_pileup_2m",
      "6-Channel BAM Pileup (2,000,000 Alignments)",
      "Single-pass fused multi-channel scatter vs. 6× NumPy bincount.",
    ),
    (
      f"bench-bio-ramachandran-{suffix}.svg",
      "ramachandran_500x256",
      "Protein Backbone Ramachandran Dihedrals (500 × 256)",
      "Batched phi/psi dihedral angles (4 Parakeet styles) vs. Numba, PyTorch, and NumPy.",
    ),
    (
      f"bench-bio-contact-{suffix}.svg",
      "contact_map_4096",
      "Protein C-alpha Contact Map (4,096 Atoms, d < 8 Å)",
      "3D cell list, filtered triangular comprehension, and filter_pairs vs. SciPy cKDTree, Biotite CellList, and Numba.",
    ),
    (
      f"bench-bio-fastq-{suffix}.svg",
      "fastq_kmers_50k",
      "FASTQ Q25 Filter + Canonical 21-Mers (50,000 Reads)",
      "Rolling parfor & nested read-to-k-mer comprehension vs. Numba parallel and Biotite KmerAlphabet.",
    ),
    (
      f"bench-bio-rnaseq-{suffix}.svg",
      "rnaseq_quant_100k",
      "RNA-seq Transcript Quantification (100k Reads × 120 Isoforms)",
      "In-memory k-mer pseudoalignment + EM vs. salmon quant CLI (incl. FASTQ I/O) and minimap2 + EM.",
    ),
  ]

  def color_for(name: str) -> tuple[str, bool]:
    if name.startswith("Parakeet"):
      if "naive" in name or "1T" in name or "loop" in name:
        return PAR_LEGACY if "1T" in name else PAR_ALT, True
      if any(k in name for k in ("multicore", "comprehension", "parfor", "cell list", "rolling")):
        return PAR_MAIN, True
      return PAR_ALT, True
    if any(
      k in name for k in ("edlib", "rapidfuzz", "parasail", "RDKit", "minimap2", "salmon", "Numba", "PyTorch", "SciPy")
    ):
      return BASE_BLUE, False
    if "Biopython" in name or "Biotite" in name:
      return BASE_PURPLE, False
    return BASE_SLATE, False

  def clean_bio_label(name: str) -> str:
    return {
      "Parakeet (c, 1T)": "Parakeet (1T)",
      "Parakeet (Myers, multicore)": "Parakeet (Myers)",
      "Parakeet (naive DP, multicore)": "Parakeet (naive DP)",
      "Parakeet (score-only, multicore)": "Parakeet (score-only)",
      "Parakeet (traceback, multicore)": "Parakeet (traceback)",
      "Parakeet (tiled, multicore)": "Parakeet (tiled)",
      "Parakeet (par.map, multicore)": "Parakeet (par.map)",
      "Parakeet (comprehension, multicore)": "Parakeet (comprehension)",
      "Parakeet (scatter, multicore)": "Parakeet (scatter)",
      "Parakeet (cell list, multicore)": "Parakeet (cell list)",
      "Parakeet (filtered comprehension)": "Parakeet (comprehension)",
      "Parakeet (rolling EC + EM, multicore)": "Parakeet (rolling EC + EM)",
      "Parakeet (k-mer + EM, multicore)": "Parakeet (k-mer + EM)",
      "Parakeet (rolling EC + EM, 1T)": "Parakeet (rolling EC + EM, 1T)",
      "salmon quant (C++ CLI, multithreaded)": "salmon quant (C++ CLI)",
      "minimap2 (mappy, multithreaded) + EM": "minimap2 (mappy) + EM",
      "Biotite (Cython align_optimal)": "Biotite (Cython)",
      "Biopython (C PairwiseAligner)": "Biopython (C)",
      "RDKit (C++ BulkTanimoto)": "RDKit (C++)",
      "edlib (C++ Myers)": "edlib (C++)",
      "NumPy batched SVD": "NumPy (batched SVD)",
      "minimap2 (mappy, multithreaded)": "minimap2 (multithreaded)",
      "minimap2 (mappy, 1T)": "minimap2 (1T)",
    }.get(name, name.replace("_", " "))

  outputs: list[tuple[str, str]] = []
  for fname, key, title, sub in specs:
    if key not in workloads:
      continue
    wdata = workloads[key]
    arms = sorted(wdata["arms"].items(), key=lambda kv: kv[1]["median_ms"])
    w = CARD_W
    row_h = 40.0
    header_h = 64.0
    footer_h = 42.0
    plot_h = len(arms) * row_h
    h = int(header_h + plot_h + footer_h)

    max_med = max(a["median_ms"] for _, a in arms)
    min_med = max(1e-4, min(a["median_ms"] for _, a in arms))
    all_s = [s for _, a in arms for s in a["samples_ms"]]
    use_log = (max_med / min_med) > 12.0
    max_val = max(max_med * 1.15, float(sorted(all_s)[int(0.92 * (len(all_s) - 1))]), 1e-3)
    log_vmin = max(0.05, min(all_s) * 0.65)
    log_vmax = max(all_s) * 1.45
    log_min = math.log10(log_vmin)
    log_max = math.log10(log_vmax)

    def _bx(v: float) -> float:
      if use_log:
        clamped = max(log_vmin, min(log_vmax, v))
        return max(4.0, (math.log10(clamped) - log_min) / (log_max - log_min) * bar_max_w)
      return max(4.0, min(bar_max_w, (v / max_val) * bar_max_w))

    max_lbl = max((len(clean_bio_label(n)) for n, _ in arms), default=20)
    bar_left = max(210.0, min(252.0, max_lbl * 8.0 + 18.0))
    has_mbps = any("mbp_per_s" in st for _, st in arms)
    val_w = 176.0 if has_mbps else 156.0
    bar_max_w = w - bar_left - val_w - 16.0
    py0 = header_h

    # Refresh subtitles to match newly added comparators when present
    if len(arms) >= 4:
      sub = {
        "edit_distance_1000x256": "Exact bit-parallel Levenshtein distance vs. rapidfuzz, edlib, and naive DP.",
        "gotoh_align_200x128": "Full 3-state traceback + CIGAR vs. parasail, Biopython, Biotite, and Numba.",
        "patro_longread_rna": "Unitig collapse + SSHash fast-path k-mer extension vs. minimap2 (mappy).",
        "tanimoto_256x8192": "Tiled POPCNT bit-vector search vs. Numba, RDKit, and SciPy.",
        "kabsch_rmsd_2000x128": "Compiled 3×3 SVD + determinant vs. PyTorch, Biotite, and NumPy.",
        "bam_pileup_2m": "Single-pass fused multi-channel scatter vs. Numba, PyTorch, and NumPy.",
      }.get(key, sub)

    if use_log:
      footer_h = 56.0
      h = int(header_h + plot_h + footer_h)

    lines = [
      f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img" '
      f'aria-label="{_esc(title)}">',
      f'<rect x="0.5" y="0.5" width="{w - 1}" height="{h - 1}" rx="10" fill="{BG}" stroke="{CARD_BORDER}"/>',
      f'<text x="20" y="28" font-family="{FONT}" font-size="16" font-weight="700" fill="{TEXT}">{_esc(title)}</text>',
      f'<text x="20" y="48" font-family="{FONT}" font-size="12.5" fill="{MUTED}">{_esc(sub)}</text>',
      f'<rect x="{bar_left:.1f}" y="{py0:.1f}" width="{bar_max_w:.1f}" height="{plot_h:.1f}" rx="5" fill="#fafbfc" stroke="{GRID}"/>',
    ]

    if use_log:
      for t in _log_ticks(log_vmin, log_vmax):
        tx = bar_left + (math.log10(t) - log_min) / (log_max - log_min) * bar_max_w
        is_dec = abs(math.log10(t) - round(math.log10(t))) < 1e-6
        lines.append(
          f'<line x1="{tx:.1f}" y1="{py0:.1f}" x2="{tx:.1f}" y2="{py0 + plot_h:.1f}" '
          f'stroke="{GRID if is_dec else GRID_SUB}" stroke-width="1"/>'
        )
        if is_dec or len(_log_ticks(log_vmin, log_vmax)) <= 7:
          lines.append(
            f'<text x="{tx:.1f}" y="{py0 + plot_h + 16:.1f}" text-anchor="middle" '
            f'font-family="{MONO}" font-size="11.5" fill="{SUBTLE}">{t:g}</text>'
          )

    for i, (arm_name, st) in enumerate(arms):
      cy = py0 + (i + 0.5) * row_h
      med = st["median_ms"]
      iqr = st["iqr_ms"]
      bw = _bx(med)
      col_hex, is_pk = color_for(arm_name)
      disp_name = clean_bio_label(arm_name)
      weight = "700" if is_pk else "500"
      lfill = PAR_LEGACY if col_hex == PAR_LEGACY else (PAR_ALT if is_pk else TEXT)

      if is_pk:
        bg_fill = "#fffbeb" if col_hex == PAR_LEGACY else "#f0fdfa"
        lines.append(
          f'<rect x="{bar_left + 1:.1f}" y="{cy - row_h * 0.44:.1f}" width="{bar_max_w - 2:.1f}" '
          f'height="{row_h * 0.88:.1f}" rx="3" fill="{bg_fill}"/>'
        )
      if i > 0:
        lines.append(
          f'<line x1="{bar_left:.1f}" y1="{py0 + i * row_h:.1f}" x2="{bar_left + bar_max_w:.1f}" '
          f'y2="{py0 + i * row_h:.1f}" stroke="{GRID_SUB}"/>'
        )

      lines.append(
        f'<text x="{bar_left - 10:.1f}" y="{cy + 4.8:.1f}" text-anchor="end" font-family="{FONT}" '
        f'font-size="13.5" font-weight="{weight}" fill="{lfill}">{_esc(disp_name)}</text>'
      )
      lines.append(
        f'<rect x="{bar_left:.1f}" y="{cy - 10.5:.1f}" width="{bw:.1f}" height="21" '
        f'rx="3.5" fill="{col_hex}" fill-opacity="0.88"/>'
      )
      for s in st["samples_ms"]:
        sx_dot = bar_left + min(bar_max_w - 4.0, _bx(s))
        lines.append(f'<circle cx="{sx_dot:.1f}" cy="{cy:.1f}" r="2.6" fill="{TEXT}" fill-opacity="0.44"/>')

      val_txt = f"{_fmt_ms(med)} ms"
      if "mbp_per_s" in st:
        mbps = st["mbp_per_s"]
        val_txt += f" ({mbps:.0f} Mbp/s)" if mbps >= 10 else f" ({mbps:.1f} Mbp/s)"
      elif iqr >= 0.01:
        val_txt += f" (±{_fmt_ms(iqr)})"
      lines.append(
        f'<text x="{bar_left + bar_max_w + 10:.1f}" y="{cy + 4.8:.1f}" font-family="{MONO}" '
        f'font-size="12.5" font-weight="{weight}" fill="{lfill}">{_esc(val_txt)}</text>'
      )

    scale_note = "log scale, " if use_log else ""
    lines.append(
      f'<text x="20" y="{h - 12}" font-family="{FONT}" font-size="11" fill="{SUBTLE}">'
      f"{_esc(bio_data['machine'])} · n={bio_data['repeats']} replicates ({scale_note}median bar + replicate dots; lower is faster)</text>"
    )
    lines.append("</svg>")
    outputs.append((fname, "\n".join(lines) + "\n"))
  return outputs


def check_parakeet_variant_symmetry(
  gpu_arms: list[tuple[str, list[float], str, bool]],
  cpu_arms: list[tuple[str, list[float], str, bool]],
) -> tuple[set[str], set[str]]:
  """Return (only_on_gpu, only_on_cpu) Parakeet variant labels for a matched workload."""
  gpu_pk = {lbl for lbl, _, _, is_pk in gpu_arms if is_pk}
  cpu_pk = {lbl for lbl, _, _, is_pk in cpu_arms if is_pk}
  return (gpu_pk - cpu_pk, cpu_pk - gpu_pk)


def generate_all(
  data_path: Path = DEFAULT_DATA,
  nanogpt_path: Path = DEFAULT_NANOGPT_DATA,
  bio_path: Path = DEFAULT_BIO_DATA,
  *,
  out_dir: Path,
) -> list[Path]:
  """Draw the three archived datasets in a caller-selected directory."""
  assets = ROOT / "docs" / "assets"
  if out_dir.resolve().is_relative_to(assets.resolve()):
    raise ValueError("Historical charts must be written outside docs/assets")
  data = json.loads(data_path.read_text())
  rows = _find_rows(data)
  base_4096 = next(
    r["samples_ms"] for r in data["baseline_scaling"]["rows"] if r["source"] == "numpy" and r["references"] == 4096
  )
  out_dir.mkdir(parents=True, exist_ok=True)
  src_footer = "Source: docs/assets/colab-l4-0dcb7d5.json (rev 0dcb7d5) · ± half-IQR shown when ≥ 0.001 ms"

  gpu_nn = [
    ("Faiss (FlatL2)", rows[("gpu", "nn", "large", "faiss-flat")]["samples_ms"], BASE_BLUE, False),
    ("Parakeet (NumPy, tiled)", rows[("gpu", "nn", "large", "pk-numpy")]["samples_ms"], PAR_MAIN, True),
    ("Parakeet (nested par.map)", rows[("gpu", "nn", "large", "pk-dsl")]["samples_ms"], PAR_ALT, True),
    ("PyTorch (cdist)", rows[("gpu", "nn", "large", "torch-cdist")]["samples_ms"], BASE_BLUE, False),
    ("torch.compile (cdist)", rows[("gpu", "nn", "large", "torch-compile")]["samples_ms"], BASE_BLUE, False),
    ("JAX (jit)", rows[("gpu", "nn", "large", "jax-jit")]["samples_ms"], BASE_PURPLE, False),
    (
      "torch.compile (broadcast)",
      rows[("gpu", "nn", "large", "torch-compile-broadcast")]["samples_ms"],
      BASE_BLUE,
      False,
    ),
    ("Parakeet 1.0.0 (untiled)", base_4096, PAR_LEGACY, True),
    ("PyKeOps", rows[("gpu", "nn", "large", "keops")]["samples_ms"], BASE_BLUE, False),
    ("CuPy (broadcast)", rows[("gpu", "nn", "large", "cupy")]["samples_ms"], BASE_SLATE, False),
  ]

  cpu_nn = [
    ("scikit-learn (brute)", rows[("cpu", "nn", "large", "sklearn-brute")]["samples_ms"], BASE_BLUE, False),
    ("Parakeet (nested par.map)", rows[("cpu", "nn", "large", "pk-dsl")]["samples_ms"], PAR_ALT, True),
    ("Parakeet (NumPy)", rows[("cpu", "nn", "large", "pk-numpy")]["samples_ms"], PAR_MAIN, True),
    ("Faiss (FlatL2)", rows[("cpu", "nn", "large", "faiss-flat")]["samples_ms"], BASE_BLUE, False),
    ("PyKeOps", rows[("cpu", "nn", "large", "keops")]["samples_ms"], BASE_BLUE, False),
    ("SciPy (cKDTree)", rows[("cpu", "nn", "large", "scipy-tree")]["samples_ms"], BASE_BLUE, False),
    ("NumPy (broadcast)", rows[("cpu", "nn", "large", "numpy")]["samples_ms"], BASE_SLATE, False),
  ]

  gpu_rbf = [
    ("torch.compile (cdist)", rows[("gpu", "rbf", "large", "torch-compile")]["samples_ms"], BASE_BLUE, False),
    ("PyTorch (cdist)", rows[("gpu", "rbf", "large", "torch-cdist")]["samples_ms"], BASE_BLUE, False),
    (
      "torch.compile (broadcast)",
      rows[("gpu", "rbf", "large", "torch-compile-broadcast")]["samples_ms"],
      BASE_BLUE,
      False,
    ),
    ("JAX (jit)", rows[("gpu", "rbf", "large", "jax-jit")]["samples_ms"], BASE_PURPLE, False),
    ("Parakeet (NumPy, online)", rows[("gpu", "rbf", "large", "pk-numpy")]["samples_ms"], PAR_MAIN, True),
    ("PyKeOps", rows[("gpu", "rbf", "large", "keops")]["samples_ms"], BASE_BLUE, False),
    ("CuPy (broadcast)", rows[("gpu", "rbf", "large", "cupy")]["samples_ms"], BASE_SLATE, False),
  ]

  cpu_rbf = [
    ("Parakeet (NumPy, 4T)", rows[("cpu", "rbf", "large", "pk-numpy")]["samples_ms"], PAR_MAIN, True),
    ("PyKeOps (4T)", rows[("cpu", "rbf", "large", "keops")]["samples_ms"], BASE_BLUE, False),
    ("NumPy (broadcast)", rows[("cpu", "rbf", "large", "numpy")]["samples_ms"], BASE_SLATE, False),
  ]

  gbdt = [
    ("torch.compile", rows[("gpu", "split", "default", "torch-compile")]["samples_ms"], BASE_BLUE, False),
    ("JAX (jit)", rows[("gpu", "split", "default", "jax-jit")]["samples_ms"], BASE_PURPLE, False),
    ("PyTorch (scatter)", rows[("gpu", "split", "default", "torch-scatter")]["samples_ms"], BASE_BLUE, False),
    ("Parakeet (fused scatter)", rows[("gpu", "split", "default", "pk-dsl")]["samples_ms"], PAR_MAIN, True),
    ("CuPy (add.at)", rows[("gpu", "split", "default", "cupy")]["samples_ms"], BASE_SLATE, False),
  ]

  attn = [
    ("PyTorch (SDPA)", rows[("gpu", "causal", "default", "torch-sdpa")]["samples_ms"], BASE_BLUE, False),
    ("JAX (jit)", rows[("gpu", "causal", "default", "jax-jit")]["samples_ms"], BASE_PURPLE, False),
    ("torch.compile", rows[("gpu", "causal", "default", "torch-compile")]["samples_ms"], BASE_BLUE, False),
    ("CuPy (broadcast)", rows[("gpu", "causal", "default", "cupy")]["samples_ms"], BASE_SLATE, False),
    ("Parakeet (monoidal tile)", rows[("gpu", "causal", "default", "pk-numpy")]["samples_ms"], PAR_MAIN, True),
  ]

  cce = [
    ("PyTorch (cross-entropy)", rows[("gpu", "cce", "default", "torch-cross-entropy")]["samples_ms"], BASE_BLUE, False),
    ("torch.compile", rows[("gpu", "cce", "default", "torch-compile")]["samples_ms"], BASE_BLUE, False),
    ("JAX (jit)", rows[("gpu", "cce", "default", "jax-jit")]["samples_ms"], BASE_PURPLE, False),
    ("CuPy", rows[("gpu", "cce", "default", "cupy")]["samples_ms"], BASE_SLATE, False),
    ("Parakeet (tiled CE)", rows[("gpu", "cce", "default", "pk-numpy")]["samples_ms"], PAR_MAIN, True),
  ]

  outputs: list[tuple[Path, str]] = [
    (
      out_dir / "bench-1nn-gpu-l4.svg",
      _make_single_dot_svg(
        title="GPU Exact 1-NN Search on NVIDIA L4 (1,024 × 4,096 × 32)",
        subtitle="GPU-resident float32, 0 host transfers, exact tie/NaN semantics (n=21).",
        footer=src_footer,
        arms=gpu_nn,
        vmin=0.1,
        vmax=25.0,
        show_legacy_legend=True,
      ),
    ),
    (
      out_dir / "bench-1nn-cpu.svg",
      _make_single_dot_svg(
        title="CPU Exact 1-NN Search on 4 Threads (1,024 × 4,096 × 32)",
        subtitle="Tiled pairwise fold in 8 KiB L1 scratch vs. specialist libraries (n=11).",
        footer=src_footer,
        arms=cpu_nn,
        vmin=4.0,
        vmax=700.0,
      ),
    ),
    (
      out_dir / "bench-rbf-gpu-l4.svg",
      _make_single_dot_svg(
        title="GPU Gaussian Kernel Regression on NVIDIA L4 (1,024 × 4,096 × 32)",
        subtitle="4 normalized weighted sums per query in one tiled launch (n=21).",
        footer=src_footer,
        arms=gpu_rbf,
        vmin=0.2,
        vmax=25.0,
      ),
    ),
    (
      out_dir / "bench-rbf-cpu.svg",
      _make_single_dot_svg(
        title="CPU Gaussian Kernel Regression on 4 Threads (1,024 × 4,096 × 32)",
        subtitle="Single-pass online monoidal reduction (11.8× faster than NumPy, n=11).",
        footer=src_footer,
        arms=cpu_rbf,
        vmin=20.0,
        vmax=700.0,
      ),
    ),
    (out_dir / "bench-scaling-1nn-latency.svg", make_scaling_latency_svg(data)),
    (out_dir / "bench-scaling-1nn-memory.svg", make_scaling_memory_svg()),
    (
      out_dir / "bench-gbdt-l4.svg",
      _make_single_dot_svg(
        title="GPU GBDT Histogram & Best Split on NVIDIA L4 (262,144 × 256)",
        subtitle="2 fused sibling histograms + prefix scans + gain argmax (n=21).",
        footer=src_footer,
        arms=gbdt,
        vmin=0.15,
        vmax=1.0,
      ),
    ),
    (
      out_dir / "bench-attn-l4.svg",
      _make_single_dot_svg(
        title="GPU Causal Self-Attention on NVIDIA L4 (4 × 512 × 64)",
        subtitle="Single tiled monoidal kernel with affine causal pruning (n=21).",
        footer=src_footer,
        arms=attn,
        vmin=0.07,
        vmax=0.9,
      ),
    ),
    (
      out_dir / "bench-cce-l4.svg",
      _make_single_dot_svg(
        title="GPU Linear Cross-Entropy on NVIDIA L4 (512 × 128 × 2,048)",
        subtitle="Zero M × V logit allocation vs. cuBLAS + fused cross_entropy (n=21).",
        footer=src_footer,
        arms=cce,
        vmin=0.05,
        vmax=2.5,
      ),
    ),
  ]

  ng_data = json.loads(nanogpt_path.read_text()) if nanogpt_path.exists() else data["training"]
  ng_cfgs = ng_data["configs"]
  ng_footer = "Source: docs/assets/colab-l4-nanogpt.json · NVIDIA L4, median of 20 warmed steps (0 cuBLAS in Parakeet)"
  outputs.extend(
    [
      (
        out_dir / "bench-nanogpt-small-l4.svg",
        _make_nanogpt_single_svg(
          title="nanoGPT Small Training Step on NVIDIA L4 (16 × 64 × 128 × 2L)",
          subtitle="Forward + reverse-mode AD + Adam, 4 heads. Parakeet 2.0× faster than eager PyTorch.",
          cfg_d=ng_cfgs["small_B16_T64_C128_L2"],
          vmax=10.5,
          ticks=(0, 2, 4, 6, 8, 10),
          footer=ng_footer,
        ),
      ),
      (
        out_dir / "bench-nanogpt-med-l4.svg",
        _make_nanogpt_single_svg(
          title="nanoGPT Medium Training Step on NVIDIA L4 (32 × 128 × 256 × 4L)",
          subtitle="Forward + reverse-mode AD + Adam, 4 heads. Double-buffered cp.async WMMA cuts step 1.65×.",
          cfg_d=ng_cfgs["med_B32_T128_C256_L4"],
          vmax=42.0,
          ticks=(0, 10, 20, 30, 40),
          footer=ng_footer,
        ),
      ),
    ]
  )

  if bio_path.exists():
    bio_data = json.loads(bio_path.read_text())
    for fname, content in make_bio_individual_svgs(bio_data, suffix="m1pro"):
      outputs.append((out_dir / fname, content))

  written: list[Path] = []
  for path, content in outputs:
    if path.is_symlink():
      raise ValueError(f"Refusing to overwrite symlink {path}")
    path.write_text(content, encoding="utf-8")
    written.append(path)
  return written


if __name__ == "__main__":
  from tools.render_release_benchmarks import main

  main(check="--check" in sys.argv)
