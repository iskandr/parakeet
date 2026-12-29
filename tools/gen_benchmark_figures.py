"""Generate benchmark figures from the committed measurements.

The command refreshes the release report and its charts. The generate_all()
function below is also available for rendering the historical datasets.

Reads raw timing samples from ``docs/assets/colab-l4-0dcb7d5.json``,
``docs/assets/colab-l4-nanogpt.json``, and ``docs/assets/bio-benchmarks-m1pro.json``
(no external plotting libraries required) and writes crisp, high-legibility
individual SVG figures (``680px`` native width so MkDocs renders them at >= 1:1
scale without shrinking fonts) into ``docs/assets/``.

Usage::

    python tools/gen_benchmark_figures.py
"""

from __future__ import annotations

import hashlib
import html
import json
import math
import re
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA = ROOT / "docs" / "assets" / "colab-l4-0dcb7d5.json"
DEFAULT_NANOGPT_DATA = ROOT / "docs" / "assets" / "colab-l4-nanogpt.json"
DEFAULT_BIO_DATA = ROOT / "docs" / "assets" / "bio-benchmarks-m1pro.json"
DEFAULT_OUT = ROOT / "docs" / "assets"

FONT = "Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif"
MONO = "'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, monospace"

# High-contrast, colorblind-safe palette on a clean light card (legible in both light & dark themes).
BG = "#ffffff"
CARD_BORDER = "#cbd5e1"
GRID = "#e2e8f0"
GRID_SUB = "#f1f5f9"
TEXT = "#0f172a"
MUTED = "#475569"
SUBTLE = "#64748b"

PAR_MAIN = "#0d9488"  # Parakeet primary (teal)
PAR_ALT = "#0f766e"  # Parakeet secondary (deep teal)
PAR_LEGACY = "#d97706"  # Earlier Parakeet baseline (amber)
BASE_BLUE = "#2563eb"  # Compiled / specialist baselines
BASE_PURPLE = "#7c3aed"  # Bio C/Cython baselines
BASE_SLATE = "#64748b"  # Eager / NumPy / CuPy baselines

CARD_W = 680


def _quantile(vals: list[float], q: float) -> float:
  s = sorted(vals)
  if not s:
    return 0.0
  if len(s) == 1:
    return s[0]
  pos = q * (len(s) - 1)
  lo = int(math.floor(pos))
  hi = int(math.ceil(pos))
  frac = pos - lo
  return s[lo] * (1.0 - frac) + s[hi] * frac


def _stats(samples: list[float]) -> tuple[float, float, float, float, float]:
  s = sorted(samples)
  return (s[0], _quantile(s, 0.25), median(s), _quantile(s, 0.75), s[-1])


def _jitter(key: str, idx: int, amplitude: float = 6.0) -> float:
  h = hashlib.blake2b(f"{key}:{idx}".encode(), digest_size=4).digest()
  u = int.from_bytes(h, "little") / 0xFFFFFFFF
  return (u * 2.0 - 1.0) * amplitude


def _fmt_ms(v: float) -> str:
  if v >= 100.0:
    return f"{v:.0f}"
  if v >= 10.0:
    return f"{v:.1f}"
  if v >= 1.0:
    return f"{v:.2f}"
  return f"{v:.3f}"


def _esc(s: str) -> str:
  return html.escape(s, quote=True)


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


def _log_ticks(vmin: float, vmax: float) -> list[float]:
  lo_exp = int(math.floor(math.log10(vmin)))
  hi_exp = int(math.ceil(math.log10(vmax)))
  ticks: list[float] = []
  for e in range(lo_exp, hi_exp + 1):
    for mult in (1, 2, 5):
      val = mult * (10.0**e)
      if vmin * 0.999 <= val <= vmax * 1.001:
        ticks.append(val)
  return ticks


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


def _nice_log_bounds(all_samples: list[float]) -> tuple[float, float]:
  """Choose clean 1-2-5 decade log-scale bounds bracketing all samples."""
  lo = min(all_samples)
  hi = max(all_samples)
  lo_exp = math.floor(math.log10(max(lo, 1e-4)))
  hi_exp = math.ceil(math.log10(max(hi, 1e-3)))
  cands = [m * (10.0**e) for e in range(lo_exp - 1, hi_exp + 2) for m in (1.0, 2.0, 5.0)]
  vmin = max((c for c in cands if c <= lo * 0.85), default=10.0**lo_exp)
  vmax = min((c for c in cands if c >= hi * 1.20), default=10.0**hi_exp)
  if vmax <= vmin * 1.5:
    vmax = vmin * 10.0
  return vmin, vmax


def _make_combined_gpu_cpu_dot_svg(
  *,
  title: str,
  subtitle: str,
  footer: str,
  gpu_arms: list[tuple[str, list[float], str, bool]],
  cpu_arms: list[tuple[str, list[float], str, bool]],
  gpu_label: str = "GPU · NVIDIA A100",
  cpu_label: str = "CPU · 24-core AMD EPYC",
  x_label: str = "Latency (ms, log scale, lower is better)",
  vmin: float | None = None,
  vmax: float | None = None,
) -> str:
  """Render one 680px single-panel chart with GPU runs on top, a dashed separator, and CPU runs below."""
  w = CARD_W
  row_h = 36.0
  sec_h = 24.0
  sep_gap = 14.0
  header_h = 84.0
  footer_h = 60.0

  has_gpu = bool(gpu_arms)
  has_cpu = bool(cpu_arms)
  plot_h = (
    (sec_h + len(gpu_arms) * row_h if has_gpu else 0.0)
    + (sep_gap if (has_gpu and has_cpu) else 0.0)
    + (sec_h + len(cpu_arms) * row_h if has_cpu else 0.0)
  )
  h = int(header_h + plot_h + footer_h)

  all_arms = [*gpu_arms, *cpu_arms]
  all_vals = [v for _, ss, _, _ in all_arms if not isinstance(ss, str) for v in ss if v > 0]
  if not all_vals:
    all_vals = [1.0, 10.0]
  if vmin is None or vmax is None:
    auto_min, auto_max = _nice_log_bounds(all_vals)
    vmin = auto_min if vmin is None else vmin
    vmax = auto_max if vmax is None else vmax

  max_lbl = max((len(a[0]) for a in all_arms), default=20)
  label_w = max(206.0, min(256.0, max_lbl * 7.8 + 18.0))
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

  used_colors = {c for _, ss, c, _ in all_arms if not isinstance(ss, str)}
  has_failure = any(isinstance(ss, str) for _, ss, _, _ in all_arms)
  legend_items = [(PAR_MAIN, "Parakeet")]
  if BASE_BLUE in used_colors:
    legend_items.append((BASE_BLUE, "Compiled / Specialist"))
  if BASE_PURPLE in used_colors:
    legend_items.append((BASE_PURPLE, "JAX jit"))
  if BASE_SLATE in used_colors:
    legend_items.append((BASE_SLATE, "Eager / NumPy / CuPy"))
  if has_failure:
    legend_items.append(("#dc2626", "Failed / OOM"))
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

  def _draw_section(
    y_cur: float, sec_title: str, sec_arms: list[tuple[str, list[float], str, bool]], pill_bg: str, pill_fg: str
  ) -> float:
    out.append(
      f'<rect x="18" y="{y_cur + 3:.1f}" width="{label_w - 14:.1f}" height="{sec_h - 6:.1f}" rx="4" fill="{pill_bg}"/>'
    )
    out.append(
      f'<text x="26" y="{y_cur + 16:.1f}" font-family="{FONT}" font-size="11" font-weight="700" '
      f'letter-spacing="0.03em" fill="{pill_fg}">{_esc(sec_title)}</text>'
    )
    y_cur += sec_h
    for i, (name, samples, color, is_pk) in enumerate(sec_arms):
      cy = y_cur + (i + 0.5) * row_h

      if isinstance(samples, str):
        low = samples.lower()
        is_oom = "memory limit" in low or "out of memory" in low or bool(re.search(r"\boom\b", low))
        row_bg = "#fff7ed" if is_oom else "#fef2f2"
        badge_fg = "#c2410c" if is_oom else "#b91c1c"
        badge_bg = "#ffedd5" if is_oom else "#fee2e2"
        badge_stroke = "#fdba74" if is_oom else "#fca5a5"
        out.append(
          f'<rect x="{plot_x0 + 1:.1f}" y="{cy - row_h * 0.44:.1f}" '
          f'width="{plot_w - 2:.1f}" height="{row_h * 0.88:.1f}" rx="3" fill="{row_bg}"/>'
        )
        if i > 0:
          sy_sep = y_cur + i * row_h
          out.append(
            f'<line x1="{plot_x0:.1f}" y1="{sy_sep:.1f}" x2="{plot_x0 + plot_w:.1f}" y2="{sy_sep:.1f}" '
            f'stroke="{GRID_SUB}" stroke-width="1"/>'
          )
        weight = "700" if is_pk else "500"
        out.append(
          f'<text x="{plot_x0 - 10:.1f}" y="{cy + 4.5:.1f}" text-anchor="end" '
          f'font-family="{FONT}" font-size="13" font-weight="{weight}" fill="{badge_fg}">{_esc(name)}</text>'
        )
        short_reason = samples if len(samples) <= 42 else samples[:39] + "..."
        out.append(
          f'<rect x="{plot_x0 + 6:.1f}" y="{cy - 9.5:.1f}" width="{max(90.0, plot_w - 12):.1f}" height="19.0" '
          f'rx="3.5" fill="{badge_bg}" stroke="{badge_stroke}" stroke-dasharray="4,3"/>'
        )
        out.append(
          f'<text x="{plot_x0 + 14:.1f}" y="{cy + 4.0:.1f}" font-family="{FONT}" font-size="11.5" '
          f'font-weight="600" fill="{badge_fg}">{_esc(short_reason)}</text>'
        )
        right_tag = "OOM" if is_oom else "FAILED"
        out.append(
          f'<text x="{plot_x0 + plot_w + 10:.1f}" y="{cy + 4.5:.1f}" '
          f'font-family="{MONO}" font-size="12" font-weight="700" fill="{badge_fg}">{right_tag}</text>'
        )
        continue

      lo, q1, med, q3, hi = _stats(samples)
      iqr = q3 - q1

      if is_pk:
        bg_fill = "#fffbeb" if color == PAR_LEGACY else "#f0fdfa"
        out.append(
          f'<rect x="{plot_x0 + 1:.1f}" y="{cy - row_h * 0.44:.1f}" '
          f'width="{plot_w - 2:.1f}" height="{row_h * 0.88:.1f}" rx="3" fill="{bg_fill}"/>'
        )

      if i > 0:
        sy_sep = y_cur + i * row_h
        out.append(
          f'<line x1="{plot_x0:.1f}" y1="{sy_sep:.1f}" x2="{plot_x0 + plot_w:.1f}" y2="{sy_sep:.1f}" '
          f'stroke="{GRID_SUB}" stroke-width="1"/>'
        )

      weight = "700" if is_pk else "500"
      label_fill = PAR_LEGACY if color == PAR_LEGACY else (PAR_ALT if is_pk else TEXT)
      out.append(
        f'<text x="{plot_x0 - 10:.1f}" y="{cy + 4.5:.1f}" text-anchor="end" '
        f'font-family="{FONT}" font-size="13" font-weight="{weight}" fill="{label_fill}">{_esc(name)}</text>'
      )

      bw = max(6.0, sx(med) - plot_x0)
      out.append(
        f'<rect x="{plot_x0:.1f}" y="{cy - 9.5:.1f}" width="{bw:.1f}" height="19.0" '
        f'rx="3.5" fill="{color}" fill-opacity="0.88"/>'
      )
      for sv in samples:
        dx = min(plot_x0 + plot_w - 3.0, sx(sv))
        out.append(f'<circle cx="{dx:.1f}" cy="{cy:.1f}" r="2.5" fill="{TEXT}" fill-opacity="0.44"/>')

      med_txt = f"{_fmt_ms(med)} ms"
      iqr_txt = f"±{_fmt_ms(iqr / 2)}" if iqr >= 0.002 else ""
      out.append(
        f'<text x="{plot_x0 + plot_w + 10:.1f}" y="{cy + 4.5:.1f}" '
        f'font-family="{MONO}" font-size="12" font-weight="{weight}" fill="{label_fill}">'
        f"{_esc(med_txt)}"
        f'<tspan dx="3" font-weight="400" font-size="10.5" fill="{SUBTLE}">{iqr_txt}</tspan></text>'
      )
    return y_cur + len(sec_arms) * row_h

  y_pos = plot_y0
  if has_gpu:
    y_pos = _draw_section(y_pos, gpu_label, gpu_arms, "#ecfeff", "#0e7490")
  if has_gpu and has_cpu:
    sep_y = y_pos + sep_gap * 0.5
    out.append(
      f'<line x1="18" y1="{sep_y:.1f}" x2="{w - 18}" y2="{sep_y:.1f}" '
      f'stroke="#64748b" stroke-width="1.6" stroke-dasharray="6,4"/>'
    )
    y_pos += sep_gap
  if has_cpu:
    y_pos = _draw_section(y_pos, cpu_label, cpu_arms, "#f1f5f9", "#334155")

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


def _index_flat_rows(rows: list[dict]) -> dict[tuple[str, str, str], dict]:
  out: dict[tuple[str, str, str], dict] = {}
  for r in rows:
    if "samples_ms" not in r:
      continue
    shapes = r["shapes"]
    if r["task"] in ("nn", "rbf"):
      if shapes[0][0] == 256:
        size = "small"
      elif shapes[0][0] == 16384:
        size = "xlarge"
      else:
        size = "large"
    else:
      size = "default"
    out[(r["task"], size, r["method"])] = r
  return out


def _build_arms(row_map: dict, task: str, size: str, spec: list[tuple[str, str, str, bool]]):
  arms = []
  for method, label, color, is_pk in spec:
    r = row_map.get((task, size, method))
    if r is not None and r.get("samples_ms"):
      arms.append((label, r["samples_ms"], color, is_pk))
  arms.sort(key=lambda item: median(item[1]))
  return arms


def _make_cpu_suite_svgs(
  assets_dir: Path,
  *,
  prefix: str,
  suffix: str,
  host_label: str,
  threads_tag: str,
) -> list[tuple[str, str]]:
  outputs: list[tuple[str, str]] = []
  rel_path = assets_dir / f"{prefix}-release.json"
  if rel_path.exists():
    d = json.loads(rel_path.read_text())
    rm = _index_flat_rows(d["rows"])
    cpu_name = d.get("cpu") or host_label
    if cpu_name == "unknown":
      cpu_name = host_label
    footer = f"Source: docs/assets/{prefix}-release.json · {cpu_name} ({d['threads']} threads), n=11 replicates"

    nn_arms = _build_arms(
      rm,
      "nn",
      "large",
      [
        ("pk-par", "Parakeet (par operators)", PAR_MAIN, True),
        ("pk-numpy", "Parakeet (NumPy)", PAR_MAIN, True),
        ("pk-comp", "Parakeet (comprehension)", PAR_ALT, True),
        ("pk-map", "Parakeet (nested par.map)", PAR_ALT, True),
        ("pk-loop", "Parakeet (loop, 1T)", PAR_LEGACY, True),
        ("torch-cdist", "PyTorch (cdist)", BASE_BLUE, False),
        ("sklearn-brute", "scikit-learn (brute)", BASE_BLUE, False),
        ("numba-parallel", "Numba (parallel)", BASE_BLUE, False),
        ("faiss-flat", "Faiss (FlatL2)", BASE_BLUE, False),
        ("keops", "PyKeOps", BASE_BLUE, False),
        ("scipy-tree", "SciPy (cKDTree)", BASE_BLUE, False),
        ("numpy", "NumPy (broadcast)", BASE_SLATE, False),
      ],
    )
    if nn_arms:
      vals = [v for _, s, _, _ in nn_arms for v in s]
      outputs.append(
        (
          f"bench-1nn-cpu-{suffix}.svg",
          _make_single_dot_svg(
            title=f"CPU Exact 1-NN on {host_label} (1,024 × 4,096 × 32)",
            subtitle="All parallel Parakeet styles vs. Faiss, PyKeOps, Numba, SciPy, scikit-learn, PyTorch, and NumPy.",
            footer=footer,
            arms=nn_arms,
            vmin=min(0.5, min(vals) * 0.7),
            vmax=max(400.0, max(vals) * 1.3),
          ),
        )
      )

    rbf_arms = _build_arms(
      rm,
      "rbf",
      "large",
      [
        ("pk-comp", "Parakeet (comprehension)", PAR_MAIN, True),
        ("pk-numpy", "Parakeet (NumPy)", PAR_MAIN, True),
        ("pk-par", "Parakeet (par operators)", PAR_ALT, True),
        ("pk-helpers", "Parakeet (helpers)", PAR_ALT, True),
        ("pk-loop", "Parakeet (loop, 1T)", PAR_LEGACY, True),
        ("torch-cdist", "PyTorch (cdist)", BASE_BLUE, False),
        ("numba-parallel", "Numba (parallel)", BASE_BLUE, False),
        ("keops", "PyKeOps", BASE_BLUE, False),
        ("scipy-cdist", "SciPy (cdist)", BASE_BLUE, False),
        ("numpy", "NumPy (broadcast)", BASE_SLATE, False),
      ],
    )
    if rbf_arms:
      vals = [v for _, s, _, _ in rbf_arms for v in s]
      outputs.append(
        (
          f"bench-rbf-cpu-{suffix}.svg",
          _make_single_dot_svg(
            title=f"CPU Gaussian / RBF Regression on {host_label} (1,024 × 4,096 × 32)",
            subtitle="Single-pass online monoidal tiles vs. Numba, PyKeOps, SciPy, PyTorch, and NumPy.",
            footer=footer,
            arms=rbf_arms,
            vmin=min(2.0, min(vals) * 0.7),
            vmax=max(1000.0, max(vals) * 1.3),
          ),
        )
      )

    split_arms = _build_arms(
      rm,
      "split",
      "default",
      [
        ("pk-par", "Parakeet (par operators)", PAR_MAIN, True),
        ("pk-numpy", "Parakeet (NumPy)", PAR_MAIN, True),
        ("pk-loop", "Parakeet (loop)", PAR_ALT, True),
        ("pk-comp", "Parakeet (comprehension)", PAR_ALT, True),
        ("numba-parallel", "Numba (parallel)", BASE_BLUE, False),
        ("numba", "Numba (1T)", BASE_BLUE, False),
        ("torch-scatter", "PyTorch (scatter)", BASE_BLUE, False),
        ("numpy", "NumPy (add.at)", BASE_SLATE, False),
      ],
    )
    if split_arms:
      all_split_s = [v for _, s, _, _ in split_arms for v in s]
      outputs.append(
        (
          f"bench-split-cpu-{suffix}.svg",
          _make_single_dot_svg(
            title=f"CPU GBDT Histogram Split on {host_label} (262,144 × 256)",
            subtitle="All four Parakeet styles fuse to the same privatized scatter pass vs. Numba, PyTorch, and NumPy.",
            footer=footer,
            arms=split_arms,
            vmin=min(0.10, min(all_split_s) * 0.8),
            vmax=max(1.0, max(all_split_s) * 1.3),
          ),
        )
      )

  trees_path = assets_dir / f"{prefix}-trees.json"
  if trees_path.exists():
    td = json.loads(trees_path.read_text())
    tfooter = (
      f"Source: docs/assets/{prefix}-trees.json · {td['machine']}, "
      f"N={td['n_samples']:,}×{td['n_features']}, depth={td['max_depth']}, n={td['repeats']}"
    )
    for ds_key, ds_title, fname in (
      (
        "balanced",
        f"CPU GBDT Tree Training — Balanced ({host_label}, Depth 6)",
        f"bench-trees-balanced-{suffix}.svg",
      ),
      (
        "skewed",
        f"CPU GBDT Tree Training — Skewed ({host_label}, Depth 6)",
        f"bench-trees-skewed-{suffix}.svg",
      ),
    ):
      if ds_key not in td.get("datasets", {}):
        continue
      ds_arms = []
      for name, st in td["datasets"][ds_key].items():
        is_pk = name.startswith("Parakeet")
        col = PAR_MAIN if ("BFS->DFS" in name and "multicore" in name) else (PAR_ALT if is_pk else BASE_BLUE)
        if is_pk and "1T" in name:
          col = PAR_LEGACY
        clean_t = name.replace("BFS->DFS", "BFS→DFS").replace("multicore", threads_tag)
        ds_arms.append((clean_t, st["samples_ms"], col, is_pk))
      ds_arms.sort(key=lambda item: median(item[1]))
      vals = [v for _, s, _, _ in ds_arms for v in s]
      outputs.append(
        (
          fname,
          _make_single_dot_svg(
            title=ds_title,
            subtitle="Parakeet pure BFS & adaptive BFS-to-DFS vs. XGBoost, LightGBM, and scikit-learn HistGB.",
            footer=tfooter,
            arms=ds_arms,
            vmin=max(1.0, min(vals) * 0.75),
            vmax=max(40.0, max(vals) * 1.25),
          ),
        )
      )

  bio_path = assets_dir / f"{prefix}-bio.json"
  if bio_path.exists():
    outputs.extend(make_bio_individual_svgs(json.loads(bio_path.read_text()), suffix=suffix))

  sci_path = assets_dir / f"{prefix}-scientific.json"
  if sci_path.exists():
    sd = json.loads(sci_path.read_text())
    sfooter = (
      f"Source: docs/assets/{prefix}-scientific.json · {sd['machine']}, {sd['threads']} threads, n={sd['repeats']}"
    )
    sci_specs = [
      (
        f"bench-sci-blackscholes-{suffix}.svg",
        "black_scholes_2m",
        f"Black-Scholes Option Pricing on {host_label} (2,000,000 float64)",
        "Fused transcendental math (NumPy & comprehension) vs. Numba, PyTorch, and NumPy.",
      ),
      (
        f"bench-sci-mandelbrot-{suffix}.svg",
        "mandelbrot_1024",
        f"Mandelbrot Set on {host_label} (1,024 × 1,024, 100 iters)",
        "Data-dependent per-pixel while loops vs. Numba (parallel / 1T) and vectorized NumPy.",
      ),
      (
        f"bench-sci-nbody-{suffix}.svg",
        "nbody_4096",
        f"Direct N-Body Gravitational Force on {host_label} (4,096 Bodies)",
        "16.8M pairwise 1/r³ interactions vs. Numba parallel, PyTorch, and NumPy.",
      ),
      (
        f"bench-sci-jacobi-{suffix}.svg",
        "jacobi_2d_1024",
        f"2D 5-Point Jacobi Stencil on {host_label} (1,024 × 1,024, 20 steps)",
        "Iterative PDE stencil (par operators & NumPy slicing) vs. Numba, PyTorch conv2d, and NumPy.",
      ),
      (
        f"bench-sci-ema-{suffix}.svg",
        "ema_scan_10m",
        f"Exponential Moving Average Scan on {host_label} (10,000,000 float32)",
        "Chunkwise parallel affine prefix scan (TileScan) vs. Numba 1T and SciPy lfilter.",
      ),
      (
        f"bench-sci-kmeans-{suffix}.svg",
        "kmeans_200k",
        f"K-Means Lloyd Iteration on {host_label} (200,000 × 32, K = 64)",
        "Pairwise argmin + fused centroid scatter vs. Numba, scikit-learn, NumPy, and PyTorch.",
      ),
    ]
    for fname, key, title, sub in sci_specs:
      if key not in sd.get("workloads", {}):
        continue
      w_arms = []
      for name, st in sd["workloads"][key]["arms"].items():
        is_pk = name.startswith("Parakeet")
        if is_pk and ("1T" in name or "loop" in name):
          col = PAR_LEGACY
        elif is_pk:
          col = PAR_MAIN if ("NumPy" in name or "par operators" in name or "parallel" in name) else PAR_ALT
        elif "NumPy" in name:
          col = BASE_SLATE
        else:
          col = BASE_BLUE
        clean_sci = name.replace("index_add", "scatter").replace("_", " ")
        w_arms.append((clean_sci, st["samples_ms"], col, is_pk))
      w_arms.sort(key=lambda item: median(item[1]))
      vals = [v for _, s, _, _ in w_arms for v in s]
      vmin = max(0.05, min(vals) * 0.65)
      vmax = max(vals) * 1.45
      outputs.append(
        (
          fname,
          _make_single_dot_svg(
            title=title,
            subtitle=sub,
            footer=sfooter,
            arms=w_arms,
            vmin=vmin,
            vmax=vmax,
          ),
        )
      )

  return outputs


def _make_pandas_suite_svgs(assets_dir: Path) -> list[tuple[str, str]]:
  outputs: list[tuple[str, str]] = []

  def _render_suite(json_name: str, hw_label: str, specs: list[tuple]):
    p = assets_dir / json_name
    if not p.exists():
      return
    data = json.loads(p.read_text())
    reps = data.get("repeats", 11)
    pd_ver = data.get("pandas") or "N/A"
    np_ver = data.get("numpy") or "N/A"
    pd_footer = f"Source: docs/assets/{json_name} · {hw_label}, pandas {pd_ver}, n={reps}"
    np_footer = f"Source: docs/assets/{json_name} · {hw_label}, NumPy {np_ver}, n={reps}"
    for fname, key, title, sub, is_np, leg_lbl, slt_lbl in specs:
      if key not in data.get("workloads", {}):
        continue
      w_arms = []
      for name, st in data["workloads"][key]["arms"].items():
        is_pk = name.startswith("Parakeet")
        if is_pk and ("1T" in name or "loop" in name):
          col = PAR_LEGACY
        elif is_pk and ("direct pd." in name or "dynamic keys" in name):
          col = PAR_ALT
        elif is_pk:
          col = PAR_MAIN
        elif "NumPy" in name or "pandas" in name.lower() or "Python class" in name:
          col = BASE_SLATE
        else:
          col = BASE_BLUE
        w_arms.append((name, st["samples_ms"], col, is_pk))
      w_arms.sort(key=lambda item: median(item[1]))
      vals = [v for _, s, _, _ in w_arms for v in s]
      vmin = max(0.08, min(vals) * 0.65)
      vmax = max(vals) * 1.45
      outputs.append(
        (
          fname,
          _make_single_dot_svg(
            title=title,
            subtitle=sub,
            footer=np_footer if is_np else pd_footer,
            arms=w_arms,
            vmin=vmin,
            vmax=vmax,
            legacy_label=leg_lbl,
            slate_label=slt_lbl,
          ),
        )
      )

  _render_suite(
    "pandas-suite-m1pro.json",
    "Apple M1 Pro (10 cores)",
    [
      (
        "bench-pandas-groupby-m1pro.svg",
        "groupby_500k",
        "Filter + GroupBy 4-Agg on Apple M1 Pro (500k rows, 64 groups)",
        "Fused single-pass scatter (sum, mean, std, count; dense, SeriesGroupBy & dynamic keys) vs. eager pandas.",
        False,
        None,
        "pandas eager",
      ),
      (
        "bench-pandas-join-m1pro.svg",
        "join_topk_200k",
        "Left Join + Sort + Top-50 on Apple M1 Pro (200k rows, string col)",
        "Keyed merge with variable-length string column + nlargest vs. eager pandas.",
        False,
        None,
        "pandas eager",
      ),
      (
        "bench-pandas-timeseries-m1pro.svg",
        "timeseries_500k",
        "Time-Series Rolling + EWM + Returns on Apple M1 Pro (500k rows)",
        "rolling(20).mean(), parallel ewm(alpha=0.1), pct_change, isin vs. eager pandas.",
        False,
        None,
        "pandas eager",
      ),
      (
        "bench-pandas-gc-m1pro.svg",
        "gc_content_10m",
        "Idiomatic Python GC-Content on Apple M1 Pro (10M DNA bases)",
        "Set comprehension (ch in {'G','C'}) vs. Alphabet LUT, loop, and NumPy.",
        True,
        "Parakeet (1T loop)",
        "NumPy",
      ),
    ],
  )

  _render_suite(
    "colab-epyc24-pandas.json",
    "Colab 24-core AMD EPYC 7B13",
    [
      (
        "bench-pandas-groupby-epyc24.svg",
        "groupby_500k",
        "Filter + GroupBy 4-Agg on 24-core EPYC (500k rows, 64 groups)",
        "Fused single-pass scatter (NumPy, dense keys, SeriesGroupBy .agg, dynamic keys) vs. eager pandas.",
        False,
        None,
        "pandas eager",
      ),
      (
        "bench-pandas-multikey-epyc24.svg",
        "multikey_groupby_500k",
        "Multi-Key GroupBy on 24-core EPYC (500k rows, 512 groups)",
        "Two-key groupby(['dept','region']) radix sort-encode vs. pandas C hash table.",
        False,
        None,
        "pandas eager",
      ),
      (
        "bench-pandas-asof-epyc24.svg",
        "merge_asof_200k",
        "merge_asof Backward Join on 24-core EPYC (200k x 200k)",
        "Sorted timestamp backward quote lookup + slippage calculation vs. pd.merge_asof.",
        False,
        None,
        "pandas eager",
      ),
      (
        "bench-pandas-ewm-epyc24.svg",
        "ewm_expanding_500k",
        "EWM(span=19) Mean/Std + Expanding on 24-core EPYC (500k rows)",
        "Parallel affine scan ewm(span=19).mean(), compiled ewm.std(), and expanding().{mean,max} vs. eager pandas.",
        False,
        None,
        "pandas eager",
      ),
      (
        "bench-pandas-str-epyc24.svg",
        "string_ops_200k",
        "String .str Pipeline on 24-core EPYC (200k rows, 4 ops)",
        "s.str.{len,startswith,contains,upper} over RaggedArray[uint8] vs. pandas pyarrow & object strings.",
        False,
        None,
        "pandas eager",
      ),
      (
        "bench-pandas-clean-rank-epyc24.svg",
        "clean_rank_200k",
        "Clean + Clip + Between + Rank on 24-core EPYC (200k rows, 10% nulls)",
        "ffill().fillna(0) + clip + between + average-tie rank() vs. eager pandas.",
        False,
        None,
        "pandas eager",
      ),
      (
        "bench-pandas-cut-epyc24.svg",
        "cut_groupby_500k",
        "cut Binning + GroupBy on 24-core EPYC (500k rows, 10 bins)",
        "ppd.cut(score, bins) + groupby('bin') mean & count vs. pd.cut + groupby.",
        False,
        None,
        "pandas eager",
      ),
      (
        "bench-pandas-record-epyc24.svg",
        "record_portfolio_500k",
        "@par.record Portfolio Class on 24-core EPYC (500k positions)",
        "Regular Python class (__init__, @property, methods) compiled via @par.record vs. eager Python + NumPy.",
        True,
        None,
        "Python + NumPy",
      ),
    ],
  )
  return outputs


def _make_diverse_suite_svgs(assets_dir: Path) -> list[tuple[str, str]]:
  outputs: list[tuple[str, str]] = []

  def _render_diverse(json_name: str, hw_label: str, specs: list[tuple]):
    p = assets_dir / json_name
    if not p.exists():
      return
    data = json.loads(p.read_text())
    reps = data.get("repeats", 7)
    footer = f"Source: docs/assets/{json_name} · {hw_label}, n={reps}"
    for fname, key, title, sub, slt_lbl in specs:
      if key not in data.get("workloads", {}):
        continue
      w_arms = []
      for name, st in data["workloads"][key]["arms"].items():
        if st.get("skipped") or not st.get("samples_ms"):
          continue
        is_pk = name.startswith("Parakeet")
        if is_pk and ("1T" in name or "loop" in name or "online" in name or "NumPy vectorized" in name):
          col = PAR_LEGACY if "1T" in name else PAR_ALT
        elif is_pk:
          col = PAR_MAIN
        elif "JAX" in name:
          col = BASE_PURPLE
        elif "NumPy" in name or "eager" in name:
          col = BASE_SLATE
        else:
          col = BASE_BLUE
        w_arms.append((name, st["samples_ms"], col, is_pk))
      if not w_arms:
        continue
      w_arms.sort(key=lambda item: median(item[1]))
      vals = [v for _, s, _, _ in w_arms for v in s]
      vmin = max(0.08, min(vals) * 0.65)
      vmax = max(vals) * 1.45
      outputs.append(
        (
          fname,
          _make_single_dot_svg(
            title=title,
            subtitle=sub,
            footer=footer,
            arms=w_arms,
            vmin=vmin,
            vmax=vmax,
            legacy_label="Parakeet (1T loop)",
            slate_label=slt_lbl,
          ),
        )
      )

  _render_diverse(
    "colab-epyc24-diverse.json",
    "24-core Colab AMD EPYC 7B13 (JAX_PLATFORMS=cpu)",
    [
      (
        "bench-diverse-pagerank-epyc24.svg",
        "pagerank_100k",
        "Sparse Graph PageRank on 24-core EPYC (100k nodes, 2M edges)",
        "CSR SpMV power iteration (25 iters): Parakeet vs. Numba, PyTorch CSR, SciPy CSR, and JAX.",
        "NumPy / 1T",
      ),
      (
        "bench-diverse-bilateral-epyc24.svg",
        "bilateral_512",
        "2D Bilateral Image Filter on 24-core EPYC (512 × 512, 7×7)",
        "Nonlinear spatial + intensity stencil: Parakeet vs. JAX, Numba, PyTorch unfold, and scikit-image.",
        "NumPy / eager",
      ),
      (
        "bench-diverse-sinkhorn-epyc24.svg",
        "sinkhorn_2048",
        "Sinkhorn Optimal Transport on 24-core EPYC (2,048 × 2,048, D=16)",
        "20 log-stabilized iterations: Parakeet vs. JAX, PyTorch, Numba online, and SciPy.",
        "NumPy / eager",
      ),
      (
        "bench-diverse-logreg-epyc24.svg",
        "logreg_100k",
        "L2 Logistic Regression on 24-core EPYC (100k × 64, 50 steps)",
        "Full-batch GD (1-pass & par.value_and_grad) vs. Numba, JAX, scikit-learn L-BFGS, NumPy, and PyTorch.",
        "NumPy",
      ),
      (
        "bench-diverse-dtw-epyc24.svg",
        "dtw_1000x128",
        "Batched Dynamic Time Warping on 24-core EPYC (1,000 × 128)",
        "Two-row O(T) DP: Parakeet par.parfor vs. Numba, JAX lax.scan, PyTorch, and NumPy.",
        "NumPy",
      ),
      (
        "bench-diverse-viterbi-epyc24.svg",
        "viterbi_2000x128",
        "Batched HMM Viterbi Decoding on 24-core EPYC (2,000 × 128 × 16)",
        "Log-space max-product + traceback: Parakeet par.parfor vs. Numba, JAX, PyTorch, and NumPy.",
        "NumPy",
      ),
      (
        "bench-diverse-lorenz-epyc24.svg",
        "lorenz_rk4_100k",
        "Batched RK4 Lorenz ODE Ensemble on 24-core EPYC (100k × 500 steps)",
        "Chaotic 3D ODE integration: Parakeet vs. Numba, JAX fori_loop, PyTorch, and NumPy.",
        "NumPy",
      ),
    ],
  )

  _render_diverse(
    "colab-a100-diverse.json",
    "NVIDIA A100-SXM4-40GB (GPU-resident)",
    [
      (
        "bench-diverse-bilateral-a100.svg",
        "bilateral_1024_gpu",
        "2D Bilateral Image Filter on NVIDIA A100 (1,024 × 1,024, 7×7)",
        "Flat 2D comprehension compiled to 1 CUDA kernel vs. JAX jit, torch.compile, and PyTorch eager.",
        "PyTorch eager",
      ),
      (
        "bench-diverse-sinkhorn-a100.svg",
        "sinkhorn_4096_gpu",
        "Sinkhorn Optimal Transport on NVIDIA A100 (4,096 × 4,096, D=16)",
        "20 log-stabilized iterations on A100: Parakeet CUDA vs. JAX jit, torch.compile, and PyTorch eager.",
        "PyTorch eager",
      ),
      (
        "bench-diverse-lorenz-a100.svg",
        "lorenz_rk4_250k_gpu",
        "Batched RK4 Lorenz ODE Ensemble on NVIDIA A100 (250k × 500 steps)",
        "Scalar-register RK4 per CUDA thread vs. JAX jit (fori_loop) and PyTorch eager.",
        "PyTorch eager",
      ),
      (
        "bench-diverse-logreg-a100.svg",
        "logreg_200k_gpu",
        "L2 Logistic Regression on NVIDIA A100 (200k × 64, 50 GD steps)",
        "par.value_and_grad and manual GEMV on A100 vs. JAX value_and_grad and PyTorch autograd.",
        "PyTorch eager",
      ),
    ],
  )
  return outputs


def _make_pareto_scatter_svg(
  *,
  title: str,
  subtitle: str,
  footer: str,
  legend: list[tuple[str, str, str]],
  workloads: list[tuple[str, list[tuple[str, float, float, str, str]], tuple[float, float, str]]],
  xmin: float,
  xmax: float,
  ymin: float,
  ymax: float,
  xticks: tuple[float, ...],
  yticks: tuple[float, ...],
) -> str:
  """Render a large, uncluttered log-log scatter plot of cold compile time (s) vs. warmed runtime (ms)."""
  w = 740
  h = 460
  px0, py0 = 76.0, 96.0
  pw, ph = 636.0, 294.0

  lxmin, lxmax = math.log10(xmin), math.log10(xmax)
  lymin, lymax = math.log10(ymin), math.log10(ymax)

  def sx(v: float) -> float:
    t = (math.log10(max(v, xmin * 0.8)) - lxmin) / (lxmax - lxmin)
    return px0 + max(0.0, min(1.0, t)) * pw

  def sy(v: float) -> float:
    t = (math.log10(max(v, ymin * 0.8)) - lymin) / (lymax - lymin)
    return py0 + (1.0 - max(0.0, min(1.0, t))) * ph

  def marker(cx: float, cy: float, color: str, shape: str, r: float = 6.2) -> str:
    if shape == "circle":
      return f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r:.1f}" fill="{color}" stroke="#ffffff" stroke-width="1.6"/>'
    if shape == "square":
      d = r * 1.65
      return (
        f'<rect x="{cx - d / 2:.1f}" y="{cy - d / 2:.1f}" width="{d:.1f}" height="{d:.1f}" '
        f'rx="1.5" fill="{color}" stroke="#ffffff" stroke-width="1.5"/>'
      )
    if shape == "diamond":
      d = r * 1.25
      pts = f"{cx:.1f},{cy - d:.1f} {cx + d:.1f},{cy:.1f} {cx:.1f},{cy + d:.1f} {cx - d:.1f},{cy:.1f}"
      return f'<polygon points="{pts}" fill="{color}" stroke="#ffffff" stroke-width="1.5"/>'
    d = r * 1.25
    pts = f"{cx:.1f},{cy - d:.1f} {cx + d:.1f},{cy + d * 0.85:.1f} {cx - d:.1f},{cy + d * 0.85:.1f}"
    return f'<polygon points="{pts}" fill="{color}" stroke="#ffffff" stroke-width="1.5"/>'

  def fmt_tick(v: float, unit: str) -> str:
    if v >= 10:
      return f"{int(round(v))}{unit}"
    return f"{v:g}{unit}"

  out = [
    f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img" '
    f'aria-label="{_esc(title)}">',
    f'<rect x="0.5" y="0.5" width="{w - 1}" height="{h - 1}" rx="10" fill="{BG}" stroke="{CARD_BORDER}"/>',
    f'<text x="20" y="28" font-family="{FONT}" font-size="16" font-weight="700" fill="{TEXT}">{_esc(title)}</text>',
    f'<text x="20" y="48" font-family="{FONT}" font-size="12.5" fill="{MUTED}">{_esc(subtitle)}</text>',
  ]

  lx = 20.0
  ly = 72.0
  for lbl, col, shp in legend:
    out.append(marker(lx + 6.0, ly - 4.0, col, shp, r=5.4))
    out.append(
      f'<text x="{lx + 17.0:.1f}" y="{ly:.1f}" font-family="{FONT}" font-size="12" font-weight="600" fill="{TEXT}">{_esc(lbl)}</text>'
    )
    lx += len(lbl) * 6.9 + 34.0
  out.append(
    f'<line x1="{lx + 4.0:.1f}" y1="{ly - 4.0:.1f}" x2="{lx + 24.0:.1f}" y2="{ly - 4.0:.1f}" '
    f'stroke="#94a3b8" stroke-width="1.6" stroke-dasharray="4 3"/>'
  )
  out.append(
    f'<text x="{lx + 30.0:.1f}" y="{ly:.1f}" font-family="{FONT}" font-size="11.5" '
    f'fill="{SUBTLE}">Same benchmark</text>'
  )

  out.append(
    f'<rect x="{px0:.1f}" y="{py0:.1f}" width="{pw:.1f}" height="{ph:.1f}" rx="5" fill="#fafbfc" stroke="{GRID}"/>'
  )
  out.append(
    f'<rect x="{px0 + 8:.1f}" y="{py0 + ph - 26:.1f}" width="218" height="20" rx="4" fill="#f0fdfa" stroke="#99f6e4"/>'
  )
  out.append(
    f'<text x="{px0 + 16:.1f}" y="{py0 + ph - 12:.1f}" font-family="{FONT}" font-size="11" font-weight="600" '
    f'fill="{PAR_ALT}">Better: faster compile &amp; faster run</text>'
  )

  for xt in xticks:
    x = sx(xt)
    out.append(f'<line x1="{x:.1f}" y1="{py0:.1f}" x2="{x:.1f}" y2="{py0 + ph:.1f}" stroke="{GRID}"/>')
    out.append(
      f'<text x="{x:.1f}" y="{py0 + ph + 17:.1f}" text-anchor="middle" font-family="{MONO}" '
      f'font-size="11.5" fill="{SUBTLE}">{_esc(fmt_tick(xt, "s"))}</text>'
    )
  for yt in yticks:
    y = sy(yt)
    out.append(f'<line x1="{px0:.1f}" y1="{y:.1f}" x2="{px0 + pw:.1f}" y2="{y:.1f}" stroke="{GRID}"/>')
    out.append(
      f'<text x="{px0 - 9:.1f}" y="{y + 4:.1f}" text-anchor="end" font-family="{MONO}" '
      f'font-size="11.5" fill="{SUBTLE}">{_esc(fmt_tick(yt, " ms"))}</text>'
    )

  out.append(
    f'<text x="{px0 + pw / 2:.1f}" y="{py0 + ph + 38:.1f}" text-anchor="middle" font-family="{FONT}" '
    f'font-size="12.5" font-weight="600" fill="{MUTED}">Cold first-call compile time (seconds, log scale, lower is better)</text>'
  )
  out.append(
    f'<text x="20" y="{py0 + ph / 2:.1f}" text-anchor="middle" font-family="{FONT}" '
    f'font-size="12.5" font-weight="600" fill="{MUTED}" transform="rotate(-90 20 {py0 + ph / 2:.1f})">Warmed runtime (ms, log scale, lower is better)</text>'
  )

  for _wlbl, pts, _off in workloads:
    if len(pts) >= 2:
      x0, y0 = sx(pts[0][1]), sy(pts[0][2])
      for _eng, cx_v, cy_v, _col, _shp in pts[1:]:
        out.append(
          f'<line x1="{x0:.1f}" y1="{y0:.1f}" x2="{sx(cx_v):.1f}" y2="{sy(cy_v):.1f}" '
          f'stroke="#cbd5e1" stroke-width="1.35" stroke-dasharray="4 3"/>'
        )

  for _wlbl, pts, _off in workloads:
    for _eng, cx_v, cy_v, col, shp in pts[1:]:
      out.append(marker(sx(cx_v), sy(cy_v), col, shp))
  for _wlbl, pts, _off in workloads:
    _eng, cx_v, cy_v, col, shp = pts[0]
    out.append(marker(sx(cx_v), sy(cy_v), col, shp, r=6.8))

  for wlbl, pts, (dx, dy, anchor) in workloads:
    tx = sx(pts[0][1]) + dx
    ty = sy(pts[0][2]) + dy
    out.append(
      f'<text x="{tx:.1f}" y="{ty:.1f}" text-anchor="{anchor}" font-family="{FONT}" '
      f'font-size="11.5" font-weight="600" fill="{TEXT}" stroke="#fafbfc" stroke-width="3" paint-order="stroke">{_esc(wlbl)}</text>'
    )

  out.append(f'<text x="20" y="{h - 10}" font-family="{FONT}" font-size="11" fill="{SUBTLE}">{_esc(footer)}</text>')
  out.append("</svg>")
  return "\n".join(out) + "\n"


def _make_pareto_suite_svgs(assets_dir: Path) -> list[tuple[str, str]]:
  """Generate 3 uncluttered log-log Compile Time vs. Warmed Runtime scatter plots."""
  outputs: list[tuple[str, str]] = []

  div_cpu_p = assets_dir / "colab-epyc24-diverse.json"
  if div_cpu_p.exists():
    ws = json.loads(div_cpu_p.read_text()).get("workloads", {})
    specs = [
      (
        "PageRank",
        "pagerank_100k",
        "Parakeet (comprehension)",
        "Numba (parallel)",
        "JAX (jit segment_sum)",
        (10, -8, "start"),
      ),
      (
        "Bilateral",
        "bilateral_512",
        "Parakeet (2D comprehension)",
        "Numba (parallel)",
        "JAX (jit shifted stencil)",
        (-10, 4, "end"),
      ),
      (
        "Sinkhorn",
        "sinkhorn_2048",
        "Parakeet (NumPy precomputed C)",
        "Numba (parallel online)",
        "JAX (jit + logsumexp)",
        (10, -8, "start"),
      ),
      (
        "LogReg",
        "logreg_100k",
        "Parakeet (fused 1-pass parfor)",
        "Numba (parallel)",
        "JAX (jit + value_and_grad)",
        (10, -8, "start"),
      ),
      ("DTW", "dtw_1000x128", "Parakeet (par.parfor)", "Numba (parallel)", "JAX (vmap + lax.scan)", (10, 14, "start")),
      (
        "Viterbi",
        "viterbi_2000x128",
        "Parakeet (par.parfor)",
        "Numba (parallel)",
        "JAX (jit + lax.scan)",
        (10, 14, "start"),
      ),
      (
        "Lorenz RK4",
        "lorenz_rk4_100k",
        "Parakeet (par.parfor)",
        "Numba (parallel)",
        "JAX (jit + fori_loop)",
        (-10, 14, "end"),
      ),
    ]
    w_list = []
    for lbl, wk, parakeet_k, nb_k, jx_k, off in specs:
      arms = ws.get(wk, {}).get("arms", {})
      pts = []
      for eng, k, col, shp in (
        ("Parakeet", parakeet_k, PAR_MAIN, "circle"),
        ("Numba", nb_k, BASE_BLUE, "square"),
        ("JAX", jx_k, BASE_PURPLE, "diamond"),
      ):
        a = arms.get(k)
        if a and not a.get("skipped") and a.get("first_call_s") and a.get("median_ms"):
          pts.append((eng, float(a["first_call_s"]), float(a["median_ms"]), col, shp))
      if len(pts) >= 2:
        w_list.append((lbl, pts, off))
    if w_list:
      outputs.append(
        (
          "bench-pareto-diverse-epyc24.svg",
          _make_pareto_scatter_svg(
            title="Compile Time vs. Warmed Runtime on 24-Core EPYC (Diverse Suite)",
            subtitle="7 algorithms: Parakeet vs. Numba (@njit parallel) and JAX (jit, JAX_PLATFORMS=cpu).",
            footer="Source: docs/assets/colab-epyc24-diverse.json · 24-core AMD EPYC 7B13, fresh cache per stage",
            legend=[
              ("Parakeet (fastest style)", PAR_MAIN, "circle"),
              ("Numba (parallel)", BASE_BLUE, "square"),
              ("JAX (jit CPU)", BASE_PURPLE, "diamond"),
            ],
            workloads=w_list,
            xmin=0.1,
            xmax=3.0,
            ymin=0.8,
            ymax=400.0,
            xticks=(0.1, 0.2, 0.5, 1.0, 2.0),
            yticks=(1, 2, 5, 10, 20, 50, 100, 200),
          ),
        )
      )

  sci_p = assets_dir / "modal-cpu32-scientific.json"
  bio_p = assets_dir / "modal-cpu32-bio.json"
  rel_p = assets_dir / "modal-cpu32-release.json"
  if sci_p.exists() and bio_p.exists():
    sci_ws = json.loads(sci_p.read_text()).get("workloads", {})
    bio_ws = json.loads(bio_p.read_text()).get("workloads", {})
    w_list = []
    cpu32_specs = [
      (sci_ws, "Black-Scholes", "black_scholes_2m", "Parakeet (NumPy)", "Numba (parallel)", (0, -14, "middle")),
      (sci_ws, "Mandelbrot", "mandelbrot_1024", "Parakeet (comprehension)", "Numba (parallel)", (0, 22, "middle")),
      (sci_ws, "N-body", "nbody_4096", "Parakeet (par operators)", "Numba (parallel)", (10, 12, "start")),
      (sci_ws, "2D Jacobi", "jacobi_2d_1024", "Parakeet (par operators)", "Numba (parallel)", (-10, 4, "end")),
      (sci_ws, "EMA scan", "ema_scan_10m", "Parakeet (parallel scan)", "Numba (1T)", (-10, 4, "end")),
      (sci_ws, "K-means", "kmeans_200k", "Parakeet (NumPy)", "Numba (parallel)", (10, -6, "start")),
      (
        bio_ws,
        "Myers edit",
        "edit_distance_1000x256",
        "Parakeet (Myers, multicore)",
        "Numba (parallel)",
        (10, 14, "start"),
      ),
      (
        bio_ws,
        "Gotoh",
        "gotoh_align_200x128",
        "Parakeet (traceback, multicore)",
        "Numba (parallel)",
        (10, -8, "start"),
      ),
      (bio_ws, "Tanimoto", "tanimoto_256x8192", "Parakeet (tiled, multicore)", "Numba (parallel)", (10, -7, "start")),
      (bio_ws, "BAM pileup", "bam_pileup_2m", "Parakeet (scatter, multicore)", "Numba (parallel)", (-10, -6, "end")),
    ]
    for src_ws, lbl, wk, parakeet_k, nb_k, off in cpu32_specs:
      arms = src_ws.get(wk, {}).get("arms", {})
      parakeet_a, nb_a = arms.get(parakeet_k), arms.get(nb_k)
      if parakeet_a and nb_a and parakeet_a.get("first_call_s") and nb_a.get("first_call_s"):
        w_list.append(
          (
            lbl,
            [
              ("Parakeet", float(parakeet_a["first_call_s"]), float(parakeet_a["median_ms"]), PAR_MAIN, "circle"),
              ("Numba", float(nb_a["first_call_s"]), float(nb_a["median_ms"]), BASE_BLUE, "square"),
            ],
            off,
          )
        )
    if rel_p.exists():
      rm = _index_flat_rows(json.loads(rel_p.read_text())["rows"])
      for lbl, task, sz, off in (
        ("1-NN (256×1024)", "nn", "small", (10, 4, "start")),
        ("RBF (256×1024)", "rbf", "small", (10, 4, "start")),
        ("GBDT split", "split", "default", (-10, 13, "end")),
      ):
        parakeet_r = rm.get((task, sz, "pk-numpy"))
        nb_r = rm.get((task, sz, "numba-parallel"))
        ko_r = rm.get((task, sz, "keops"))
        pts = []
        if parakeet_r and parakeet_r.get("first_call_s"):
          pts.append(
            ("Parakeet", float(parakeet_r["first_call_s"]), float(parakeet_r["median_ms"]), PAR_MAIN, "circle")
          )
        if nb_r and nb_r.get("first_call_s"):
          pts.append(("Numba", float(nb_r["first_call_s"]), float(nb_r["median_ms"]), BASE_BLUE, "square"))
        if ko_r and ko_r.get("first_call_s"):
          pts.append(("PyKeOps", float(ko_r["first_call_s"]), float(ko_r["median_ms"]), PAR_LEGACY, "triangle"))
        if len(pts) >= 2:
          w_list.append((lbl, pts, off))
    if w_list:
      outputs.append(
        (
          "bench-pareto-cpu32-scibio.svg",
          _make_pareto_scatter_svg(
            title="Compile Time vs. Warmed Runtime on 32-Core CPU (Sci, Bio & Arrays)",
            subtitle="13 workloads: Parakeet (C compiler) vs. Numba (LLVM JIT) and PyKeOps (C++).",
            footer="Source: docs/assets/modal-cpu32-{scientific,bio,release}.json · 32-core x86_64 Linux, cold cache",
            legend=[
              ("Parakeet", PAR_MAIN, "circle"),
              ("Numba (@njit)", BASE_BLUE, "square"),
              ("PyKeOps (C++)", PAR_LEGACY, "triangle"),
            ],
            workloads=w_list,
            xmin=0.14,
            xmax=7.5,
            ymin=0.025,
            ymax=200.0,
            xticks=(0.2, 0.5, 1.0, 2.0, 5.0),
            yticks=(0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50, 100),
          ),
        )
      )

  ng_p = assets_dir / "colab-a100-nanogpt.json"
  div_gpu_p = assets_dir / "colab-a100-diverse.json"
  if ng_p.exists() and div_gpu_p.exists():
    ng_cfgs = json.loads(ng_p.read_text()).get("configs", {})
    dg_ws = json.loads(div_gpu_p.read_text()).get("workloads", {})
    w_list = []

    dg_specs = [
      (
        "Bilateral 1024²",
        "bilateral_1024_gpu",
        "Parakeet (CUDA)",
        "PyTorch (CUDA torch.compile)",
        "JAX (CUDA jit)",
        (-10, 4, "end"),
      ),
      (
        "Sinkhorn 4096²",
        "sinkhorn_4096_gpu",
        "Parakeet (CUDA, precomputed C)",
        "PyTorch (CUDA torch.compile)",
        "JAX (CUDA jit)",
        (10, -6, "start"),
      ),
      (
        "Lorenz RK4 250k",
        "lorenz_rk4_250k_gpu",
        "Parakeet (CUDA par.parfor)",
        None,
        "JAX (CUDA jit)",
        (10, 4, "start"),
      ),
      (
        "LogReg 200k AD",
        "logreg_200k_gpu",
        "Parakeet (CUDA par.value_and_grad)",
        None,
        "JAX (CUDA jit + value_and_grad)",
        (-10, -7, "end"),
      ),
    ]
    for lbl, wk, parakeet_k, tc_k, jx_k, off in dg_specs:
      arms = dg_ws.get(wk, {}).get("arms", {})
      pts = []
      for eng, k, col, shp in (
        ("Parakeet", parakeet_k, PAR_MAIN, "circle"),
        ("torch.compile", tc_k, BASE_BLUE, "square"),
        ("JAX", jx_k, BASE_PURPLE, "diamond"),
      ):
        if k and k in arms and not arms[k].get("skipped"):
          pts.append((eng, float(arms[k]["first_call_s"]), float(arms[k]["median_ms"]), col, shp))
      if len(pts) >= 2:
        w_list.append((lbl, pts, off))

    ng_specs = [
      (
        "nanoGPT Small (TF32)",
        "small_B16_T64_C128_L2",
        "parakeet_batched_tf32",
        "torch_compile_tf32",
        "jax_jit_tf32",
        (10, 14, "start"),
      ),
      (
        "nanoGPT Med (TF32)",
        "med_B32_T128_C256_L4",
        "parakeet_batched_tf32",
        "torch_compile_tf32",
        "jax_jit_tf32",
        (-10, -8, "end"),
      ),
    ]
    for lbl, cfg, parakeet_k, tc_k, jx_k, off in ng_specs:
      arms = ng_cfgs.get(cfg, {})
      pts = []
      for eng, k, col, shp in (
        ("Parakeet", parakeet_k, PAR_MAIN, "circle"),
        ("torch.compile", tc_k, BASE_BLUE, "square"),
        ("JAX", jx_k, BASE_PURPLE, "diamond"),
      ):
        if k in arms and arms[k].get("compile_s") is not None:
          pts.append((eng, float(arms[k]["compile_s"]), float(arms[k]["median_ms"]), col, shp))
      if len(pts) >= 2:
        w_list.append((lbl, pts, off))

    if w_list:
      outputs.append(
        (
          "bench-pareto-a100-gpu.svg",
          _make_pareto_scatter_svg(
            title="Compile Time vs. Warmed Runtime on NVIDIA A100 GPU",
            subtitle="Diverse GPU kernels & nanoGPT training: Parakeet CUDA vs. torch.compile and JAX jit.",
            footer="Source: docs/assets/colab-a100-{diverse,nanogpt}.json · NVIDIA A100-SXM4-40GB, GPU-resident",
            legend=[
              ("Parakeet (CUDA)", PAR_MAIN, "circle"),
              ("torch.compile (CUDA)", BASE_BLUE, "square"),
              ("JAX (CUDA jit)", BASE_PURPLE, "diamond"),
            ],
            workloads=w_list,
            xmin=0.12,
            xmax=110.0,
            ymin=0.2,
            ymax=95.0,
            xticks=(0.2, 0.5, 1, 2, 5, 10, 20, 50, 100),
            yticks=(0.2, 0.5, 1, 2, 5, 10, 20, 50),
          ),
        )
      )

  return outputs


def _make_compiler_two_panel_svg(
  *,
  title: str,
  subtitle: str,
  footer: str,
  rows: list[tuple[str, float | None, list[float] | str, str, bool]],
  first_call_label: str = "Cold compile time (s)",
) -> str:
  """Render a two-panel side-by-side bar chart separating Cold Compile Time (s) from Warmed Runtime (ms)."""
  w = 780
  row_h = 34.0
  header_h = 92.0
  footer_h = 44.0
  plot_h = len(rows) * row_h
  h = int(header_h + plot_h + footer_h)

  label_w = 212.0
  val_w = 56.0
  gap_w = 28.0
  panel_w = (w - 32.0 - label_w - 2 * val_w - gap_w) / 2.0
  x_left = 18.0 + label_w
  x_right = x_left + panel_w + val_w + gap_w
  y0 = header_h

  max_compile = max((c for _, c, s, _, _ in rows if c is not None and not isinstance(s, str)), default=1.0) * 1.15
  max_run = max((median(s) for _, _, s, _, _ in rows if not isinstance(s, str) and s), default=1.0) * 1.15

  def _w_left(v: float) -> float:
    return max(4.0, (v / max_compile) * panel_w)

  def _w_right(v: float) -> float:
    return max(4.0, (v / max_run) * panel_w)

  out = [
    f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img" '
    f'aria-label="{_esc(title)}">',
    f'<rect x="0.5" y="0.5" width="{w - 1}" height="{h - 1}" rx="10" fill="{BG}" stroke="{CARD_BORDER}"/>',
    f'<text x="20" y="28" font-family="{FONT}" font-size="16" font-weight="700" fill="{TEXT}">{_esc(title)}</text>',
    f'<text x="20" y="48" font-family="{FONT}" font-size="12.5" fill="{MUTED}">{_esc(subtitle)}</text>',
    f'<text x="{x_left + panel_w / 2:.1f}" y="76" text-anchor="middle" font-family="{FONT}" '
    f'font-size="12.5" font-weight="700" fill="{TEXT}">{_esc(first_call_label)}</text>',
    f'<text x="{x_right + panel_w / 2:.1f}" y="76" text-anchor="middle" font-family="{FONT}" '
    f'font-size="12.5" font-weight="700" fill="{TEXT}">Warmed Step Runtime (ms, lower is faster)</text>',
    f'<rect x="{x_left:.1f}" y="{y0:.1f}" width="{panel_w:.1f}" height="{plot_h:.1f}" rx="5" fill="#fafbfc" stroke="{GRID}"/>',
    f'<rect x="{x_right:.1f}" y="{y0:.1f}" width="{panel_w:.1f}" height="{plot_h:.1f}" rx="5" fill="#fafbfc" stroke="{GRID}"/>',
  ]

  for i, (name, comp_s, samples_ms, color, is_pk) in enumerate(rows):
    cy = y0 + (i + 0.5) * row_h
    if i > 0:
      sy = y0 + i * row_h
      out.append(
        f'<line x1="{x_left:.1f}" y1="{sy:.1f}" x2="{x_left + panel_w:.1f}" y2="{sy:.1f}" stroke="{GRID_SUB}"/>'
      )
      out.append(
        f'<line x1="{x_right:.1f}" y1="{sy:.1f}" x2="{x_right + panel_w:.1f}" y2="{sy:.1f}" stroke="{GRID_SUB}"/>'
      )

    if isinstance(samples_ms, str):
      low = samples_ms.lower()
      is_oom = "memory limit" in low or "out of memory" in low or bool(re.search(r"\boom\b", low))
      row_bg = "#fff7ed" if is_oom else "#fef2f2"
      badge_fg = "#c2410c" if is_oom else "#b91c1c"
      badge_bg = "#ffedd5" if is_oom else "#fee2e2"
      badge_stroke = "#fdba74" if is_oom else "#fca5a5"
      right_tag = "OOM" if is_oom else "FAILED"
      for px in (x_left, x_right):
        out.append(
          f'<rect x="{px + 1:.1f}" y="{cy - row_h * 0.44:.1f}" width="{panel_w - 2:.1f}" height="{row_h * 0.88:.1f}" rx="3" fill="{row_bg}"/>'
        )
      weight = "700" if is_pk else "500"
      out.append(
        f'<text x="{x_left - 10:.1f}" y="{cy + 4.5:.1f}" text-anchor="end" font-family="{FONT}" '
        f'font-size="12.8" font-weight="{weight}" fill="{badge_fg}">{_esc(name)}</text>'
      )
      short_reason = samples_ms if len(samples_ms) <= 24 else samples_ms[:21] + "..."
      for px in (x_left, x_right):
        out.append(
          f'<rect x="{px + 4:.1f}" y="{cy - 9.0:.1f}" width="{max(40.0, panel_w - 8):.1f}" height="18.0" '
          f'rx="3.5" fill="{badge_bg}" stroke="{badge_stroke}" stroke-dasharray="4,3"/>'
        )
        out.append(
          f'<text x="{px + 10:.1f}" y="{cy + 4.0:.1f}" font-family="{FONT}" font-size="10.8" '
          f'font-weight="600" fill="{badge_fg}">{_esc(short_reason)}</text>'
        )
      out.append(
        f'<text x="{x_left + panel_w + 6:.1f}" y="{cy + 4.5:.1f}" font-family="{MONO}" '
        f'font-size="11.5" font-weight="700" fill="{badge_fg}">{right_tag}</text>'
      )
      out.append(
        f'<text x="{x_right + panel_w + 6:.1f}" y="{cy + 4.5:.1f}" font-family="{MONO}" '
        f'font-size="11.5" font-weight="700" fill="{badge_fg}">{right_tag}</text>'
      )
      continue

    med_ms = median(samples_ms)
    if is_pk:
      bg_fill = "#fffbeb" if color == PAR_LEGACY else "#f0fdfa"
      out.append(
        f'<rect x="{x_left + 1:.1f}" y="{cy - row_h * 0.44:.1f}" width="{panel_w - 2:.1f}" height="{row_h * 0.88:.1f}" rx="3" fill="{bg_fill}"/>'
      )
      out.append(
        f'<rect x="{x_right + 1:.1f}" y="{cy - row_h * 0.44:.1f}" width="{panel_w - 2:.1f}" height="{row_h * 0.88:.1f}" rx="3" fill="{bg_fill}"/>'
      )

    weight = "700" if is_pk else "500"
    lfill = PAR_LEGACY if color == PAR_LEGACY else (PAR_ALT if is_pk else TEXT)
    out.append(
      f'<text x="{x_left - 10:.1f}" y="{cy + 4.5:.1f}" text-anchor="end" font-family="{FONT}" '
      f'font-size="12.8" font-weight="{weight}" fill="{lfill}">{_esc(name)}</text>'
    )
    # Left panel: compile time (s)
    comp_val = 0.0 if comp_s is None else comp_s
    wl = _w_left(comp_val)
    out.append(
      f'<rect x="{x_left:.1f}" y="{cy - 9.0:.1f}" width="{wl:.1f}" height="18.0" rx="3.5" fill="{color}" fill-opacity="0.88"/>'
    )
    out.append(
      f'<text x="{x_left + panel_w + 6:.1f}" y="{cy + 4.5:.1f}" font-family="{MONO}" '
      f'font-size="11.8" font-weight="{weight}" fill="{lfill}">{comp_val:.3g} s</text>'
    )
    # Right panel: warmed runtime (ms) + replicate dots
    wr = _w_right(med_ms)
    out.append(
      f'<rect x="{x_right:.1f}" y="{cy - 9.0:.1f}" width="{wr:.1f}" height="18.0" rx="3.5" fill="{color}" fill-opacity="0.88"/>'
    )
    for sv in samples_ms:
      sx_dot = x_right + min(panel_w - 3.0, _w_right(sv))
      out.append(f'<circle cx="{sx_dot:.1f}" cy="{cy:.1f}" r="2.3" fill="{TEXT}" fill-opacity="0.44"/>')
    out.append(
      f'<text x="{x_right + panel_w + 6:.1f}" y="{cy + 4.5:.1f}" font-family="{MONO}" '
      f'font-size="11.8" font-weight="{weight}" fill="{lfill}">{_fmt_ms(med_ms)} ms</text>'
    )

  out.append(f'<text x="20" y="{h - 12}" font-family="{FONT}" font-size="11" fill="{SUBTLE}">{_esc(footer)}</text>')
  out.append("</svg>")
  return "\n".join(out) + "\n"


def _make_a100_compiler_svgs(assets_dir: Path) -> list[tuple[str, str]]:
  comp_path = assets_dir / "colab-a100-nanogpt-compilers.json"
  if not comp_path.exists():
    return []
  data = json.loads(comp_path.read_text())
  cfgs = data["configs"]
  footer = "Source: docs/assets/colab-a100-nanogpt-compilers.json · NVIDIA A100-SXM4-40GB, fresh cache (left) & 20 warmed steps (right)"

  def _rows_for(cfg_d: dict):
    spec = [
      ("parakeet_tf32_nvrtc", "Parakeet (NVRTC, TF32)", PAR_MAIN, True),
      ("parakeet_tf32_nvcc", "Parakeet (nvcc -O3, TF32)", PAR_ALT, True),
      ("parakeet_tf32_ptx", "Parakeet (direct PTX, TF32)", PAR_LEGACY, True),
      ("torch_compile_tf32", "torch.compile (TF32)", BASE_BLUE, False),
      ("torch_sdpa_compile_tf32", "torch.compile (SDPA, TF32)", BASE_BLUE, False),
      ("torch_compile_fp32", "torch.compile (FP32)", BASE_BLUE, False),
      ("jax_jit_tf32", "JAX (jit, TF32)", BASE_PURPLE, False),
      ("jax_jit_fp32", "JAX (jit, FP32)", BASE_PURPLE, False),
      ("torch_eager_fp32", "PyTorch (eager, FP32)", BASE_SLATE, False),
    ]
    rows = []
    for key, label, color, is_pk in spec:
      entry = cfg_d.get(key)
      if entry and entry.get("samples_ms") and entry.get("compile_s") is not None:
        rows.append((label, float(entry["compile_s"]), list(entry["samples_ms"]), color, is_pk))
    rows.sort(key=lambda item: median(item[2]))
    return rows

  outputs: list[tuple[str, str]] = []
  if "small_B16_T64_C128_L2" in cfgs:
    outputs.append(
      (
        "bench-a100-compilers-small.svg",
        _make_compiler_two_panel_svg(
          title="CUDA Compiler Backends on A100: Small nanoGPT (16×64×128×2L)",
          subtitle="Cold compile time (left, s) vs. warmed step runtime (right, ms) across NVRTC, nvcc -O3, and direct PTX.",
          footer=footer,
          rows=_rows_for(cfgs["small_B16_T64_C128_L2"]),
        ),
      )
    )
  if "med_B32_T128_C256_L4" in cfgs:
    outputs.append(
      (
        "bench-a100-compilers-med.svg",
        _make_compiler_two_panel_svg(
          title="CUDA Compiler Backends on A100: Medium nanoGPT (32×128×256×4L)",
          subtitle="Direct PTX cuts cold compile time (23.4 s vs. 27.0 s NVRTC); NVRTC & nvcc -O3 lead warmed runtime (13.7 ms).",
          footer=footer,
          rows=_rows_for(cfgs["med_B32_T128_C256_L4"]),
        ),
      )
    )
  return outputs


def _make_a100_suite_svgs(assets_dir: Path) -> list[tuple[str, str]]:
  outputs: list[tuple[str, str]] = []

  # 1. Release scale (1,024 x 4,096 x 32 etc.) on A100
  rel_path = assets_dir / "colab-a100-release.json"
  if rel_path.exists():
    d = json.loads(rel_path.read_text())
    rm = _index_flat_rows(d["rows"])
    footer = "Source: docs/assets/colab-a100-release.json · NVIDIA A100-SXM4-40GB, TF32 enabled, n=21 replicates"

    nn_arms = _build_arms(
      rm,
      "nn",
      "large",
      [
        ("pk-numpy", "Parakeet (NumPy)", PAR_MAIN, True),
        ("pk-comp", "Parakeet (comprehension)", PAR_MAIN, True),
        ("pk-par", "Parakeet (par operators)", PAR_ALT, True),
        ("pk-map", "Parakeet (nested par.map)", PAR_ALT, True),
        ("faiss-flat", "Faiss (FlatL2)", BASE_BLUE, False),
        ("torch-cdist", "PyTorch (cdist)", BASE_BLUE, False),
        ("torch-compile", "torch.compile (cdist)", BASE_BLUE, False),
        ("torch-compile-broadcast", "torch.compile (broadcast)", BASE_BLUE, False),
        ("jax-jit", "JAX (jit)", BASE_PURPLE, False),
        ("keops", "PyKeOps", BASE_BLUE, False),
        ("cupy", "CuPy (broadcast)", BASE_SLATE, False),
      ],
    )
    if nn_arms:
      outputs.append(
        (
          "bench-1nn-gpu-a100.svg",
          _make_single_dot_svg(
            title="GPU Exact 1-NN on NVIDIA A100 (1,024 × 4,096 × 32)",
            subtitle="All four parallel Parakeet styles vs. Faiss, PyTorch, JAX, PyKeOps, and CuPy.",
            footer=footer,
            arms=nn_arms,
            vmin=0.1,
            vmax=15.0,
          ),
        )
      )

    rbf_arms = _build_arms(
      rm,
      "rbf",
      "large",
      [
        ("pk-numpy", "Parakeet (NumPy)", PAR_MAIN, True),
        ("pk-helpers", "Parakeet (helpers)", PAR_MAIN, True),
        ("pk-par", "Parakeet (par operators)", PAR_ALT, True),
        ("torch-compile", "torch.compile (cdist)", BASE_BLUE, False),
        ("torch-cdist", "PyTorch (cdist)", BASE_BLUE, False),
        ("torch-compile-broadcast", "torch.compile (broadcast)", BASE_BLUE, False),
        ("jax-jit", "JAX (jit)", BASE_PURPLE, False),
        ("keops", "PyKeOps", BASE_BLUE, False),
        ("cupy", "CuPy (broadcast)", BASE_SLATE, False),
      ],
    )
    if rbf_arms:
      outputs.append(
        (
          "bench-rbf-gpu-a100.svg",
          _make_single_dot_svg(
            title="GPU Gaussian / RBF Regression on NVIDIA A100 (1,024 × 4,096 × 32)",
            subtitle="Zero N × M materialization vs. PyTorch, JAX, PyKeOps, and CuPy.",
            footer=footer,
            arms=rbf_arms,
            vmin=0.2,
            vmax=15.0,
          ),
        )
      )

  # 2. Large scale (16,384 x 65,536 x 32, 4x16x4096x64, 10M x 256) on A100
  lg_path = assets_dir / "colab-a100-large.json"
  if lg_path.exists():
    d = json.loads(lg_path.read_text())
    rm = _index_flat_rows(d["rows"])
    footer = (
      "Source: docs/assets/colab-a100-large.json · NVIDIA A100-SXM4-40GB, TF32, n=21 (CuPy OOMs 137 GB on 1-NN/RBF)"
    )

    nn_lg = _build_arms(
      rm,
      "nn",
      "xlarge",
      [
        ("pk-numpy", "Parakeet (NumPy)", PAR_MAIN, True),
        ("pk-comp", "Parakeet (comprehension)", PAR_MAIN, True),
        ("pk-par", "Parakeet (par operators)", PAR_ALT, True),
        ("pk-map", "Parakeet (nested par.map)", PAR_ALT, True),
        ("torch-compile", "torch.compile (cdist)", BASE_BLUE, False),
        ("faiss-flat", "Faiss (FlatL2)", BASE_BLUE, False),
        ("keops", "PyKeOps", BASE_BLUE, False),
        ("torch-cdist", "PyTorch (cdist)", BASE_BLUE, False),
        ("torch-compile-broadcast", "torch.compile (broadcast)", BASE_BLUE, False),
        ("jax-jit", "JAX (jit)", BASE_PURPLE, False),
      ],
    )
    if nn_lg:
      outputs.append(
        (
          "bench-1nn-large-a100.svg",
          _make_single_dot_svg(
            title="Large-Scale Exact 1-NN on NVIDIA A100 (16,384 × 65,536 × 32)",
            subtitle="1.07 billion pairs (CuPy OOMs at 137 GB); Parakeet 4.7× faster than JAX jit.",
            footer=footer,
            arms=nn_lg,
            vmin=5.0,
            vmax=100.0,
          ),
        )
      )

    rbf_lg = _build_arms(
      rm,
      "rbf",
      "xlarge",
      [
        ("pk-numpy", "Parakeet (NumPy)", PAR_MAIN, True),
        ("pk-helpers", "Parakeet (helpers)", PAR_MAIN, True),
        ("pk-par", "Parakeet (par operators)", PAR_ALT, True),
        ("keops", "PyKeOps", BASE_BLUE, False),
        ("torch-compile-broadcast", "torch.compile (broadcast)", BASE_BLUE, False),
        ("torch-cdist", "PyTorch (cdist)", BASE_BLUE, False),
        ("jax-jit", "JAX (jit)", BASE_PURPLE, False),
      ],
    )
    if rbf_lg:
      outputs.append(
        (
          "bench-rbf-large-a100.svg",
          _make_single_dot_svg(
            title="Large-Scale RBF Regression on NVIDIA A100 (16,384 × 65,536 × 32)",
            subtitle="CuPy OOMs at 137 GB; Parakeet beats torch.compile (broadcast), PyTorch cdist, and JAX.",
            footer=footer,
            arms=rbf_lg,
            vmin=15.0,
            vmax=100.0,
          ),
        )
      )

    attn_lg = _build_arms(
      rm,
      "causal",
      "default",
      [
        ("pk-numpy", "Parakeet (NumPy)", PAR_MAIN, True),
        ("pk-helpers", "Parakeet (helpers)", PAR_ALT, True),
        ("torch-sdpa", "PyTorch (SDPA)", BASE_BLUE, False),
        ("torch-compile", "torch.compile (SDPA)", BASE_BLUE, False),
        ("jax-jit", "JAX (jit)", BASE_PURPLE, False),
        ("cupy", "CuPy (broadcast)", BASE_SLATE, False),
      ],
    )
    if attn_lg:
      outputs.append(
        (
          "bench-attn-large-a100.svg",
          _make_single_dot_svg(
            title="Large-Scale Causal Attention on NVIDIA A100 (4 × 16 × 4,096 × 64)",
            subtitle="Online monoidal tiling + affine causal block skipping vs. SDPA, JAX, and CuPy.",
            footer=footer,
            arms=attn_lg,
            vmin=4.0,
            vmax=80.0,
          ),
        )
      )

    split_lg = _build_arms(
      rm,
      "split",
      "default",
      [
        ("pk-par", "Parakeet (par operators)", PAR_MAIN, True),
        ("pk-comp", "Parakeet (comprehension)", PAR_MAIN, True),
        ("pk-numpy", "Parakeet (NumPy)", PAR_ALT, True),
        ("pk-loop", "Parakeet (loop)", PAR_ALT, True),
        ("jax-jit", "JAX (jit)", BASE_PURPLE, False),
        ("torch-compile", "torch.compile", BASE_BLUE, False),
        ("torch-scatter", "PyTorch (scatter)", BASE_BLUE, False),
        ("cupy", "CuPy (add.at)", BASE_SLATE, False),
      ],
    )
    if split_lg:
      outputs.append(
        (
          "bench-gbdt-large-a100.svg",
          _make_single_dot_svg(
            title="Large-Scale GBDT Histogram Split on NVIDIA A100 (10,000,000 × 256)",
            subtitle="All four Parakeet styles fuse into one atomic scatter pass (1.8× faster than PyTorch/CuPy).",
            footer=footer,
            arms=split_lg,
            vmin=2.5,
            vmax=9.0,
          ),
        )
      )

    cce_lg = _build_arms(
      rm,
      "cce",
      "default",
      [
        ("pk-numpy", "Parakeet (NumPy)", PAR_MAIN, True),
        ("pk-helpers", "Parakeet (helpers)", PAR_ALT, True),
        ("torch-compile", "torch.compile", BASE_BLUE, False),
        ("torch-cross-entropy", "PyTorch (cross-entropy)", BASE_BLUE, False),
        ("jax-jit", "JAX (jit)", BASE_PURPLE, False),
        ("cupy", "CuPy", BASE_SLATE, False),
      ],
    )
    if cce_lg:
      outputs.append(
        (
          "bench-cce-large-a100.svg",
          _make_single_dot_svg(
            title="Large-Scale Linear Cross-Entropy on NVIDIA A100 (4,096 × 512 × 65,536)",
            subtitle="Zero 4,096×65,536 logit buffer; scalar W-tile stride bottleneck vs. cuBLAS + fused CE.",
            footer=footer,
            arms=cce_lg,
            vmin=2.0,
            vmax=220.0,
          ),
        )
      )

  # 3. nanoGPT full suite (incl. par.nn.Module + host Adam) on A100
  ng_path = assets_dir / "colab-a100-nanogpt.json"
  if ng_path.exists():
    d = json.loads(ng_path.read_text())
    cfgs = d["configs"]
    footer = "Source: docs/assets/colab-a100-nanogpt.json · NVIDIA A100-SXM4-40GB, n=20 steps (0 cuBLAS in Parakeet)"

    def _ng_arms(cfg_d: dict):
      spec = [
        ("parakeet_batched_tf32", "Parakeet (NumPy functional, TF32)", PAR_MAIN, True),
        ("parakeet_nn_module_tf32", "Parakeet (par.nn.Module, TF32)", PAR_ALT, True),
        ("parakeet_batched_fp32", "Parakeet (NumPy functional, FP32)", PAR_ALT, True),
        ("parakeet_nn_module_fp32", "Parakeet (par.nn.Module, FP32)", PAR_ALT, True),
        ("parakeet_host_adam_fp32", "Parakeet (host Adam, FP32)", PAR_LEGACY, True),
        ("torch_eager_fp32", "PyTorch (eager, FP32)", BASE_SLATE, False),
        ("torch_compile_fp32", "torch.compile (FP32)", BASE_BLUE, False),
        ("torch_compile_tf32", "torch.compile (TF32)", BASE_BLUE, False),
        ("torch_sdpa_compile_tf32", "torch.compile (SDPA, TF32)", BASE_BLUE, False),
        ("jax_jit_fp32", "JAX (jit, FP32)", BASE_PURPLE, False),
        ("jax_jit_tf32", "JAX (jit, TF32)", BASE_PURPLE, False),
      ]
      arms = []
      for key, label, color, is_pk in spec:
        entry = cfg_d.get(key)
        if entry and entry.get("samples_ms"):
          arms.append((label, entry["samples_ms"], color, is_pk))
      arms.sort(key=lambda item: median(item[1]))
      return arms

    if "small_B16_T64_C128_L2" in cfgs:
      outputs.append(
        (
          "bench-nanogpt-small-a100.svg",
          _make_single_dot_svg(
            title="nanoGPT Small Training Step on NVIDIA A100 (16 × 64 × 128 × 2L)",
            subtitle="Forward + backward + Adam across Parakeet functional, nn.Module, and host-Adam vs. PyTorch & JAX.",
            footer=footer,
            arms=_ng_arms(cfgs["small_B16_T64_C128_L2"]),
            vmin=1.2,
            vmax=12.0,
          ),
        )
      )
    if "med_B32_T128_C256_L4" in cfgs:
      outputs.append(
        (
          "bench-nanogpt-med-a100.svg",
          _make_single_dot_svg(
            title="nanoGPT Medium Training Step on NVIDIA A100 (32 × 128 × 256 × 4L)",
            subtitle="Parakeet functional & nn.Module TF32 beat PyTorch eager (13.9–15.4 ms vs. 17.8 ms), zero cuBLAS.",
            footer=footer,
            arms=_ng_arms(cfgs["med_B32_T128_C256_L4"]),
            vmin=4.0,
            vmax=75.0,
          ),
        )
      )

  # 4. Pairwise fold scaling on A100 (untiled vs. tiled, R = 1,024..16,384)
  pw_path = assets_dir / "colab-a100-pairwise.json"
  if pw_path.exists():
    pw = json.loads(pw_path.read_text())
    off_np = {
      r["references"]: r for r in pw["rows"] if r["source"] == "numpy" and not r["enabled"] and "samples_ms" in r
    }
    on_np = {r["references"]: r for r in pw["rows"] if r["source"] == "numpy" and r["enabled"] and "samples_ms" in r}
    on_dsl = {r["references"]: r for r in pw["rows"] if r["source"] == "dsl" and r["enabled"] and "samples_ms" in r}
    refs = [1024, 4096, 16384]
    if all(r in off_np and r in on_np and r in on_dsl for r in refs):
      w, h = CARD_W, 360
      out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img" '
        'aria-label="Exact 1-NN pairwise fold scaling on NVIDIA A100 (untiled vs tiled)">',
        f'<rect x="0.5" y="0.5" width="{w - 1}" height="{h - 1}" rx="10" fill="{BG}" stroke="{CARD_BORDER}"/>',
        f'<text x="20" y="28" font-family="{FONT}" font-size="16" font-weight="700" fill="{TEXT}">'
        "Exact 1-NN Pairwise Fold Scaling on NVIDIA A100 (Log Latency)</text>",
        f'<text x="20" y="48" font-family="{FONT}" font-size="12.5" fill="{MUTED}">'
        "1,024 queries × R references × 32 float32 features (n=21): 206× speedup at R = 16,384.</text>",
      ]
      lx0, ly0, lw, lh = 72.0, 68.0, w - 98.0, 218.0
      out.append(
        f'<rect x="{lx0:.1f}" y="{ly0:.1f}" width="{lw:.1f}" height="{lh:.1f}" rx="5" fill="#fafbfc" stroke="{GRID}"/>'
      )

      def sx_pw(r: int) -> float:
        idx = math.log2(r / 1024.0) / 4.0
        return lx0 + 58.0 + idx * (lw - 116.0)

      ymin, ymax = 0.1, 200.0
      lmin, lmax = math.log10(ymin), math.log10(ymax)

      def sy_pw(v: float) -> float:
        clamped = max(ymin, min(ymax, v))
        return ly0 + lh - (math.log10(clamped) - lmin) / (lmax - lmin) * (lh - 16.0) - 8.0

      for yt in (0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0):
        yy = sy_pw(yt)
        is_dec = abs(math.log10(yt) - round(math.log10(yt))) < 1e-6
        out.append(
          f'<line x1="{lx0:.1f}" y1="{yy:.1f}" x2="{lx0 + lw:.1f}" y2="{yy:.1f}" '
          f'stroke="{GRID if is_dec else GRID_SUB}"/>'
        )
        if yt in (0.1, 0.5, 1.0, 5.0, 10.0, 50.0, 100.0):
          out.append(
            f'<text x="{lx0 - 10:.1f}" y="{yy + 4.5:.1f}" text-anchor="end" font-family="{MONO}" '
            f'font-size="11.5" fill="{SUBTLE}">{yt:g}</text>'
          )

      for r in refs:
        xx = sx_pw(r)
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
        f'font-family="{FONT}" font-size="12.5" fill="{SUBTLE}">Latency (ms, log scale)</text>'
      )

      series = [
        ("Untiled (full Q×R distance matrix)", off_np, PAR_LEGACY, "0", -5.0),
        ("Tiled pairwise fold (broadcasting NumPy)", on_np, PAR_MAIN, "0", 0.0),
        ("Tiled pairwise fold (nested par.map)", on_dsl, PAR_ALT, "5,3", 5.0),
      ]
      for label, rdict, color, dash, xoff in series:
        pts = []
        for r in refs:
          s = rdict[r]["samples_ms"]
          _, q1, med, q3, _ = _stats(s)
          xx = sx_pw(r) + xoff
          pts.append((xx, sy_pw(med), med, r))
          out.append(
            f'<line x1="{xx:.1f}" y1="{sy_pw(q1):.1f}" x2="{xx:.1f}" y2="{sy_pw(q3):.1f}" '
            f'stroke="{color}" stroke-width="5.0" stroke-opacity="0.35" stroke-linecap="round"/>'
          )
          for j, sv in enumerate(s):
            jx = xx + _jitter(f"a100pw:{label}:{r}", j, amplitude=3.8)
            out.append(f'<circle cx="{jx:.1f}" cy="{sy_pw(sv):.1f}" r="2.2" fill="{color}" fill-opacity="0.34"/>')
        d_attr = " ".join(f"{'M' if k == 0 else 'L'}{p[0]:.1f},{p[1]:.1f}" for k, p in enumerate(pts))
        dash_str = f' stroke-dasharray="{dash}"' if dash != "0" else ""
        out.append(f'<path d="{d_attr}" fill="none" stroke="{color}" stroke-width="2.8"{dash_str}/>')
        for xx, yy, _med, _ in pts:
          out.append(
            f'<circle cx="{xx:.1f}" cy="{yy:.1f}" r="5.0" fill="{color}" stroke="#ffffff" stroke-width="1.5"/>'
          )

      x16 = sx_pw(16384)
      out.append(
        f'<text x="{x16 - 14:.1f}" y="{sy_pw(off_np[16384]["median_ms"]) - 10:.1f}" text-anchor="end" '
        f'font-family="{MONO}" font-size="12.5" font-weight="700" fill="{PAR_LEGACY}">100.3 ms (untiled)</text>'
      )
      out.append(
        f'<text x="{x16 - 14:.1f}" y="{sy_pw(on_np[16384]["median_ms"]) - 14:.1f}" text-anchor="end" '
        f'font-family="{MONO}" font-size="12.5" font-weight="700" fill="{PAR_ALT}">0.49 ms (206× faster)</text>'
      )

      # Place legend in the open middle-left band between Untiled (y <= 161) and Tiled (y >= 236)
      leg_y = ly0 + 102.0
      out.append(
        f'<rect x="{lx0 + 12:.1f}" y="{leg_y:.1f}" width="298" height="64" rx="6" fill="#ffffff" fill-opacity="0.95" stroke="{GRID}"/>'
      )
      for k, (label, _, color, dash, _) in enumerate(series):
        yy = leg_y + 15.0 + k * 18.0
        dash_str = f' stroke-dasharray="{dash}"' if dash != "0" else ""
        out.append(
          f'<line x1="{lx0 + 22:.1f}" y1="{yy:.1f}" x2="{lx0 + 46:.1f}" y2="{yy:.1f}" stroke="{color}" stroke-width="3"{dash_str}/>'
        )
        out.append(
          f'<text x="{lx0 + 54:.1f}" y="{yy + 4.0:.1f}" font-family="{FONT}" font-size="12" fill="{TEXT}">{_esc(label)}</text>'
        )

      out.append(
        f'<text x="20" y="{h - 10}" font-family="{FONT}" font-size="11" fill="{SUBTLE}">'
        "Source: docs/assets/colab-a100-pairwise.json · NVIDIA A100-SXM4-40GB, GPU-resident float32</text>"
      )
      out.append("</svg>")
      outputs.append(("bench-scaling-1nn-a100.svg", "\n".join(out) + "\n"))

  return outputs


def _fmt_s(v: float) -> str:
  if v >= 10.0:
    return f"{v:.1f} s"
  if v >= 0.05:
    return f"{v:.2f} s"
  return f"{v:.3f} s"


def _make_compile_bar_svg(
  *,
  title: str,
  subtitle: str,
  rows: list[tuple[str, float, str, bool]],
  vmax: float,
  ticks: tuple[int | float, ...],
  footer: str,
) -> str:
  """Render one 680px single-panel horizontal bar chart for cold compile times (seconds)."""
  rows = sorted(rows, key=lambda r: r[1])
  w = CARD_W
  row_h = 36.0
  header_h = 64.0
  footer_h = 64.0
  plot_h = len(rows) * row_h
  h = int(header_h + plot_h + footer_h)

  max_lbl = max((len(r[0]) for r in rows), default=20)
  lbl_w = max(190.0, min(230.0, max_lbl * 7.8 + 18.0))
  val_w = 78.0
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
      f'font-size="12" fill="{SUBTLE}">{t:g}</text>'
    )
  out.append(
    f'<text x="{px0 + pw / 2:.1f}" y="{py0 + plot_h + 36:.1f}" text-anchor="middle" font-family="{FONT}" '
    f'font-size="12" fill="{SUBTLE}">Cold first-call compile time (seconds, lower is better)</text>'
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
      f'font-size="13" font-weight="{weight}" fill="{lfill}">{_esc(label)}</text>'
    )
    bw = max(3.5, min(pw, (val / vmax) * pw))
    bh = 20.0
    out.append(
      f'<rect x="{px0:.1f}" y="{cy - bh / 2:.1f}" width="{bw:.1f}" height="{bh:.1f}" '
      f'rx="3.5" fill="{color}" fill-opacity="0.88"/>'
    )
    out.append(
      f'<text x="{px0 + pw + 10:.1f}" y="{cy + 4.8:.1f}" font-family="{MONO}" '
      f'font-size="12.5" font-weight="{weight}" fill="{lfill}">{_esc(_fmt_s(val))}</text>'
    )

  out.append(f'<text x="20" y="{h - 10}" font-family="{FONT}" font-size="11" fill="{SUBTLE}">{_esc(footer)}</text>')
  out.append("</svg>")
  return "\n".join(out) + "\n"


def _make_grouped_compile_svg(
  *,
  title: str,
  subtitle: str,
  legend: list[tuple[str, str]],
  groups: list[tuple[str, list[tuple[str, float, str, bool, str]]]],
  vmax: float,
  ticks: tuple[int | float, ...],
  footer: str,
) -> str:
  """Render one 680px single-panel grouped horizontal bar chart of cold compile times (seconds).

  Each group is ``(workload_label, [(series_name, seconds, color, is_pk, suffix_note), ...])``.
  """
  w = CARD_W
  bar_h = 13.0
  bar_gap = 4.0
  group_pad = 12.0
  header_h = 84.0
  footer_h = 64.0

  group_heights = [len(bars) * bar_h + max(0, len(bars) - 1) * bar_gap + group_pad for _, bars in groups]
  plot_h = sum(group_heights)
  h = int(header_h + plot_h + footer_h)

  max_lbl = max((len(g[0]) for g in groups), default=18)
  lbl_w = max(168.0, min(204.0, max_lbl * 7.6 + 18.0))
  px0 = 18.0 + lbl_w
  pw = w - 20.0 - px0
  py0 = header_h

  out = [
    f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img" '
    f'aria-label="{_esc(title)}">',
    f'<rect x="0.5" y="0.5" width="{w - 1}" height="{h - 1}" rx="10" fill="{BG}" stroke="{CARD_BORDER}"/>',
    f'<text x="20" y="28" font-family="{FONT}" font-size="16" font-weight="700" fill="{TEXT}">{_esc(title)}</text>',
    f'<text x="20" y="48" font-family="{FONT}" font-size="12.5" fill="{MUTED}">{_esc(subtitle)}</text>',
  ]

  lx = 20.0
  for color, lbl in legend:
    out.append(f'<rect x="{lx:.1f}" y="59" width="12" height="12" rx="2.5" fill="{color}"/>')
    out.append(
      f'<text x="{lx + 17:.1f}" y="69.5" font-family="{FONT}" font-size="12" '
      f'font-weight="{"600" if color == PAR_MAIN else "500"}" fill="{PAR_ALT if color == PAR_MAIN else TEXT}">{_esc(lbl)}</text>'
    )
    lx += len(lbl) * 6.9 + 34.0

  out.append(
    f'<rect x="{px0:.1f}" y="{py0:.1f}" width="{pw:.1f}" height="{plot_h:.1f}" rx="5" fill="#fafbfc" stroke="{GRID}"/>'
  )

  for t in ticks:
    tx = px0 + (t / vmax) * pw
    out.append(f'<line x1="{tx:.1f}" y1="{py0:.1f}" x2="{tx:.1f}" y2="{py0 + plot_h:.1f}" stroke="{GRID}"/>')
    out.append(
      f'<text x="{tx:.1f}" y="{py0 + plot_h + 18:.1f}" text-anchor="middle" font-family="{MONO}" '
      f'font-size="12" fill="{SUBTLE}">{t:g}</text>'
    )
  out.append(
    f'<text x="{px0 + pw / 2:.1f}" y="{py0 + plot_h + 36:.1f}" text-anchor="middle" font-family="{FONT}" '
    f'font-size="12" fill="{SUBTLE}">Cold first-call compile time (seconds, lower is better)</text>'
  )

  y_cur = py0
  for gi, (g_label, bars) in enumerate(groups):
    gh = group_heights[gi]
    if gi > 0:
      out.append(f'<line x1="{px0:.1f}" y1="{y_cur:.1f}" x2="{px0 + pw:.1f}" y2="{y_cur:.1f}" stroke="{GRID}"/>')
    g_cy = y_cur + gh / 2.0
    out.append(
      f'<text x="{px0 - 10:.1f}" y="{g_cy + 4.5:.1f}" text-anchor="end" font-family="{FONT}" '
      f'font-size="13" font-weight="600" fill="{TEXT}">{_esc(g_label)}</text>'
    )
    by = y_cur + group_pad / 2.0
    for _sname, val, color, is_pk, note in bars:
      bw = max(3.0, min(pw - 64.0, (val / vmax) * pw))
      out.append(
        f'<rect x="{px0:.1f}" y="{by:.1f}" width="{bw:.1f}" height="{bar_h:.1f}" '
        f'rx="3" fill="{color}" fill-opacity="{"0.92" if is_pk else "0.82"}"/>'
      )
      vtxt = _fmt_s(val) + (f" {note}" if note else "")
      out.append(
        f'<text x="{px0 + bw + 6:.1f}" y="{by + bar_h - 2.2:.1f}" font-family="{MONO}" '
        f'font-size="11.2" font-weight="{"700" if is_pk else "500"}" fill="{PAR_ALT if is_pk else MUTED}">{_esc(vtxt)}</text>'
      )
      by += bar_h + bar_gap
    y_cur += gh

  out.append(f'<text x="20" y="{h - 10}" font-family="{FONT}" font-size="11" fill="{SUBTLE}">{_esc(footer)}</text>')
  out.append("</svg>")
  return "\n".join(out) + "\n"


def _make_compile_time_svgs(assets_dir: Path) -> list[tuple[str, str]]:
  """Generate standalone single-panel cold compile-time comparison figures."""
  outputs: list[tuple[str, str]] = []

  # 1 & 2. A100 nanoGPT small & medium cold compile times
  ng_path = assets_dir / "colab-a100-nanogpt.json"
  if ng_path.exists():
    cfgs = json.loads(ng_path.read_text())["configs"]
    ng_footer = "Source: docs/assets/colab-a100-nanogpt.json · NVIDIA A100-SXM4-40GB, cold cache"
    ng_spec = [
      ("parakeet_batched_tf32", "Parakeet (NumPy functional, TF32)", PAR_MAIN, True),
      ("parakeet_nn_module_tf32", "Parakeet (par.nn.Module, TF32)", PAR_ALT, True),
      ("parakeet_batched_fp32", "Parakeet (NumPy functional, FP32)", PAR_ALT, True),
      ("parakeet_nn_module_fp32", "Parakeet (par.nn.Module, FP32)", PAR_ALT, True),
      ("torch_eager_fp32", "PyTorch (eager, FP32)", BASE_SLATE, False),
      ("torch_compile_tf32", "torch.compile (TF32)", BASE_BLUE, False),
      ("torch_sdpa_compile_tf32", "torch.compile (SDPA, TF32)", BASE_BLUE, False),
      ("torch_compile_fp32", "torch.compile (FP32)", BASE_BLUE, False),
      ("jax_jit_tf32", "JAX (jit, TF32)", BASE_PURPLE, False),
      ("jax_jit_fp32", "JAX (jit, FP32)", BASE_PURPLE, False),
    ]
    if "small_B16_T64_C128_L2" in cfgs:
      cd = cfgs["small_B16_T64_C128_L2"]
      rows = [
        (lbl, float(cd[k]["compile_s"]), col, pk)
        for k, lbl, col, pk in ng_spec
        if k in cd and cd[k].get("compile_s") is not None
      ]
      outputs.append(
        (
          "bench-compile-nanogpt-small-a100.svg",
          _make_compile_bar_svg(
            title="Cold Compile Time on A100 — Small nanoGPT (16 × 64 × 128 × 2L)",
            subtitle="First-call compilation (forward + backward + Adam): Parakeet vs. torch.compile & JAX jit.",
            rows=rows,
            vmax=68.0,
            ticks=(0, 10, 20, 30, 40, 50, 60),
            footer=ng_footer,
          ),
        )
      )
    if "med_B32_T128_C256_L4" in cfgs:
      cd = cfgs["med_B32_T128_C256_L4"]
      rows = [
        (lbl, float(cd[k]["compile_s"]), col, pk)
        for k, lbl, col, pk in ng_spec
        if k in cd and cd[k].get("compile_s") is not None
      ]
      outputs.append(
        (
          "bench-compile-nanogpt-med-a100.svg",
          _make_compile_bar_svg(
            title="Cold Compile Time on A100 — Medium nanoGPT (32 × 128 × 256 × 4L)",
            subtitle="XLA Triton autotuning takes 31–80 s vs. 14–19 s (torch.compile) and 20–27 s (Parakeet).",
            rows=rows,
            vmax=85.0,
            ticks=(0, 20, 40, 60, 80),
            footer=ng_footer,
          ),
        )
      )

  # 3. 32-core CPU scientific suite cold compile times (Parakeet vs. Numba)
  sci_path = assets_dir / "modal-cpu32-scientific.json"
  if sci_path.exists():
    sd = json.loads(sci_path.read_text())
    ws = sd.get("workloads", {})
    sci_map = [
      ("Black-Scholes (2M)", "black_scholes_2m", "Parakeet (NumPy)", "Numba (parallel)"),
      ("Mandelbrot (1024²)", "mandelbrot_1024", "Parakeet (comprehension)", "Numba (parallel)"),
      ("Direct N-body (4,096)", "nbody_4096", "Parakeet (par operators)", "Numba (parallel)"),
      ("2D Jacobi (1024²)", "jacobi_2d_1024", "Parakeet (par operators)", "Numba (parallel)"),
      ("EMA scan (10M)", "ema_scan_10m", "Parakeet (parallel scan)", "Numba (1T)"),
      ("K-means (200K × 32)", "kmeans_200k", "Parakeet (NumPy)", "Numba (parallel)"),
    ]
    groups = []
    for label, wkey, parakeet_arm, nb_arm in sci_map:
      arms = ws.get(wkey, {}).get("arms", {})
      parakeet_s = arms.get(parakeet_arm, {}).get("first_call_s")
      nb_s = arms.get(nb_arm, {}).get("first_call_s")
      if parakeet_s is not None and nb_s is not None:
        groups.append(
          (
            label,
            [
              ("Parakeet", float(parakeet_s), PAR_MAIN, True, ""),
              ("Numba", float(nb_s), BASE_BLUE, False, ""),
            ],
          )
        )
    if groups:
      outputs.append(
        (
          "bench-compile-cpu32-scientific.svg",
          _make_grouped_compile_svg(
            title="Cold Compile Time — 32-Core CPU Scientific Suite (Parakeet vs. Numba)",
            subtitle="Isolated cold cache per stage; fastest Parakeet style vs. parallel Numba (1T on EMA).",
            legend=[(PAR_MAIN, "Parakeet (fastest style)"), (BASE_BLUE, "Numba (@njit)")],
            groups=groups,
            vmax=4.3,
            ticks=(0, 1, 2, 3, 4),
            footer="Source: docs/assets/modal-cpu32-scientific.json · 32-core x86_64 Linux, fresh PARAKEET_CACHE_DIR",
          ),
        )
      )

  # 4. 32-core CPU bioinformatics suite cold compile times (Parakeet vs. Numba)
  bio_path = assets_dir / "modal-cpu32-bio.json"
  if bio_path.exists():
    bd = json.loads(bio_path.read_text())
    ws = bd.get("workloads", {})
    bio_map = [
      ("Myers edit distance", "edit_distance_1000x256", "Parakeet (Myers, multicore)", "Numba (parallel)"),
      ("Gotoh alignment", "gotoh_align_200x128", "Parakeet (traceback, multicore)", "Numba (parallel)"),
      ("Tanimoto 1-NN", "tanimoto_256x8192", "Parakeet (tiled, multicore)", "Numba (parallel)"),
      ("BAM pileup (2M)", "bam_pileup_2m", "Parakeet (scatter, multicore)", "Numba (parallel)"),
    ]
    groups = []
    for label, wkey, parakeet_arm, nb_arm in bio_map:
      arms = ws.get(wkey, {}).get("arms", {})
      parakeet_s = arms.get(parakeet_arm, {}).get("first_call_s")
      nb_s = arms.get(nb_arm, {}).get("first_call_s")
      if parakeet_s is not None and nb_s is not None:
        groups.append(
          (
            label,
            [
              ("Parakeet", float(parakeet_s), PAR_MAIN, True, ""),
              ("Numba", float(nb_s), BASE_BLUE, False, ""),
            ],
          )
        )
    if groups:
      outputs.append(
        (
          "bench-compile-cpu32-bio.svg",
          _make_grouped_compile_svg(
            title="Cold Compile Time — 32-Core CPU Bioinformatics (Parakeet vs. Numba)",
            subtitle="Parakeet compiles 2.3–11.4× faster than parallel Numba across bio kernels (cold cache).",
            legend=[(PAR_MAIN, "Parakeet (multicore)"), (BASE_BLUE, "Numba (parallel)")],
            groups=groups,
            vmax=5.4,
            ticks=(0, 1, 2, 3, 4, 5),
            footer="Source: docs/assets/modal-cpu32-bio.json · 32-core x86_64 Linux (Kabsch 3×3 SVD: 4.62 s, no Numba arm)",
          ),
        )
      )

  # 5. 32-core CPU array kernels cold compile + shape polymorphism (Parakeet vs. Numba vs. PyKeOps)
  rel_path = assets_dir / "modal-cpu32-release.json"
  if rel_path.exists():
    rd = json.loads(rel_path.read_text())
    rm = _index_flat_rows(rd["rows"])
    arr_specs = [
      ("1-NN (256×1024×3)", "nn", "small", True),
      ("1-NN (1024×4096×32)", "nn", "large", True),
      ("RBF (256×1024×3)", "rbf", "small", True),
      ("RBF (1024×4096×32)", "rbf", "large", True),
      ("GBDT split (262K×256)", "split", "default", False),
    ]
    groups = []
    for label, task, size, has_keops in arr_specs:
      bars = []
      parakeet_r = rm.get((task, size, "pk-numpy"))
      nb_r = rm.get((task, size, "numba-parallel"))
      ko_r = rm.get((task, size, "keops")) if has_keops else None
      if parakeet_r and parakeet_r.get("first_call_s") is not None:
        v = float(parakeet_r["first_call_s"])
        bars.append(("Parakeet", v, PAR_MAIN, True, "(cache hit)" if v < 0.02 else ""))
      if nb_r and nb_r.get("first_call_s") is not None:
        bars.append(("Numba", float(nb_r["first_call_s"]), BASE_BLUE, False, ""))
      if ko_r and ko_r.get("first_call_s") is not None:
        bars.append(("PyKeOps", float(ko_r["first_call_s"]), BASE_PURPLE, False, ""))
      if bars:
        groups.append((label, bars))
    if groups:
      outputs.append(
        (
          "bench-compile-cpu32-array.svg",
          _make_grouped_compile_svg(
            title="Cold Compile & Shape Reuse — 32-Core CPU Array Kernels",
            subtitle="Parakeet compiles once per (rank, dtype) (2–5 ms on resize) vs. per-shape PyKeOps.",
            legend=[
              (PAR_MAIN, "Parakeet (NumPy)"),
              (BASE_BLUE, "Numba (fresh closure)"),
              (BASE_PURPLE, "PyKeOps (C++ per shape)"),
            ],
            groups=groups,
            vmax=6.9,
            ticks=(0, 1, 2, 3, 4, 5, 6),
            footer="Source: docs/assets/modal-cpu32-release.json · 32-core x86_64 Linux, first_call_s",
          ),
        )
      )

  return outputs


def _classify_arm_color(name: str) -> tuple[str, bool]:
  low = name.lower()
  if low.startswith("parakeet") or low.startswith("pk-"):
    return PAR_MAIN, True
  if "jax" in low:
    return BASE_PURPLE, False
  if any(
    k in low
    for k in ("triton", "rawkernel", "raw kernel", "numba-cuda", "numba cuda", "polars", "duckdb", "cudf", "catboost")
  ):
    return BASE_BLUE, False
  if any(k in low for k in ("eager", "numpy", "cupy", "scipy", "xarray")):
    return BASE_SLATE, False
  return BASE_BLUE, False


def _clean_suite_method_label(method: str) -> str:
  table = {
    "parakeet-numpy": "Parakeet (array expressions)",
    "parakeet-comp": "Parakeet (comprehension)",
    "parakeet-helpers": "Parakeet (nn helpers)",
    "parakeet-par": "Parakeet (parallel primitives)",
    "parakeet-dsl": "Parakeet (parallel primitives)",
    "parakeet-map": "Parakeet (mapped kernel)",
    "parakeet-loop": "Parakeet (for loop)",
    "pk-numpy": "Parakeet (array expressions)",
    "pk-comp": "Parakeet (comprehension)",
    "pk-helpers": "Parakeet (nn helpers)",
    "pk-par": "Parakeet (parallel primitives)",
    "pk-dsl": "Parakeet (parallel primitives)",
    "pk-map": "Parakeet (mapped kernel)",
    "pk-loop": "Parakeet (for loop)",
    "torch-compile-cdist": "torch.compile (cdist)",
    "torch-compile-broadcast": "torch.compile (broadcast)",
    "torch-compile-blocked": "torch.compile (blocked GEMM)",
    "torch-compile": "torch.compile",
    "torch-blocked-gemm": "PyTorch (blocked GEMM)",
    "torch-cdist": "PyTorch (cdist)",
    "torch-sdpa": "PyTorch SDPA",
    "torch-compile-sdpa": "torch.compile (SDPA)",
    "torch-scatter": "PyTorch (scatter_add)",
    "torch-cross-entropy": "PyTorch (cross_entropy)",
    "jax-jit": "JAX jit",
    "jax-blocked-gemm": "JAX jit (blocked GEMM)",
    "jax-sdpa": "JAX jit (causal SDPA)",
    "jax-blocked-logsumexp": "JAX jit (blocked logsumexp)",
    "jax-segment-sum": "JAX jit (segment sum)",
    "jax": "JAX jit",
    "faiss-flat": "Faiss (IndexFlatL2)",
    "faiss": "Faiss (IndexFlatL2)",
    "keops": "PyKeOps",
    "cupy": "CuPy",
    "numpy": "NumPy",
    "numba": "Numba (serial)",
    "numba-par": "Numba (parallel)",
    "numba-parallel": "Numba (parallel)",
    "scipy-cdist": "SciPy (cdist)",
    "scipy-tree": "SciPy (cKDTree)",
    "sklearn-brute": "scikit-learn (brute)",
    "polars": "Polars",
    "polars-gpu": "Polars (GPU)",
    "duckdb": "DuckDB",
    "cudf": "cuDF",
    "triton": "Triton",
    "catboost": "CatBoost",
  }
  return table.get(method, method)


def _extract_array_arms(stage: dict | None, task: str) -> list[tuple[str, list[float], str, bool]]:
  if not stage:
    return []
  arms: list[tuple[str, list[float], str, bool]] = []
  seen: set[str] = set()
  for r in stage.get("rows", []):
    if r.get("task") != task or "samples_ms" not in r:
      continue
    label = _clean_suite_method_label(r["method"])
    if label in seen:
      continue
    seen.add(label)
    color, is_pk = _classify_arm_color(label)
    arms.append((label, list(r["samples_ms"]), color, is_pk))
  arms.sort(key=lambda x: median(x[1]))
  return arms


def _extract_diverse_arms(stage: dict | None, workload_key: str) -> list[tuple[str, list[float], str, bool]]:
  if not stage:
    return []
  wl = stage.get("workloads", {}).get(workload_key)
  if not wl:
    return []
  arms: list[tuple[str, list[float], str, bool]] = []
  for name, info in wl.get("arms", {}).items():
    if "samples_ms" not in info:
      continue
    clean_name = (
      name.replace(" (CUDA)", "")
      .replace(" (CUDA ", " (")
      .replace("Parakeet (manual GEMV)", "Parakeet (closed-form grad)")
      .replace("Parakeet (online parfor, O(N) mem)", "Parakeet (online O(N) mem)")
    )
    color, is_pk = _classify_arm_color(clean_name)
    arms.append((clean_name, list(info["samples_ms"]), color, is_pk))
  arms.sort(key=lambda x: median(x[1]))
  return arms


def check_parakeet_variant_symmetry(
  gpu_arms: list[tuple[str, list[float], str, bool]],
  cpu_arms: list[tuple[str, list[float], str, bool]],
) -> tuple[set[str], set[str]]:
  """Return (only_on_gpu, only_on_cpu) Parakeet variant labels for a matched workload."""
  gpu_pk = {lbl for lbl, _, _, is_pk in gpu_arms if is_pk}
  cpu_pk = {lbl for lbl, _, _, is_pk in cpu_arms if is_pk}
  return (gpu_pk - cpu_pk, cpu_pk - gpu_pk)


def _extract_nanogpt_arms(
  ng_stage: dict | None,
  cfg_key: str,
  arm_spec: list[tuple[str, str, str, bool]],
) -> list[tuple[str, list[float], str, bool]]:
  if not ng_stage:
    return []
  cfg_d = ng_stage.get("configs", {}).get(cfg_key)
  if not cfg_d:
    return []
  arms: list[tuple[str, list[float], str, bool]] = []
  for lbl, key, col, is_pk in arm_spec:
    entry = cfg_d.get(key)
    if isinstance(entry, dict):
      samples = entry.get("samples_ms") or entry.get("times_ms")
      if samples:
        arms.append((lbl, [float(v) for v in samples], col, is_pk))
      elif entry.get("median_ms") is not None:
        arms.append((lbl, [float(entry["median_ms"])], col, is_pk))
  arms.sort(key=lambda x: median(x[1]))
  return arms


def _make_unified_suite_svgs(out_dir: Path) -> list[tuple[str, str]]:
  """Generate combined GPU + CPU dashed-separator charts from unified suite JSONs."""
  gpu_p = out_dir / "suite-a100.json"
  if not gpu_p.exists():
    gpu_p = out_dir / "colab-a100-suite.json"
  cpu_p = out_dir / "suite-cpu32.json"
  if not cpu_p.exists():
    cpu_p = out_dir / "colab-epyc24-suite.json"
  if not gpu_p.exists() and not cpu_p.exists():
    return []
  gpu_d = json.loads(gpu_p.read_text()) if gpu_p.exists() else {"stages": {}}
  cpu_d = json.loads(cpu_p.read_text()) if cpu_p.exists() else {"stages": {}}
  gpu_arr = gpu_d.get("stages", {}).get("array")
  cpu_arr = cpu_d.get("stages", {}).get("array")
  gpu_div = gpu_d.get("stages", {}).get("diverse")
  cpu_div = cpu_d.get("stages", {}).get("diverse")
  gpu_ng = gpu_d.get("stages", {}).get("nanogpt")
  cpu_ng = cpu_d.get("stages", {}).get("nanogpt")

  cpu_threads = int(cpu_d.get("threads", 32 if "cpu32" in cpu_p.name else 24))
  cpu_short = f"{cpu_threads}-core CPU" if "cpu32" in cpu_p.name else f"{cpu_threads}-core AMD EPYC"
  cpu_label = f"CPU · {cpu_short}"
  src_parts = [p.name for p in (gpu_p, cpu_p) if p.exists()]
  footer = f"Source: {' & '.join(src_parts)} · Matched shapes, dashed line separates GPU and CPU"
  out: list[tuple[str, str]] = []

  array_specs = [
    (
      "nn",
      "bench-suite-1nn-gpu-cpu.svg",
      "Exact 1-NN Search: GPU vs. CPU (24,576 × 98,304 × 32)",
      f"2.42 billion Euclidean pairs, float32. Same problem size on A100 GPU and {cpu_short}.",
    ),
    (
      "rbf",
      "bench-suite-rbf-gpu-cpu.svg",
      "Gaussian RBF Kernel Regression: GPU vs. CPU (24,576 × 98,304 × 32)",
      "Online softmax-weighted kernel regression (zero 9.6 GB pair matrix in Parakeet/KeOps).",
    ),
    (
      "causal",
      "bench-suite-causal-gpu-cpu.svg",
      "Causal Self-Attention: GPU vs. CPU (8 × 16 × 4,096 × 64)",
      "128 causal heads, float32. Online monoid tiling avoids 8.6 GB score matrix allocation.",
    ),
    (
      "split",
      "bench-suite-split-gpu-cpu.svg",
      "GBDT Histogram & Best Split: GPU vs. CPU (40,000,000 × 256 bins)",
      "Gradient/Hessian scatter-add histogram + prefix scan + argmax split gain, float32.",
    ),
    (
      "cce",
      "bench-suite-cce-gpu-cpu.svg",
      "Linear Cross-Entropy: GPU vs. CPU (16,384 × 512 × 65,536)",
      "65,536-class vocab (4.3 GB logits if materialized). Online log-sum-exp vs. GEMM + CE.",
    ),
  ]
  for task, fname, title, subtitle in array_specs:
    g_arms = _extract_array_arms(gpu_arr, task)
    c_arms = _extract_array_arms(cpu_arr, task)
    if g_arms or c_arms:
      out.append(
        (
          fname,
          _make_combined_gpu_cpu_dot_svg(
            title=title,
            subtitle=subtitle,
            footer=footer,
            gpu_arms=g_arms,
            cpu_arms=c_arms,
            cpu_label=cpu_label,
          ),
        )
      )

  diverse_specs = [
    (
      "bilateral_suite_gpu",
      "bilateral_suite",
      "bench-suite-bilateral-gpu-cpu.svg",
      "2D Bilateral Image Filter: GPU vs. CPU (6,144 × 6,144, 13×13)",
      f"Spatial + range Gaussian stencil, float32. Matched on A100 & {cpu_short}.",
    ),
    (
      "sinkhorn_suite_gpu",
      "sinkhorn_suite",
      "bench-suite-sinkhorn-gpu-cpu.svg",
      "Sinkhorn Optimal Transport: GPU vs. CPU (4,096 × 4,096, 60 iters)",
      f"Log-stabilized entropic OT (D=16, float32). Matched on A100 & {cpu_short}.",
    ),
    (
      "lorenz_suite_gpu",
      "lorenz_suite",
      "bench-suite-lorenz-gpu-cpu.svg",
      "Lorenz-63 RK4 Chaotic ODE: GPU vs. CPU (2,000,000 × 500 steps)",
      f"Fused 4th-order Runge-Kutta ensemble, float64. Matched on A100 & {cpu_short}.",
    ),
    (
      "logreg_suite_gpu",
      "logreg_suite",
      "bench-suite-logreg-gpu-cpu.svg",
      "L2 Logistic Regression: GPU vs. CPU (250,000 × 256, 50 GD steps)",
      f"End-to-end GD training via AD & closed-form grad, float64 ({cpu_short} & A100).",
    ),
  ]
  for g_key, c_key, fname, title, subtitle in diverse_specs:
    g_arms = _extract_diverse_arms(gpu_div, g_key)
    c_arms = _extract_diverse_arms(cpu_div, c_key)
    if g_arms or c_arms:
      out.append(
        (
          fname,
          _make_combined_gpu_cpu_dot_svg(
            title=title,
            subtitle=subtitle,
            footer=footer,
            gpu_arms=g_arms,
            cpu_arms=c_arms,
            cpu_label=cpu_label,
          ),
        )
      )

  if gpu_ng or cpu_ng:
    ng_gpu_spec = [
      ("torch.compile (SDPA, TF32)", "torch_sdpa_compile_tf32", BASE_BLUE, False),
      ("torch.compile (TF32)", "torch_compile_tf32", BASE_BLUE, False),
      ("JAX (jit, TF32)", "jax_jit_tf32", BASE_PURPLE, False),
      ("torch.compile (FP32)", "torch_compile_fp32", BASE_BLUE, False),
      ("JAX (jit, FP32)", "jax_jit_fp32", BASE_PURPLE, False),
      ("Parakeet (NumPy functional, TF32)", "parakeet_batched_tf32", PAR_MAIN, True),
      ("Parakeet (par.nn.Module, TF32)", "parakeet_nn_module_tf32", PAR_ALT, True),
      ("PyTorch (eager, FP32)", "torch_eager_fp32", BASE_SLATE, False),
      ("Parakeet (NumPy functional, FP32)", "parakeet_batched_fp32", PAR_LEGACY, True),
      ("Parakeet (par.nn.Module, FP32)", "parakeet_nn_module_fp32", PAR_ALT, True),
    ]
    ng_cpu_spec = [
      ("torch.compile (FP32)", "torch_compile_fp32", BASE_BLUE, False),
      ("JAX (jit, FP32)", "jax_jit_fp32", BASE_PURPLE, False),
      ("PyTorch (eager, FP32)", "torch_eager_fp32", BASE_SLATE, False),
      ("Parakeet (NumPy functional, FP32)", "parakeet_batched_fp32", PAR_MAIN, True),
      ("Parakeet (par.nn.Module, FP32)", "parakeet_nn_module_fp32", PAR_ALT, True),
    ]
    for cfg_key, fname, title, sub in [
      (
        "large_B32_T256_C384_L6",
        "bench-suite-nanogpt-large-a100.svg",
        "nanoGPT Large Training Step: GPU vs. CPU (32 × 256 × 384 × 6L)",
        f"Forward + reverse-mode AD + Adam (6 heads, zero cuBLAS/BLAS in Parakeet). A100 & {cpu_short}.",
      ),
      (
        "med_B32_T128_C256_L4",
        "bench-suite-nanogpt-med-a100.svg",
        "nanoGPT Medium Training Step: GPU vs. CPU (32 × 128 × 256 × 4L)",
        f"Forward + reverse-mode AD + Adam (4 heads, zero cuBLAS/BLAS in Parakeet). A100 & {cpu_short}.",
      ),
    ]:
      g_arms = _extract_nanogpt_arms(gpu_ng, cfg_key, ng_gpu_spec)
      c_arms = _extract_nanogpt_arms(cpu_ng, cfg_key, ng_cpu_spec)
      if g_arms and c_arms:
        out.append(
          (
            fname,
            _make_combined_gpu_cpu_dot_svg(
              title=title,
              subtitle=sub,
              footer=footer,
              gpu_arms=g_arms,
              cpu_arms=c_arms,
              cpu_label=cpu_label,
            ),
          )
        )
      elif g_arms:
        ng_footer = f"Source: docs/assets/{gpu_p.name} · NVIDIA A100, median of 15 warmed steps"
        vmin, vmax = _nice_log_bounds([v for _, ss, _, _ in g_arms for v in ss if v > 0])
        out.append(
          (
            fname,
            _make_single_dot_svg(
              title=title,
              subtitle=sub,
              footer=ng_footer,
              arms=g_arms,
              vmin=vmin,
              vmax=vmax,
              legacy_label="Parakeet (FP32)",
              slate_label="PyTorch eager",
            ),
          )
        )

  # Combined GPU + CPU charts for Section 12 (Scientific) & Section 13 (Bioinformatics)
  scibio_gpu_p = out_dir / "suite-a100-scibio.json"
  if scibio_gpu_p.exists():
    sb_gpu = json.loads(scibio_gpu_p.read_text())
    sci_gpu = sb_gpu.get("stages", {}).get("scientific")
    bio_gpu = sb_gpu.get("stages", {}).get("bio")
    sci_cpu_p = out_dir / "modal-cpu32-scientific.json"
    bio_cpu_p = out_dir / "modal-cpu32-bio.json"
    bio_epyc_p = out_dir / "colab-epyc24-bio.json"
    sci_cpu = json.loads(sci_cpu_p.read_text()) if sci_cpu_p.exists() else None
    bio_cpu = json.loads(bio_cpu_p.read_text()) if bio_cpu_p.exists() else None
    bio_epyc = json.loads(bio_epyc_p.read_text()) if bio_epyc_p.exists() else None

    sci_specs = [
      (
        "black_scholes_2m",
        "bench-sci-blackscholes-gpu-cpu.svg",
        "Black-Scholes Option Pricing: GPU vs. CPU (2,000,000 float64)",
        "Closed-form option pricing across NumPy, par.map, and comprehensions vs. PyTorch, JAX, and Numba.",
      ),
      (
        "mandelbrot_1024",
        "bench-sci-mandelbrot-gpu-cpu.svg",
        "Mandelbrot Set: GPU vs. CPU (1,024 × 1,024, 100 iters)",
        "2D escape-time iteration across par.allpairs and comprehensions vs. JAX and Numba.",
      ),
      (
        "nbody_4096",
        "bench-sci-nbody-gpu-cpu.svg",
        "Direct N-Body Force: GPU vs. CPU (4,096 bodies, 16.8M pairs)",
        "Pairwise gravitational force reduction vs. PyTorch, JAX, and Numba.",
      ),
      (
        "jacobi_2d_1024",
        "bench-sci-jacobi-gpu-cpu.svg",
        "2D 5-Point Jacobi Stencil: GPU vs. CPU (1,024 × 1,024, 20 steps)",
        "Iterative 5-point stencil vs. PyTorch, JAX, and Numba.",
      ),
      (
        "ema_scan_10m",
        "bench-sci-ema-gpu-cpu.svg",
        "Exponential Moving Average Scan: GPU vs. CPU (10,000,000 float32)",
        "Chunked parallel associative prefix scan vs. JAX associative_scan, SciPy lfilter, and Numba.",
      ),
      (
        "kmeans_200k",
        "bench-sci-kmeans-gpu-cpu.svg",
        "K-Means Lloyd Step: GPU vs. CPU (200,000 × 32, K = 64)",
        "Tiled assignment + centroid scatter-update vs. PyTorch, JAX, Numba, and scikit-learn.",
      ),
    ]
    for key, fname, title, sub in sci_specs:
      g_arms = _extract_diverse_arms(sci_gpu, key)
      c_arms = _extract_diverse_arms(sci_cpu, key)
      if g_arms and c_arms:
        out.append(
          (
            fname,
            _make_combined_gpu_cpu_dot_svg(
              title=title,
              subtitle=sub,
              footer="Source: suite-a100-scibio.json & modal-cpu32-scientific.json · Matched shapes, dashed line separates GPU and CPU",
              gpu_arms=g_arms,
              cpu_arms=c_arms,
              cpu_label="CPU · 32-core x86_64",
            ),
          )
        )

    bio_specs = [
      (
        "edit_distance_1000x256",
        "bench-bio-myers-gpu-cpu.svg",
        "Myers 64-Bit Edit Distance: GPU vs. CPU (1,000 × 256 bp)",
        "Exact bit-parallel Levenshtein distance vs. Numba, rapidfuzz, and edlib.",
        bio_cpu,
        "CPU · 32-core x86_64",
        "modal-cpu32-bio.json",
      ),
      (
        "tanimoto_256x8192",
        "bench-bio-tanimoto-gpu-cpu.svg",
        "2048-Bit Tanimoto 1-NN: GPU vs. CPU (256 × 8,192 compounds)",
        "Bit-packed popcount Tanimoto 1-NN vs. PyTorch GPU, Numba, RDKit, and SciPy.",
        bio_cpu,
        "CPU · 32-core x86_64",
        "modal-cpu32-bio.json",
      ),
      (
        "kabsch_rmsd_2000x128",
        "bench-bio-kabsch-gpu-cpu.svg",
        "Batched Kabsch 3D Protein RMSD: GPU vs. CPU (2,000 × 128 CA)",
        "Closed-form 3×3 superposition RMSD vs. PyTorch SVD, Biotite, and NumPy.",
        bio_cpu,
        "CPU · 32-core x86_64",
        "modal-cpu32-bio.json",
      ),
      (
        "bam_pileup_2m",
        "bench-bio-pileup-gpu-cpu.svg",
        "6-Channel BAM Pileup: GPU vs. CPU (2,000,000 alignments)",
        "Single-pass 6-channel atomic scatter pileup vs. PyTorch scatter_add, Numba, and NumPy.",
        bio_cpu,
        "CPU · 32-core x86_64",
        "modal-cpu32-bio.json",
      ),
      (
        "ramachandran_500x256",
        "bench-bio-ramachandran-gpu-cpu.svg",
        "Backbone Ramachandran Dihedrals: GPU vs. CPU (500 × 256 residues)",
        "Phi/psi backbone dihedral angles vs. PyTorch, JAX, Numba, and NumPy.",
        bio_epyc,
        "CPU · 24-core AMD EPYC",
        "colab-epyc24-bio.json",
      ),
      (
        "contact_map_4096",
        "bench-bio-contact-gpu-cpu.svg",
        "Protein C-alpha Contact Map: GPU vs. CPU (4,096 atoms, d < 8 Å)",
        "Pairwise contact map vs. PyTorch cdist, Numba, SciPy cKDTree, and Biotite.",
        bio_epyc,
        "CPU · 24-core AMD EPYC",
        "colab-epyc24-bio.json",
      ),
    ]
    for key, fname, title, sub, cpu_src, c_lbl, c_name in bio_specs:
      g_arms = _extract_diverse_arms(bio_gpu, key)
      c_arms = _extract_diverse_arms(cpu_src, key)
      if g_arms and c_arms:
        out.append(
          (
            fname,
            _make_combined_gpu_cpu_dot_svg(
              title=title,
              subtitle=sub,
              footer=f"Source: suite-a100-scibio.json & {c_name} · Matched shapes, dashed line separates GPU and CPU",
              gpu_arms=g_arms,
              cpu_arms=c_arms,
              cpu_label=c_lbl,
            ),
          )
        )
  return out


def _make_isovar_svg(out_dir: Path) -> list[tuple[str, str]]:
  p = out_dir / "modal-cpu32-isovar.json"
  if not p.exists():
    return []
  data = json.loads(p.read_text())
  wl = data.get("workloads", {}).get("isovar_assembly")
  if not wl:
    return []
  arms = []
  for name, st in wl.get("arms", {}).items():
    if not st.get("samples_ms"):
      continue
    is_pk = name.startswith("Parakeet")
    if is_pk and "1T" in name:
      col = PAR_LEGACY
    elif is_pk:
      col = PAR_MAIN
    elif "isovar" in name.lower():
      col = BASE_PURPLE
    elif "Python" in name:
      col = BASE_SLATE
    else:
      col = BASE_BLUE
    arms.append((name, list(st["samples_ms"]), col, is_pk))
  if not arms:
    return []
  arms.sort(key=lambda item: median(item[1]))
  vals = [v for _, ss, _, _ in arms for v in ss if v > 0]
  vmin, vmax = _nice_log_bounds(vals)
  loci = data.get("loci", 2000)
  total_reads = data.get("total_reads", 100000)
  threads = data.get("threads", 32)
  reps = data.get("repeats", 11)
  return [
    (
      "bench-bio-isovar-cpu32.svg",
      _make_single_dot_svg(
        title=f"Isovar RNA-seq Assembly & Translation ({loci:,} loci, {total_reads:,} reads)",
        subtitle=f"Read partitioning + overlap consensus + codon translation ({threads}-core CPU).",
        footer=f"Source: docs/assets/modal-cpu32-isovar.json · {threads}-core x86_64 CPU, n={reps}",
        arms=arms,
        vmin=vmin,
        vmax=vmax,
        legacy_label="Parakeet (1T)",
        slate_label="Pure Python",
      ),
    )
  ]


def generate_all(
  data_path: Path = DEFAULT_DATA,
  nanogpt_path: Path = DEFAULT_NANOGPT_DATA,
  bio_path: Path = DEFAULT_BIO_DATA,
  out_dir: Path = DEFAULT_OUT,
) -> list[Path]:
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

  for fname, content in _make_cpu_suite_svgs(
    out_dir,
    prefix="modal-cpu32",
    suffix="cpu32",
    host_label="32-Core x86_64 CPU",
    threads_tag="32T",
  ):
    outputs.append((out_dir / fname, content))
  for fname, content in _make_cpu_suite_svgs(
    out_dir,
    prefix="colab-epyc24",
    suffix="epyc24",
    host_label="24-Core AMD EPYC",
    threads_tag="24T",
  ):
    outputs.append((out_dir / fname, content))
  for fname, content in _make_a100_compiler_svgs(out_dir):
    outputs.append((out_dir / fname, content))
  for fname, content in _make_a100_suite_svgs(out_dir):
    outputs.append((out_dir / fname, content))
  for fname, content in _make_compile_time_svgs(out_dir):
    outputs.append((out_dir / fname, content))
  for fname, content in _make_pandas_suite_svgs(out_dir):
    outputs.append((out_dir / fname, content))
  for fname, content in _make_diverse_suite_svgs(out_dir):
    outputs.append((out_dir / fname, content))
  for fname, content in _make_pareto_suite_svgs(out_dir):
    outputs.append((out_dir / fname, content))
  for fname, content in _make_unified_suite_svgs(out_dir):
    outputs.append((out_dir / fname, content))
  for fname, content in _make_isovar_svg(out_dir):
    outputs.append((out_dir / fname, content))

  written: list[Path] = []
  for path, content in outputs:
    path.write_text(content, encoding="utf-8")
    written.append(path)
  return written


if __name__ == "__main__":
  import sys

  sys.path.insert(0, str(ROOT))
  from tools.render_release_benchmarks import main

  main()
