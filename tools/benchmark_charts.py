"""SVG drawing and labeling shared by the current report and historical charts."""

from __future__ import annotations

import hashlib
import html
import math
import re
from statistics import median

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
