"""Verify API & IR reference completeness and internal cross-link integrity."""

from __future__ import annotations

import inspect
import pathlib
import re

import parakeet.ssa.ir as ssa_ir
import parakeet.syntax.ir as syntax_ir

DOCS = pathlib.Path(__file__).resolve().parents[1] / "docs"
_DIRECTIVE_RE = re.compile(r"^:::\s+([\w.]+)", re.M)
_MEMBERS_RE = re.compile(r"members:\s*\[([^\]]+)\]")
_YAML_MEMBER_RE = re.compile(r"^\s+-\s+(\w+)\s*$", re.M)
_EXPLICIT_ANCHOR_RE = re.compile(r"\{#([\w.-]+)\}")
_REF_LINK_RE = re.compile(r"\]\((?:\.\./)?(api\.md|ir-reference\.md)#([^)\s]+)\)")


def _documented_anchors(md_path: pathlib.Path) -> set[str]:
  text = md_path.read_text(encoding="utf-8")
  anchors: set[str] = set(_EXPLICIT_ANCHOR_RE.findall(text))
  lines = text.splitlines()
  for i, line in enumerate(lines):
    m = _DIRECTIVE_RE.match(line)
    if not m:
      continue
    sym = m.group(1)
    anchors.add(sym)
    # Collect explicit member lists under `options:`
    j = i + 1
    while j < len(lines) and (lines[j].startswith(" ") or lines[j] == ""):
      mm = _MEMBERS_RE.search(lines[j])
      if mm:
        for name in mm.group(1).split(","):
          name = name.strip()
          if name:
            anchors.add(f"{sym}.{name}")
      ym = _YAML_MEMBER_RE.match(lines[j])
      if ym:
        anchors.add(f"{sym}.{ym.group(1)}")
      j += 1
  return anchors


def test_ir_reference_covers_all_syntax_and_ssa_ir_nodes():
  """Every concrete node class in parakeet.syntax.ir and parakeet.ssa.ir must
  appear in docs/ir-reference.md."""
  anchors = _documented_anchors(DOCS / "ir-reference.md")
  syntax_classes = {
    f"parakeet.syntax.ir.{name}"
    for name, obj in inspect.getmembers(syntax_ir, inspect.isclass)
    if obj.__module__ == syntax_ir.__name__ and not name.startswith("_")
  }
  ssa_classes = {
    f"parakeet.ssa.ir.{name}"
    for name, obj in inspect.getmembers(ssa_ir, inspect.isclass)
    if obj.__module__ == ssa_ir.__name__ and not name.startswith("_") and name != "SSALegacyStmt" and name != "SSAStmt"
  }
  missing_syntax = sorted(syntax_classes - anchors)
  missing_ssa = sorted(ssa_classes - anchors)
  assert not missing_syntax, f"Undocumented parakeet.syntax.ir classes: {missing_syntax}"
  assert not missing_ssa, f"Undocumented parakeet.ssa.ir classes: {missing_ssa}"


def test_api_reference_covers_core_operators_and_execution_engine():
  """Every core data-parallel operator, AD primitive, and ExecutionEngine symbol
  must appear in docs/api.md."""
  anchors = _documented_anchors(DOCS / "api.md")
  required = {
    "parakeet.jit",
    "parakeet.grad",
    "parakeet.value_and_grad",
    "parakeet.jvp",
    "parakeet.vjp",
    "parakeet.hvp",
    "parakeet.map",
    "parakeet.imap",
    "parakeet.reduce",
    "parakeet.ireduce",
    "parakeet.fold",
    "parakeet.scan",
    "parakeet.wavefront",
    "parakeet.filter",
    "parakeet.flatmap",
    "parakeet.scatter_add",
    "parakeet.scatter_reduce",
    "parakeet.parfor",
    "parakeet.runtime.ExecutionEngine",
    "parakeet.runtime.ExecutionPlan",
    "parakeet.runtime.ExecutionMode",
    "parakeet.runtime.PressureStep",
    "parakeet.runtime.get_execution_engine",
    "parakeet.backends.vendor_libs.VendorLibRegistry",
    "parakeet.backends.cuda_overlap.TwoStreamChunkPipeline",
    "parakeet.RaggedArray",
    "parakeet.CompressedMatrix",
    "parakeet.AlignmentBatch",
  }
  missing = sorted(required - anchors)
  assert not missing, f"Missing required entries in docs/api.md: {missing}"


def test_api_reference_covers_all_exported_functions():
  """Every exported function / top-level jit callable in parakeet.__all__ must
  appear in docs/api.md (either directly as `parakeet.<name>` or as a listed
  member on a documented submodule such as `parakeet.arrow.<name>`)."""
  import parakeet

  anchors = _documented_anchors(DOCS / "api.md")
  short_names = {a.rsplit(".", 1)[-1] for a in anchors}
  missing: list[str] = []
  for name in parakeet.__all__:
    obj = getattr(parakeet, name, None)
    if inspect.isfunction(obj) or isinstance(obj, parakeet.jit):
      if f"parakeet.{name}" not in anchors and name not in short_names:
        missing.append(name)
  assert not missing, f"Exported functions missing from docs/api.md: {sorted(missing)}"


def test_all_api_and_ir_crosslinks_resolve():
  """Every markdown cross-link into api.md or ir-reference.md must point to a
  real documented symbol or heading anchor."""
  api_anchors = _documented_anchors(DOCS / "api.md")
  ir_anchors = _documented_anchors(DOCS / "ir-reference.md")
  table = {"api.md": api_anchors, "ir-reference.md": ir_anchors}
  broken: list[tuple[str, str, str]] = []
  for md in sorted(DOCS.rglob("*.md")):
    text = md.read_text(encoding="utf-8")
    for target_file, frag in _REF_LINK_RE.findall(text):
      if frag not in table[target_file]:
        broken.append((str(md.relative_to(DOCS)), target_file, frag))
  assert not broken, f"Broken reference cross-links: {broken}"
