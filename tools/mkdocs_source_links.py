"""MkDocs hook: attach clickable GitHub source links to every API & IR reference heading."""

from __future__ import annotations

import ast
import importlib
import inspect
import os
import pathlib
import re
import runpy
import subprocess
import sys

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
BLOB_BASE = "https://github.com/iskandr/parakeet/blob/master"

_AST_CACHE: dict[str, dict[str, int]] = {}


def on_config(config):
  """Show the version from this checkout in the header of every guide and reference."""
  version = runpy.run_path(str(REPO_ROOT / "parakeet" / "_version.py"))["__version__"]
  config["site_name"] = f"Parakeet v{version}"
  return config


def on_pre_build(config):
  """Use the same read-only release check locally, in CI and during deployment."""
  subprocess.run([sys.executable, "-m", "tools.render_release_benchmarks", "--check"], cwd=REPO_ROOT, check=True)


def _module_assign_lines(src_file: str) -> dict[str, int]:
  hit = _AST_CACHE.get(src_file)
  if hit is not None:
    return hit
  mapping: dict[str, int] = {}
  try:
    tree = ast.parse(pathlib.Path(src_file).read_text(encoding="utf-8"), filename=src_file)
    for node in tree.body:
      if isinstance(node, ast.Assign):
        for tgt in node.targets:
          if isinstance(tgt, ast.Name):
            mapping.setdefault(tgt.id, node.lineno)
      elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
        mapping.setdefault(node.target.id, node.lineno)
      elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        mapping.setdefault(node.name, node.lineno)
  except Exception:
    pass
  _AST_CACHE[src_file] = mapping
  return mapping


def _find_attr_in_class_ast(cls_obj: type, attr: str) -> tuple[str, int] | None:
  try:
    src = inspect.getsourcefile(cls_obj)
    if not src:
      return None
    tree = ast.parse(pathlib.Path(src).read_text(encoding="utf-8"), filename=src)
    for node in ast.walk(tree):
      if isinstance(node, ast.ClassDef) and node.name == cls_obj.__name__:
        for item in node.body:
          if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) and item.name == attr:
            return src, item.lineno
          if isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name) and item.target.id == attr:
            return src, item.lineno
          if isinstance(item, ast.Assign):
            for tgt in item.targets:
              if isinstance(tgt, ast.Name) and tgt.id == attr:
                return src, item.lineno
  except Exception:
    return None
  return None


def _resolve_symbol_location(ident: str) -> tuple[str, int | None] | None:
  """Return ``(repo_relative_path, line_or_None)`` for a dotted ``parakeet.*`` symbol."""
  if ident == "parakeet.openmp_available":
    return "parakeet/__init__.py", _module_assign_lines(str(REPO_ROOT / "parakeet" / "__init__.py")).get(
      "__getattr__", 259
    )

  parts = ident.split(".")
  mod = None
  mod_len = 0
  for k in range(len(parts), 0, -1):
    try:
      mod = importlib.import_module(".".join(parts[:k]))
      mod_len = k
      break
    except Exception:
      continue
  if mod is None:
    return None

  attrs = parts[mod_len:]
  parent = mod
  obj = mod
  for a in attrs:
    parent = obj
    try:
      obj = getattr(obj, a)
    except Exception:
      # Try class AST lookup for dataclass fields / uninstantiated attributes
      if isinstance(parent, type):
        found = _find_attr_in_class_ast(parent, a)
        if found is not None:
          return _to_rel(found[0]), found[1]
      return None

  # Module itself
  if inspect.ismodule(obj):
    f = inspect.getsourcefile(obj)
    return (_to_rel(f), None) if f else None

  attr_name = attrs[-1] if attrs else ""

  # Unwrap Parakeet runtime wrappers (jit, LibFunction, property, UFunc)
  if isinstance(obj, property) and obj.fget is not None:
    obj = obj.fget
  elif hasattr(obj, "fn") and inspect.isfunction(obj.fn):
    obj = obj.fn
  elif hasattr(obj, "impl") and inspect.isfunction(obj.impl):
    impl_fn = obj.impl
    if impl_fn.__name__ == "<lambda>":
      f = inspect.getsourcefile(impl_fn)
      if f:
        ln = _module_assign_lines(f).get(attr_name)
        return _to_rel(f), ln
    else:
      obj = impl_fn

  # Direct function / class / method inspection
  if inspect.isclass(obj) or inspect.isfunction(obj) or inspect.ismethod(obj):
    try:
      target_obj = inspect.unwrap(obj) if inspect.isfunction(obj) or inspect.ismethod(obj) else obj
      src = inspect.getsourcefile(target_obj)
      if src:
        _, ln = inspect.getsourcelines(target_obj)
        rel = _to_rel(src)
        if rel:
          return rel, ln
    except Exception:
      pass

  # UFunc / module-level alias / type union: search parent module or prims.py AST
  if type(obj).__name__ == "UFunc":
    prims_file = str(REPO_ROOT / "parakeet" / "prims.py")
    ln = _module_assign_lines(prims_file).get(attr_name)
    return "parakeet/prims.py", ln

  if inspect.ismodule(parent):
    f = inspect.getsourcefile(parent)
    if f:
      ln = _module_assign_lines(f).get(attr_name)
      if ln is not None:
        return _to_rel(f), ln
  elif isinstance(parent, type):
    found = _find_attr_in_class_ast(parent, attr_name)
    if found is not None:
      return _to_rel(found[0]), found[1]

  # Fallback: check parakeet/__init__.py for top-level re-exports
  init_file = str(REPO_ROOT / "parakeet" / "__init__.py")
  ln = _module_assign_lines(init_file).get(attr_name)
  if ln is not None:
    return "parakeet/__init__.py", ln
  return None


def _to_rel(path: str | None) -> str | None:
  if not path:
    return None
  try:
    rel = os.path.relpath(os.path.realpath(path), os.path.realpath(str(REPO_ROOT)))
  except ValueError:
    return None
  if rel.startswith(".."):
    return None
  return rel.replace(os.sep, "/")


_HEADING_RE = re.compile(
  r'(<h([2-6])\s+id="(parakeet(?:\.[A-Za-z0-9_]+)*)"[^>]*>)(.*?)(<a\s+class="headerlink"|<a\s+href="#[^"]+"\s+class="headerlink")',
  re.S,
)


def on_page_content(html: str, page, config, files) -> str:
  if page.file.src_path not in ("api.md", "ir-reference.md"):
    return html

  def _inject(match: re.Match[str]) -> str:
    open_tag, _lvl, ident, inner, permalink = match.groups()
    if "doc-source-link" in inner:
      return match.group(0)
    loc = _resolve_symbol_location(ident)
    if loc is None or not loc[0]:
      return match.group(0)
    rel, lineno = loc
    url = f"{BLOB_BASE}/{rel}#L{lineno}" if lineno else f"{BLOB_BASE}/{rel}"
    label = f"{rel}#L{lineno}" if lineno else rel
    badge = (
      f' <a class="doc-source-link" href="{url}" '
      f'title="View source on GitHub: {label}" target="_blank" rel="noopener">source</a> '
    )
    return f"{open_tag}{inner}{badge}{permalink}"

  return _HEADING_RE.sub(_inject, html)
