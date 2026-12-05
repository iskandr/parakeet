"""Regenerate docs/supported.md from the library registry.

python tools/gen_supported.py
"""

from __future__ import annotations

import builtins
import math
from pathlib import Path

import numpy as np

from parakeet import lib, prims

# Builtins registered solely to emit a helpful UnsupportedError message.
_UNSUPPORTED_STUBS = frozenset({"print"})

_PARAKEET_OPERATORS = (
  "allpairs",
  "batched_wavefront",
  "each",
  "filter",
  "filter_pairs",
  "filter_reduce",
  "fixed_list",
  "flatmap",
  "fold",
  "imap",
  "ireduce",
  "map",
  "outer_map",
  "parfor",
  "pmap1",
  "pmap2",
  "pmap2_trim",
  "reduce",
  "scan",
  "scatter_add",
  "scatter_reduce",
  "soft_align",
  "topk",
  "wavefront",
)


def names_in(module, prefix: str, *, exclude: frozenset[str] = frozenset()) -> list[str]:
  out = set()
  for name in dir(module):
    if name.startswith("_") or name in exclude:
      continue
    obj = getattr(module, name)
    try:
      known = lib.lookup(obj) is not None
    except TypeError:
      known = False
    if known:
      out.add(prefix + name)
  return sorted(out)


def table(names: list[str], cols: int = 4, *, link_fn=None) -> str:
  rows = [names[i : i + cols] for i in range(0, len(names), cols)]
  lines = ["| " + " | ".join([""] * cols) + " |", "|" + "---|" * cols]
  for r in rows:
    r = r + [""] * (cols - len(r))
    cells = []
    for n in r:
      if not n:
        cells.append("")
      elif link_fn is not None:
        cells.append(f"[`{n}`]({link_fn(n)})")
      else:
        cells.append(f"`{n}`")
    lines.append("| " + " | ".join(cells) + " |")
  return "\n".join(lines)


def main() -> None:
  from parakeet import arrow as pa_pk
  from parakeet import numpy as pnp
  from parakeet import pandas as ppd
  from parakeet import scipy as psp

  ufuncs = sorted({f"np.{u.__name__}" for u in prims.BY_NUMPY})
  np_funcs = [n for n in names_in(np, "np.") if n not in ufuncs]
  scipy_entries = []
  for sub, fns in psp.supported().items():
    for fn in fns:
      scipy_entries.append(f"par.scipy.{sub}.{fn}")

  sections = [
    "# Supported functions",
    "",
    "Generated from Parakeet's library registry by `tools/gen_supported.py`. Anything not listed here",
    "raises an `UnsupportedError` naming the function (and suggesting similarly named supported ones).",
    "",
    "For where Parakeet wraps NumPy, SciPy, Apache Arrow, and pandas (plus explicit **not supported**",
    "tables and alternatives), see [Library adapters](wrappers.md).",
    "",
    "## NumPy element-wise functions (ufuncs, `parakeet.numpy`)",
    "",
    "All follow NumPy 2 broadcasting and type promotion rules (accessible via either `import numpy as np`",
    "or `import parakeet.numpy as pnp`).",
    "",
    table(ufuncs),
    "",
    "## NumPy functions (`parakeet.numpy`)",
    "",
    table(np_funcs),
    "",
    "## `np.linalg` and `np.random` (`parakeet.numpy.linalg`, `parakeet.numpy.random`)",
    "",
    table(names_in(np.linalg, "np.linalg.") + names_in(np.random, "np.random.")),
    "",
    "## SciPy wrapper (`parakeet.scipy`)",
    "",
    "Works with zero SciPy installation (and registers matching real `scipy.*` callables when installed).",
    "",
    table(sorted(scipy_entries)),
    "",
    "## Apache Arrow & pandas wrappers (`parakeet.arrow`, `parakeet.pandas`)",
    "",
    "Zero-dependency Arrow C Data Interface (`__arrow_c_array__` / `__arrow_c_stream__`) and thin columnar",
    "records built directly on Parakeet's core `Index*` primitives.",
    "",
    table(
      [
        "par.arrow.from_arrow",
        "par.arrow.to_arrow",
        "par.arrow.to_arrow_stream",
        "par.arrow.MaskedArray",
        "par.arrow.Table",
        "par.pandas.Series",
        "par.pandas.DataFrame",
        "par.pandas.GroupBy",
        "par.pandas.from_pandas",
        "par.pandas.to_pandas",
      ]
    ),
    "",
    "## Array attributes and methods",
    "",
    table(sorted(f".{n}" for n in lib.PROPERTIES) + sorted(f".{n}()" for n in lib.METHODS)),
    "",
    "## Python builtins",
    "",
    table(names_in(builtins, "", exclude=_UNSUPPORTED_STUBS) + ["bool", "float", "int"]),
    "",
    "## `math`",
    "",
    table(names_in(math, "math.") + ["math.e", "math.inf", "math.nan", "math.pi", "math.tau"]),
    "",
    "## Parakeet operators",
    "",
    table(sorted(f"parakeet.{n}" for n in _PARAKEET_OPERATORS), link_fn=lambda n: f"api.md#{n}"),
    "",
    "## Explicitly not supported",
    "",
    "The items below fail loudly at compile time or import time (see [Library adapters](wrappers.md) for details and alternatives):",
    "",
    "* **NumPy kwargs:** " + ", ".join(f"`{k}`" for k in pnp.unsupported_kwargs()),
    "* **NumPy submodules:** " + ", ".join(f"`{k}`" for k in pnp.unsupported_submodules()),
    "* **SciPy submodules:** " + ", ".join(f"`{k}`" for k in psp.unsupported_submodules()),
    "* **Arrow formats:** " + ", ".join(f"`{f.split(' ')[0]}`" for f in pa_pk.unsupported()),
    "* **pandas features:** " + ", ".join(ppd.unsupported().keys()),
    "",
  ]
  out = Path(__file__).resolve().parent.parent / "docs" / "supported.md"
  out.write_text("\n".join(sections))
  print(f"wrote {out}")


if __name__ == "__main__":
  main()
