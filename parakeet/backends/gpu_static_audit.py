"""Zero-runtime-cost static audits for CUDA C++, inline PTX, Hopper/Blackwell ISA, and C runtime ABI.

Runs inside ``tools/self_check.py --static-only`` on every CI runner (Ubuntu, macOS,
Windows) without requiring an NVIDIA GPU or CUDA toolkit.  Catches defect classes that
``PARAKEET_CUDA_SIMULATE=1`` cannot observe because ``#if __CUDA_ARCH__ >= 900/1000``
inline-PTX blocks are stripped by host C++ compilation:

1. ``audit_cuda_prelude_trim``: verifies ``_trim_cuda_prelude`` discovers every
   macro-decorated device helper (``PARAKEET_INLINE``, ``PARAKEET_LINALG_FN``,
   ``__device__``, ``static``) and never hardcodes brittle section indices.
2. ``audit_cuda_rt_abi``: parses ``typedef struct { ... } parakeet_cu_kdesc;`` in
   ``parakeet/backends/cuda_rt.py`` and checks exact field-name, ordering, and
   array-count parity against ``ParakeetCuKDesc._fields_``.
3. ``audit_inline_ptx_and_blackwell``: scans all ``parakeet/backends/*.py`` sources for:
   - ``cp.async.mbarrier.arrive`` missing ``.noinc`` alongside ``mbarrier.init``/``arrive``
     (guaranteed SM90/SM100 deadlock),
   - ``stmatrix.sync.aligned`` using ``.shared.b16`` instead of PTX ISA ``.shared::cta.b16``,
   - unaligned ``extern __shared__`` raw scalar/byte buffers lacking ``__align__(16)``,
   - predicated inline-PTX write-only output operands (``"=r"`` only written under ``@p``),
   - Hopper ``wgmma.mma_async`` unguarded against ``__CUDA_ARCH__ >= 1000`` or Blackwell
     ``tcgen05.`` unguarded against ``__CUDA_ARCH__ >= 1200``,
   - cross-major CUBIN fallbacks in ``CuPyDriver._nvrtc_arch_candidates``.
"""

from __future__ import annotations

import ast
import inspect
import re
from pathlib import Path

_RE_HARDCODED_SI = re.compile(r"\bif\s+si\s*==\s*\d+\s*:")
_RE_PRELUDE_DEF = re.compile(
  r"(?:PARAKEET_INLINE|PARAKEET_[A-Z0-9_]+_FN|__device__|static)[^\n;]*\b(parakeet_[a-zA-Z0-9_]+)\s*\("
)
_RE_STMATRIX_BAD_SPACE = re.compile(r"\bstmatrix\.sync\.aligned[^\n;\"']*\.shared\.b16\b")
_RE_CP_ASYNC_MBAR_NO_NOINC = re.compile(r"\bcp\.async\.mbarrier\.arrive(?!\.noinc\b)[^\n;\"']*")
_RE_MBAR_CLUSTER_NO_SCOPE = re.compile(r"\bmbarrier\.arrive\.shared::cluster\.b64\b")
_RE_RAW_PTR_TMAP_CAST = re.compile(
  r"\bparakeet_tmap_[A-Za-z0-9_]+\s*=\s*\(\s*const\s+void\s*\*\s*\)\s*[A-Za-z0-9_{}.()]+_d\b"
)
_RE_EXTERN_SMEM_UNALIGNED = re.compile(
  r"\bextern\s+__shared__\s+(?:float|double|int|unsigned\s+(?:char|int|short)|char|short)\s+[A-Za-z_][A-Za-z0-9_]*\s*\["
)
_RE_ASM_BLOCK = re.compile(r"asm\s+(?:volatile\s*)?\((.*?)\)\s*;", re.S)


def _strip_c_comments(text: str) -> str:
  text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
  return re.sub(r"//[^\n]*", "", text)


def _extract_c_struct_fields(c_src: str, struct_typedef_name: str) -> list[tuple[str, int]]:
  """Extract ``(field_name, ndim)`` pairs in declaration order from a C ``typedef struct { ... } name;``."""
  pat = re.compile(r"typedef\s+struct\s*\{([^{}]*)\}\s*" + re.escape(struct_typedef_name) + r"\s*;", re.S)
  m = pat.search(c_src)
  if m is None:
    return []
  body = _strip_c_comments(m.group(1))
  fields: list[tuple[str, int]] = []
  for raw_stmt in body.split(";"):
    stmt = " ".join(raw_stmt.strip().split())
    if not stmt:
      continue
    # Split base type from comma-separated declarators (e.g. "int32_t dense_gemm, gemm_bufs[3]")
    # Handle "void* var_fn[...]" and "int32_t a, b[3]"
    parts = [p.strip() for p in stmt.split(",") if p.strip()]
    for idx, part in enumerate(parts):
      if idx == 0:
        # Remove leading type specifier tokens, keeping the trailing declarator name + array dims
        m_decl = re.search(r"([A-Za-z_][A-Za-z0-9_]*)\s*((?:\[[^\]]+\])*)\s*$", part)
      else:
        m_decl = re.match(r"^\*?\s*([A-Za-z_][A-Za-z0-9_]*)\s*((?:\[[^\]]+\])*)\s*$", part)
      if m_decl is None:
        continue
      name = m_decl.group(1)
      dims = m_decl.group(2).count("[")
      fields.append((name, dims))
  return fields


def _ctypes_array_ndim(tp) -> int:
  ndim = 0
  cur = tp
  while hasattr(cur, "_length_") and hasattr(cur, "_type_"):
    ndim += 1
    cur = cur._type_
  return ndim


def audit_cuda_prelude_trim() -> list[str]:
  """Verify ``_trim_cuda_prelude`` discovers all helpers and has no hardcoded section indices."""
  from . import cuda as cuda_mod

  errors: list[str] = []
  trim_src = inspect.getsource(cuda_mod._trim_cuda_prelude)
  if _RE_HARDCODED_SI.search(trim_src):
    errors.append(
      "cuda._trim_cuda_prelude uses hardcoded numeric section index `if si == N:`; "
      "match section object identity instead so inserting prelude sections cannot break ordering"
    )

  for si, (sec, defs) in enumerate(zip(cuda_mod._CUDA_PRELUDE_SECTIONS, cuda_mod._SECTION_DEFS, strict=True)):
    # Strip #define lines to avoid false positives on macro templates with ## token pasting
    non_def_lines: list[str] = []
    in_def = False
    for line in sec.splitlines():
      if not in_def and line.lstrip().startswith("#define"):
        in_def = line.rstrip().endswith("\\")
        continue
      if in_def:
        in_def = line.rstrip().endswith("\\")
        continue
      non_def_lines.append(line)
    body = _strip_c_comments("\n".join(non_def_lines))
    for m in _RE_PRELUDE_DEF.finditer(body):
      sym = m.group(1)
      if sym not in defs:
        errors.append(
          f"cuda._SECTION_DEFS[{si}] missed prelude helper `{sym}`; "
          "_trim_cuda_prelude would strip it from NVRTC/NVCC kernels"
        )

  # Functional smoke check: a kernel referencing a shfl helper must retain shfl + fail macros
  probe = (
    cuda_mod.PRELUDE
    + '\nextern "C" __global__ void parakeet_kernel(float* x) { x[0] = parakeet_shfl_down(x[0], 1); }\n'
  )
  trimmed = cuda_mod._trim_cuda_prelude(probe)
  if "parakeet_shfl_down" not in trimmed or "parakeet_fail" not in trimmed:
    errors.append("cuda._trim_cuda_prelude failed to preserve parakeet_shfl_down / parakeet_fail on smoke kernel")

  # Verify _extract_cuda_section_defs recognizes PARAKEET_LINALG_FN (PR #735 compatibility)
  synthetic_defs = cuda_mod._extract_cuda_section_defs(
    ("PARAKEET_LINALG_FN void parakeet_linalg_svd_f32(float* a) {}\n",)
  )
  if "parakeet_linalg_svd_f32" not in synthetic_defs[0]:
    errors.append("cuda._extract_cuda_section_defs failed to recognize PARAKEET_LINALG_FN device helpers")

  return errors


def audit_cuda_rt_abi() -> list[str]:
  """Verify C ``parakeet_cu_kdesc`` & ``parakeet_tma_op_desc`` match Python ctypes structs exactly."""
  from . import cuda_rt

  errors: list[str] = []
  c_src = getattr(cuda_rt, "CUDA_RT_SOURCE", "")
  if not c_src:
    return ["cuda_rt.CUDA_RT_SOURCE source string not found for ABI audit"]
  pairs = [("parakeet_cu_kdesc", cuda_rt.ParakeetCuKDesc)]
  if hasattr(cuda_rt, "ParakeetTmaOpDesc"):
    pairs.append(("parakeet_tma_op_desc", cuda_rt.ParakeetTmaOpDesc))
  for c_name, py_cls in pairs:
    c_fields = _extract_c_struct_fields(c_src, c_name)
    if not c_fields:
      errors.append(f"cuda_rt: failed to parse `typedef struct {{ ... }} {c_name};`")
      continue
    py_fields = [(name, _ctypes_array_ndim(tp)) for name, tp in py_cls._fields_]
    if len(c_fields) != len(py_fields):
      c_names = [n for n, _ in c_fields]
      py_names = [n for n, _ in py_fields]
      only_c = [n for n in c_names if n not in py_names]
      only_py = [n for n in py_names if n not in c_names]
      errors.append(
        f"cuda_rt ABI mismatch: C {c_name} has {len(c_fields)} fields vs "
        f"Python {py_cls.__name__} has {len(py_fields)} fields (only_in_C={only_c}, only_in_Py={only_py})"
      )
      continue
    for idx, ((cn, cd), (pn, pd)) in enumerate(zip(c_fields, py_fields, strict=True)):
      if cn != pn or cd != pd:
        errors.append(
          f"cuda_rt ABI mismatch in {c_name} at field #{idx}: C has `{cn}` (ndim={cd}) "
          f"vs Python {py_cls.__name__} has `{pn}` (ndim={pd})"
        )
  return errors


def _check_predicated_asm_outputs(text: str, rel: str) -> list[str]:
  """Detect write-only ``"=r"``/``"=..."`` asm outputs written solely under ``@p``/``@!p`` predicates."""
  errors: list[str] = []
  for m in _RE_ASM_BLOCK.finditer(text):
    block = m.group(1)
    # Split template string from operand lists by finding first ':' outside quotes
    in_str = False
    esc = False
    colon_positions: list[int] = []
    for i, ch in enumerate(block):
      if esc:
        esc = False
        continue
      if ch == "\\":
        esc = True
        continue
      if ch == '"':
        in_str = not in_str
        continue
      if not in_str and ch == ":":
        colon_positions.append(i)
    if not colon_positions:
      continue
    tpl_raw = block[: colon_positions[0]]
    out_raw = (
      block[colon_positions[0] + 1 : colon_positions[1]]
      if len(colon_positions) > 1
      else block[colon_positions[0] + 1 :]
    )
    if not out_raw.strip():
      continue
    # Concatenate C string literals in template
    tpl = "".join(re.findall(r'"((?:[^"\\]|\\.)*)"', tpl_raw))
    tpl = tpl.replace("\\n", "\n").replace("\\t", " ")
    # Parse output operand constraints (skip leading '=' vs '+')
    constraints = re.findall(r'"([^"]+)"\s*\(', out_raw)
    if not constraints:
      continue
    stmts = [s.strip() for s in re.split(r"[;\n]", tpl) if s.strip() and not s.strip().startswith(".")]
    for op_idx, cstr in enumerate(constraints):
      if not cstr.startswith("="):
        continue  # "+r" read-write operand is pre-initialized
      tok = f"%{op_idx}"
      # Check instructions whose destination operand contains %op_idx
      uncond_write = False
      pred_write = False
      for st in stmts:
        is_pred = bool(re.match(r"^@!?[%\w]+\s+", st))
        st_body = re.sub(r"^@!?[%\w]+\s+", "", st)
        # Destination is before the first comma (or inside leading {...})
        dest_part = st_body.split(",", 1)[0]
        if re.search(rf"(?<!\d){re.escape(tok)}(?!\d)", dest_part):
          if is_pred:
            pred_write = True
          else:
            uncond_write = True
      if pred_write and not uncond_write:
        errors.append(
          f"{rel}: inline PTX output operand `{tok}` (constraint `{cstr}`) is only written under a "
          "predicated instruction (`@p`) without unconditional initialization (reads uninitialized register when false)"
        )
  return errors


def _extract_python_string_literals(src: str) -> list[tuple[int, str]]:
  """Return source-ordered ``(lineno, string_value)`` for every non-docstring string / f-string in a Python file."""
  try:
    tree = ast.parse(src)
  except SyntaxError:
    return []
  doc_ids: set[int] = set()
  for node in ast.walk(tree):
    if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and node.body:
      first = node.body[0]
      if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(first.value.value, str):
        doc_ids.add(id(first.value))
  out: list[tuple[int, int, str]] = []

  def _visit(node: ast.AST) -> None:
    if isinstance(node, ast.JoinedStr):
      parts: list[str] = []
      for v in node.values:
        if isinstance(v, ast.Constant) and isinstance(v.value, str):
          parts.append(v.value)
        else:
          parts.append("{}")
      out.append((getattr(node, "lineno", 0), getattr(node, "col_offset", 0), "".join(parts)))
      return
    if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in doc_ids:
      out.append((getattr(node, "lineno", 0), getattr(node, "col_offset", 0), node.value))
      return
    for child in ast.iter_child_nodes(node):
      _visit(child)

  _visit(tree)
  out.sort(key=lambda item: (item[0], item[1]))
  return [(ln, val) for ln, _, val in out]


def _check_cuda_arch_guard_window(text: str, instr_pat: str, forbid_ge: int, label: str, rel: str) -> list[str]:
  """Check that ``instr_pat`` inside CUDA C++ text is guarded so ``__CUDA_ARCH__ >= forbid_ge`` is excluded."""
  errors: list[str] = []
  if not re.search(instr_pat, text):
    return errors
  # Walk preprocessor #if / #elif / #else / #endif stack to see active guard for every occurrence
  cond_stack: list[str] = []
  for line in text.splitlines():
    s = line.strip()
    if s.startswith("#if"):
      cond_stack.append(s)
      continue
    if s.startswith("#elif"):
      if cond_stack:
        cond_stack[-1] = s
      else:
        cond_stack.append(s)
      continue
    if s.startswith("#else"):
      if cond_stack:
        cond_stack[-1] = f"ELSE({cond_stack[-1]})"
      continue
    if s.startswith("#endif"):
      if cond_stack:
        cond_stack.pop()
      continue
    if re.search(instr_pat, line):
      guard_ctx = " && ".join(cond_stack)
      # Must mention an upper bound (< 1000 or == 900 for wgmma; < 1200 or == 1000/1030 for tcgen05)
      if forbid_ge == 1000:
        has_upper = bool(re.search(r"__CUDA_ARCH__\s*(?:==\s*900|<\s*1000|<=\s*9\d\d)", guard_ctx))
      else:
        has_upper = bool(re.search(r"__CUDA_ARCH__\s*(?:==\s*10\d0|<\s*1[12]00|<=\s*10\d\d|!=\s*1200)", guard_ctx))
      if not has_upper:
        errors.append(
          f"{rel}: `{label}` emitted without upper `__CUDA_ARCH__` guard excluding >= {forbid_ge} "
          f"(active guard: `{guard_ctx or '<none>'}`)"
        )
        break
  return errors


def audit_inline_ptx_and_blackwell(root_dir: Path | None = None) -> list[str]:
  """Scan ``parakeet/backends/*.py`` for Hopper/Blackwell inline-PTX and SMEM/NVRTC defects."""
  from . import cuda as cuda_mod
  from . import ptx as ptx_mod

  root = root_dir or Path(__file__).resolve().parents[2]
  backends_dir = root / "parakeet" / "backends"
  errors: list[str] = []

  for py_path in sorted(backends_dir.glob("*.py")):
    if py_path.name == "gpu_static_audit.py":
      continue
    rel = str(py_path.relative_to(root))
    src = py_path.read_text(encoding="utf-8")
    # Inspect string literals (generated CUDA C++ / PTX templates)
    literals = _extract_python_string_literals(src)
    joined_lits = "\n".join(val for _, val in literals)

    # 1. stmatrix state-space check (.shared::cta.b16 required by PTX ISA 8.0+)
    for lineno, val in literals:
      if _RE_STMATRIX_BAD_SPACE.search(val):
        errors.append(
          f"{rel}:{lineno}: `stmatrix` uses invalid `.shared.b16` state space; PTX ISA requires `.shared::cta.b16`"
        )

    # 2. cp.async.mbarrier.arrive missing .noinc when mbarrier.init/arrive also present
    if "mbarrier.init" in joined_lits and "mbarrier.arrive" in joined_lits:
      for lineno, val in literals:
        if _RE_CP_ASYNC_MBAR_NO_NOINC.search(val):
          errors.append(
            f"{rel}:{lineno}: `cp.async.mbarrier.arrive` omits `.noinc` alongside `mbarrier.init`/`arrive` "
            "(causes deterministic SM90/SM100 hardware deadlock)"
          )

    # 3. Unaligned extern __shared__ raw scalar/byte arrays
    for lineno, val in literals:
      if _RE_EXTERN_SMEM_UNALIGNED.search(val) and "__align__(16)" not in val:
        errors.append(
          f"{rel}:{lineno}: `extern __shared__` raw typed declaration missing `__align__(16)` "
          "(can misalign 16-byte cp.async/ldmatrix accesses after odd mbarrier counts)"
        )

    # 4. Predicated write-only output register UB in inline asm
    for _, val in literals:
      if "asm" in val and "@" in val:
        errors.extend(_check_predicated_asm_outputs(val, rel))

    # 5. Hopper wgmma & Blackwell tcgen05 __CUDA_ARCH__ upper-bound guards (across joined literals
    #    so line-by-line lines.append(...) emitters keep their enclosing #if ... #endif context)
    if "wgmma.mma_async" in joined_lits and "asm" in joined_lits:
      errors.extend(_check_cuda_arch_guard_window(joined_lits, r"\bwgmma\.mma_async\b", 1000, "wgmma.mma_async", rel))
    if "tcgen05." in joined_lits and "asm" in joined_lits:
      errors.extend(_check_cuda_arch_guard_window(joined_lits, r"\btcgen05\.", 1200, "tcgen05", rel))
    for _, val in literals:
      if _RE_MBAR_CLUSTER_NO_SCOPE.search(val):
        errors.append(
          f"{rel}: `mbarrier.arrive.shared::cluster.b64` missing `.release.cluster` / `.relaxed.cluster` scope qualifier"
        )
      if _RE_RAW_PTR_TMAP_CAST.search(val):
        errors.append(
          f"{rel}: raw global buffer pointer cast to `parakeet_tmap_*` (TMA requires an encoded 128B CUtensorMap descriptor)"
        )

  # 6. Cross-major CUBIN regression check on NVRTC candidates
  cands_100 = cuda_mod.CuPyDriver._nvrtc_arch_candidates("sm_100a", use_cubin=True)
  for arch_flag, want_cubin in cands_100:
    if want_cubin and arch_flag is not None and not arch_flag.startswith("sm_100"):
      errors.append(
        f"cuda.CuPyDriver._nvrtc_arch_candidates('sm_100a') requested cross-major CUBIN `{arch_flag}` "
        "(cross-major fallbacks must be PTX-only compute_XX)"
      )
  cands_90 = cuda_mod.CuPyDriver._nvrtc_arch_candidates("sm_90a", use_cubin=True)
  for arch_flag, want_cubin in cands_90:
    if want_cubin and arch_flag is not None and not arch_flag.startswith("sm_90"):
      errors.append(
        f"cuda.CuPyDriver._nvrtc_arch_candidates('sm_90a') requested cross-major CUBIN `{arch_flag}` "
        "(cross-major fallbacks must be PTX-only compute_XX)"
      )

  # 7. Consumer Blackwell sm_120 TargetProfile sanity check
  from ..target import TargetProfile

  p120 = TargetProfile.for_cuda_arch((12, 0))
  if (
    any(u.kind in ("wgmma", "tcgen05") for u in p120.matrix_units) or p120.tmem_bytes != 0 or p120.max_cluster_size != 1
  ):
    errors.append(
      "target.cuda_arch_capabilities((12, 0)) misclassified consumer Blackwell sm_120 with Hopper/datacenter-Blackwell features"
    )

  # 8. Direct-PTX ptx_check baseline sanity (version/arch gating + module-scope .extern .shared)
  bad_ptx = ".version 7.8\n.target sm_100a\n.address_size 64\n.visible .entry k() { ret; }\n"
  if not ptx_mod.ptx_check(bad_ptx):
    errors.append("ptx.ptx_check failed to reject .version 7.8 with .target sm_100a")
  bad_entry_extern = (
    ".version 7.8\n.target sm_80\n.address_size 64\n"
    ".visible .entry k()\n{\n  .extern .shared .align 16 .b8 parakeet_dyn_smem[];\n  ret;\n}\n"
  )
  if not ptx_mod.ptx_check(bad_entry_extern):
    errors.append("ptx.ptx_check failed to reject .extern .shared declared inside .entry (must be module scope)")
  bad_wgmma_100a = (
    ".version 8.7\n.target sm_100a\n.address_size 64\n.visible .entry k()\n{\n  wgmma.fence.sync.aligned;\n  ret;\n}\n"
  )
  if not ptx_mod.ptx_check(bad_wgmma_100a):
    errors.append("ptx.ptx_check failed to reject Hopper-only wgmma on sm_100a")
  bad_tcgen_120a = (
    ".version 8.7\n.target sm_120a\n.address_size 64\n"
    ".visible .entry k()\n{\n  .reg .b32 %r0;\n  mov.b32 %r0, 0;\n  tcgen05.dealloc.cta_group::1.sync.aligned.b32 %r0, 128;\n  ret;\n}\n"
  )
  if not ptx_mod.ptx_check(bad_tcgen_120a):
    errors.append("ptx.ptx_check failed to reject datacenter-Blackwell-only tcgen05 on sm_120a")

  return errors


def audit_megakernel_barriers() -> list[str]:
  """Statically verify persistent megakernel dual-bank epoch barriers and page-counter
  barriers pair GPU-scope acquire/release fences with monotonic counters and residency clamps."""
  from . import gpu_megakernel as mk_mod

  errors: list[str] = []
  helper = mk_mod.emit_persistent_epoch_barrier_helpers()
  if "fence.acq_rel.gpu;" not in helper:
    errors.append("gpu_megakernel.emit_persistent_epoch_barrier_helpers missing `fence.acq_rel.gpu;`")
  if "ld.global.acquire.gpu.b32" not in helper:
    errors.append("gpu_megakernel.emit_persistent_epoch_barrier_helpers missing GPU-scope acquire load")
  if "atomicAdd(arrive_ctr" not in helper or "atomicExch(epoch_gen, next_gen)" not in helper:
    errors.append("gpu_megakernel.emit_persistent_epoch_barrier_helpers missing atomic arrival/generation handoff")
  if "parakeet_grid_epoch_barrier_dual" not in helper or "arrive_ctr[bank]" not in helper:
    errors.append("gpu_megakernel.emit_persistent_epoch_barrier_helpers missing dual-bank epoch barrier")
  if "parakeet_page_signal" not in helper or "parakeet_page_wait" not in helper:
    errors.append("gpu_megakernel.emit_persistent_epoch_barrier_helpers missing page-counter barrier helpers")
  sample = mk_mod.emit_persistent_iterative_megakernel("audit_mk", ["(void)parakeet_tid;"], max_resident_ctas=64)
  if "gridDim.x <= 64u" not in sample or "if (parakeet_cta >= parakeet_n_ctas) return;" not in sample:
    errors.append("gpu_megakernel.emit_persistent_iterative_megakernel missing persistent residency CTA clamp")
  return errors


def audit_kernel_ir_verifier() -> list[str]:
  """Sanity-check that ``kernel_verify.check_kernel_ir`` rejects core defect classes statically."""
  from ..ndtypes import Float16, Int64
  from ..target import TargetProfile
  from .kernel_ir import (
    BufferArg,
    CpAsyncCommit,
    KernelFn,
    LaunchContract,
    ScalarArg,
    TmaLoad,
    TmemAlloc,
  )
  from .kernel_verify import check_kernel_ir

  errors: list[str] = []
  p100 = TargetProfile.for_cuda_arch((10, 0))
  p120 = TargetProfile.for_cuda_arch((12, 0))
  params = (ScalarArg("n", Int64), BufferArg("out", Float16, written=True))
  lc = LaunchContract.from_params(params, threads_per_block=128)

  # 1. TMEM leak at exit must be rejected on SM100
  bad_leak = KernelFn("audit_tmem_leak", params, (TmemAlloc("acc", cols=128),), lc, target=p100)
  if not any(e.code == "tmem_leak_at_exit" for e in check_kernel_ir(bad_leak)):
    errors.append("kernel_verify failed to reject un-deallocated TmemAlloc at kernel exit")

  # 2. TMEM on consumer Blackwell sm_120 must be rejected
  bad_120 = KernelFn("audit_tmem_120", params, (TmemAlloc("acc", cols=128),), lc, target=p120)
  if not any(e.code == "tmem_unsupported_target" for e in check_kernel_ir(bad_120)):
    errors.append("kernel_verify failed to reject TmemAlloc on consumer Blackwell sm_120")

  # 3. Missing TMA TensorMapArg must be rejected
  bad_tma = KernelFn(
    "audit_tma",
    params,
    (TmaLoad("tmap_a", "smem_a", "0", ("0", "0"), "mbar", tx_bytes=4096),),
    lc,
    target=p100,
  )
  if not any(e.code == "missing_tma_param" for e in check_kernel_ir(bad_tma)):
    errors.append("kernel_verify failed to reject TmaLoad referencing undeclared TensorMapArg")

  # 4. Empty CpAsyncCommit must be rejected
  bad_cp = KernelFn("audit_cp_commit", params, (CpAsyncCommit(),), lc, target=p100)
  if not any(e.code == "empty_cp_async_commit" for e in check_kernel_ir(bad_cp)):
    errors.append("kernel_verify failed to reject empty CpAsyncCommit")

  return errors


def audit_gpu_backends(root_dir: Path | None = None) -> list[str]:
  """Run all static GPU, inline-PTX, Blackwell, prelude-trim, megakernel, KernelIR, and CUDA runtime ABI audits."""
  return [
    *audit_cuda_prelude_trim(),
    *audit_cuda_rt_abi(),
    *audit_inline_ptx_and_blackwell(root_dir),
    *audit_megakernel_barriers(),
    *audit_kernel_ir_verifier(),
  ]
