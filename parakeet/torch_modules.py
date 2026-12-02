"""Stage a native PyTorch module's forward with its current tensor leaves."""

from __future__ import annotations

import functools
import inspect
from dataclasses import dataclass, make_dataclass

from .errors import UnsupportedError
from .lib.adverbs import LibFunction
from .torch import Tensor, conv1d, conv2d, torch_op


def _sequential(self, input):
  for layer in self.layers:
    input = layer(input)
  return input


def _conv1d_forward(self, input):
  if self.padding_mode != "zeros":
    raise UnsupportedError(f"conv1d padding_mode={self.padding_mode!r} is unsupported")
  return conv1d(input, self.weight, self.bias, self.stride, self.padding, self.dilation, self.groups)


def _conv2d_forward(self, input):
  if self.padding_mode != "zeros":
    raise UnsupportedError(f"conv2d padding_mode={self.padding_mode!r} is unsupported")
  return conv2d(input, self.weight, self.bias, self.stride, self.padding, self.dilation, self.groups)


@functools.lru_cache(maxsize=256)
def _record_class(cls, field_names, constants):
  import torch

  namespace = dict(constants)
  # Methods remain ordinary Python source. Fields carry only the tensors and
  # child modules the original method can read.
  for base in reversed(cls.__mro__[: cls.__mro__.index(torch.nn.Module)]):
    for name, method in vars(base).items():
      if not name.startswith("__") and (
        inspect.isfunction(method) or isinstance(method, (staticmethod, classmethod, property))
      ):
        namespace[name] = method
  if cls.forward is torch.nn.Sequential.forward:
    forward = _sequential
  elif cls.forward is torch.nn.Conv1d.forward:
    forward = _conv1d_forward
  elif cls.forward is torch.nn.Conv2d.forward:
    forward = _conv2d_forward
  else:
    forward = cls.forward
  namespace.update(__parakeet_record__=True, __call__=forward, forward=forward)
  return make_dataclass(cls.__name__ + "State", field_names, namespace=namespace, eq=False, frozen=True)


@dataclass(frozen=True)
class _State:
  cls: type
  children: tuple

  def build(self, leaves):
    fields = tuple(_build(c, leaves) for c in self.children)
    return self.cls(*fields)


@dataclass(frozen=True)
class _DictState:
  keys: tuple[str, ...]
  children: tuple

  def build(self, leaves):
    return {k: _build(c, leaves) for k, c in zip(self.keys, self.children, strict=True)}


def _build(node, leaves):
  if isinstance(node, (_State, _DictState)):
    return node.build(leaves)
  if isinstance(node, tuple):
    return tuple(_build(c, leaves) for c in node)
  return None if node is None else Tensor(leaves[node])


def _static(value):
  return (
    value is None
    or type(value) in (int, bool, float, str)
    or (isinstance(value, tuple) and all(_static(x) for x in value))
  )


_GLOBAL_HOOK_NAMES = (
  "_global_forward_hooks",
  "_global_forward_pre_hooks",
  "_global_backward_hooks",
  "_global_backward_pre_hooks",
)
_LOCAL_HOOK_NAMES = ("_forward_hooks", "_forward_pre_hooks", "_backward_hooks", "_backward_pre_hooks")
_MISSING = object()


def _check_global_hooks(nn_module):
  for name in _GLOBAL_HOOK_NAMES:
    if getattr(nn_module, name, None):
      raise UnsupportedError("torch module hooks cannot execute inside compiled forward")


@dataclass(frozen=True)
class _ModulePlan:
  layout: object
  count: int
  submods: tuple
  leaf_sources: tuple


def _extract_from_plan(plan: _ModulePlan, tensors: list, tensor_cls: type) -> bool:
  for m, m_type, dict_len, p_keys, b_keys, mod_items, static_checks, none_params, none_bufs in plan.submods:
    if m._forward_hooks or m._forward_pre_hooks or m._backward_hooks or m._backward_pre_hooks:
      raise UnsupportedError("torch module hooks cannot execute inside compiled forward")
    d = m.__dict__
    if type(m) is not m_type or len(d) != dict_len:
      return False
    params = m._parameters
    bufs = m._buffers
    if tuple(params.keys()) != p_keys or tuple(bufs.keys()) != b_keys:
      return False
    mods = m._modules
    if len(mods) != len(mod_items):
      return False
    for (mk, mv), (ck, cv) in zip(mod_items, mods.items()):
      if ck != mk or cv is not mv:
        return False
    for k, vt, val in static_checks:
      cur = d.get(k, _MISSING)
      if type(cur) is not vt or cur != val:
        return False
    for k in none_params:
      if params.get(k) is not None:
        return False
    for k in none_bufs:
      if bufs.get(k) is not None:
        return False
  for container, key in plan.leaf_sources:
    v = container.get(key)
    if v is None or not isinstance(v, tensor_cls):
      return False
    tensors.append(v)
  return True


def _layout(module, leaves, active, *, check_global=True, plan_submods=None, plan_seen=None, plan_leaves=None):
  import torch
  from torch.nn.modules import module as nn_module

  if id(module) in active:
    raise UnsupportedError("cyclic torch.nn.Module hierarchy")
  if check_global:
    _check_global_hooks(nn_module)
  if any(getattr(module, name, None) for name in _LOCAL_HOOK_NAMES):
    raise UnsupportedError("torch module hooks cannot execute inside compiled forward")
  active.add(id(module))
  try:
    rec_plan = plan_submods is not None and plan_leaves is not None
    if rec_plan and id(module) not in plan_seen:
      plan_seen.add(id(module))
      d = module.__dict__
      if all(name in d for name in _LOCAL_HOOK_NAMES):
        static_checks = tuple(
          (k, type(v), v) for k, v in d.items() if not k.startswith("_") and not isinstance(v, torch.Tensor)
        )
        none_params = tuple(k for k, v in module._parameters.items() if v is None)
        none_bufs = tuple(k for k, v in module._buffers.items() if v is None)
        plan_submods.append(
          (
            module,
            type(module),
            len(d),
            tuple(module._parameters.keys()),
            tuple(module._buffers.keys()),
            tuple(module._modules.items()),
            static_checks,
            none_params,
            none_bufs,
          )
        )
      else:
        plan_submods.append(None)

    if type(module) is torch.nn.ParameterList:
      param_leaves = []
      for k, p in module._parameters.items():
        if p is None:
          param_leaves.append(None)
        else:
          param_leaves.append(len(leaves))
          leaves.append(p)
          if rec_plan:
            plan_leaves.append((module._parameters, k))
      return tuple(param_leaves)
    if type(module) is torch.nn.ParameterDict:
      pkeys = tuple(module._parameters.keys())
      pvals = []
      for k, p in module._parameters.items():
        if p is None:
          pvals.append(None)
        else:
          pvals.append(len(leaves))
          leaves.append(p)
          if rec_plan:
            plan_leaves.append((module._parameters, k))
      return _DictState(pkeys, tuple(pvals))

    # remove_duplicate=False preserves all names including tied parameters.
    # Autograd accumulates the adjoints when a tensor appears at multiple inputs.
    children = {}
    constants = []
    d = vars(module)
    for key, value in d.items():
      if key.startswith("_"):
        continue
      if isinstance(value, torch.Tensor):
        children[key] = len(leaves)
        leaves.append(value)
        if rec_plan:
          plan_leaves.append((d, key))
      elif _static(value):
        constants.append((key, value))
      else:
        raise UnsupportedError(f"unsupported torch module attribute {key}: {type(value).__qualname__}")
    for values in (module._parameters, module._buffers):
      for key, value in values.items():
        children[key] = None if value is None else len(leaves)
        if value is not None:
          leaves.append(value)
          if rec_plan:
            plan_leaves.append((values, key))
    modules = {
      k: None
      if v is None
      else _layout(
        v,
        leaves,
        active,
        check_global=False,
        plan_submods=plan_submods,
        plan_seen=plan_seen,
        plan_leaves=plan_leaves,
      )
      for k, v in module._modules.items()
    }
    if type(module) is torch.nn.ModuleList:
      return tuple(modules.values())
    if type(module) is torch.nn.ModuleDict:
      return _DictState(tuple(modules.keys()), tuple(modules.values()))
    if type(module).forward is torch.nn.Sequential.forward:
      children["layers"] = tuple(modules.values())
    else:
      children.update(modules)
    cls = _record_class(type(module), tuple(children), tuple(constants))
    return _State(cls, tuple(children.values()))
  finally:
    active.remove(id(module))


def _array_outputs(value):
  if isinstance(value, Tensor):
    return value.values
  if isinstance(value, tuple):
    return tuple(x.values for x in value)
  raise UnsupportedError("compiled torch forward must return a tensor or flat tensor tuple")


def from_module(module):
  """Expose a module as a functional parameter/buffer tree for staged array code."""
  from .torch import from_torch

  leaves = []
  layout = _layout(module, leaves, set())
  return _build(layout, tuple(from_torch(x).values for x in leaves))


def _invoke(el, schema, leaves):
  state = _build(schema.layout, leaves)
  dyn_tensors = tuple(Tensor(x) for x in leaves[schema.parameter_count :])
  pos_args = [dyn_tensors[idx] if kind == "t" else el.lift(val) for kind, idx, val in schema.pos_spec]
  kw_args = {name: (dyn_tensors[idx] if kind == "t" else el.lift(val)) for name, (kind, idx, val) in schema.kw_spec}
  result = el.call(state, pos_args, kw_args)
  return _array_outputs(result)


_invoke_module = LibFunction("torch_module_forward", _invoke)


@functools.lru_cache(maxsize=128)
def _operation(layout, parameter_count, pos_spec, kw_spec, options):
  from .api import jit

  schema = type(
    "ForwardSchema",
    (),
    dict(layout=layout, parameter_count=parameter_count, pos_spec=pos_spec, kw_spec=kw_spec),
  )

  def forward(*leaves):
    return _invoke_module(schema, leaves)

  return torch_op(jit(forward, **dict(options)))


def compile_module(module, **options):
  """Compile one source forward and propagate gradients to its real parameters.

  Supports positional and keyword ``torch.Tensor`` inputs alongside static
  non-tensor arguments (``None``, ``bool``, ``int``, ``float``, ``str``, or
  tuples of static values).
  """
  import torch
  from torch.nn.modules import module as nn_module

  options_key = tuple(sorted(options.items()))
  default_backend = options.get("backend")
  tensor_cls = torch.Tensor
  cached_plan: _ModulePlan | None = None
  op_cache: dict[tuple, object] = {}

  @functools.wraps(module.forward)
  def apply(*args, **kwargs):
    nonlocal cached_plan
    backend = kwargs.pop("_backend", default_backend) if kwargs else default_backend
    if backend == "python":
      return module(*args, **kwargs)
    if "forward" in vars(module):
      raise UnsupportedError("instance-level torch forward replacement is unsupported")
    _check_global_hooks(nn_module)
    tensors = []
    if cached_plan is not None and _extract_from_plan(cached_plan, tensors, tensor_cls):
      layout = cached_plan.layout
      count = cached_plan.count
    else:
      tensors.clear()
      plan_submods: list = []
      plan_leaves: list = []
      layout = _layout(
        module,
        tensors,
        set(),
        check_global=False,
        plan_submods=plan_submods,
        plan_seen=set(),
        plan_leaves=plan_leaves,
      )
      count = len(tensors)
      if all(item is not None for item in plan_submods):
        cached_plan = _ModulePlan(layout, count, tuple(plan_submods), tuple(plan_leaves))
      else:
        cached_plan = None
      op_cache.clear()

    pos_spec = []
    dyn_idx = 0
    for arg in args:
      if isinstance(arg, tensor_cls):
        pos_spec.append(("t", dyn_idx, None))
        tensors.append(arg)
        dyn_idx += 1
      elif _static(arg):
        pos_spec.append(("s", -1, arg))
      else:
        raise UnsupportedError(
          f"compiled torch modules require tensor or static arguments, got {type(arg).__qualname__}"
        )

    kw_spec = []
    if kwargs:
      for name, val in kwargs.items():
        if isinstance(val, tensor_cls):
          kw_spec.append((name, ("t", dyn_idx, None)))
          tensors.append(val)
          dyn_idx += 1
        elif _static(val):
          kw_spec.append((name, ("s", -1, val)))
        else:
          raise UnsupportedError(
            f"compiled torch modules require tensor or static keyword arguments, got {name}={type(val).__qualname__}"
          )

    if not tensors:
      raise UnsupportedError("compiled torch modules require at least one tensor parameter or argument")
    device = tensors[0].device.type
    if backend not in (None, "auto", "cuda" if device == "cuda" else "multicore"):
      raise UnsupportedError(f"torch module backend {backend!r} does not match the {device} tensor backend")
    call_key = (tuple(pos_spec), tuple(kw_spec))
    op = op_cache.get(call_key)
    if op is None:
      op = _operation(layout, count, call_key[0], call_key[1], options_key)
      op_cache[call_key] = op
    return op(*tensors)

  return apply
