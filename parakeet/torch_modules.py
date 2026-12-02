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


def _layout(module, leaves, active):
  import torch
  from torch.nn.modules import module as nn_module

  if id(module) in active:
    raise UnsupportedError("cyclic torch.nn.Module hierarchy")
  if any(
    getattr(module, name, None)
    for name in ("_forward_hooks", "_forward_pre_hooks", "_backward_hooks", "_backward_pre_hooks")
  ) or any(
    getattr(nn_module, name, None)
    for name in (
      "_global_forward_hooks",
      "_global_forward_pre_hooks",
      "_global_backward_hooks",
      "_global_backward_pre_hooks",
    )
  ):
    raise UnsupportedError("torch module hooks cannot execute inside compiled forward")
  active.add(id(module))
  try:
    if type(module) is torch.nn.ParameterList:
      param_leaves = []
      for p in module._parameters.values():
        if p is None:
          param_leaves.append(None)
        else:
          param_leaves.append(len(leaves))
          leaves.append(p)
      return tuple(param_leaves)
    if type(module) is torch.nn.ParameterDict:
      pkeys = tuple(module._parameters.keys())
      pvals = []
      for p in module._parameters.values():
        if p is None:
          pvals.append(None)
        else:
          pvals.append(len(leaves))
          leaves.append(p)
      return _DictState(pkeys, tuple(pvals))

    # remove_duplicate=False preserves all names including tied parameters.
    # Autograd accumulates the adjoints when a tensor appears at multiple inputs.
    children = {}
    constants = []
    for key, value in vars(module).items():
      if key.startswith("_"):
        continue
      if isinstance(value, torch.Tensor):
        children[key] = len(leaves)
        leaves.append(value)
      elif _static(value):
        constants.append((key, value))
      else:
        raise UnsupportedError(f"unsupported torch module attribute {key}: {type(value).__qualname__}")
    for values in (module._parameters, module._buffers):
      for key, value in values.items():
        children[key] = None if value is None else len(leaves)
        if value is not None:
          leaves.append(value)
    modules = {k: None if v is None else _layout(v, leaves, active) for k, v in module._modules.items()}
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

  options_key = tuple(sorted(options.items()))

  @functools.wraps(module.forward)
  def apply(*args, **kwargs):
    backend = kwargs.pop("_backend", options.get("backend"))
    if backend == "python":
      return module(*args, **kwargs)
    if "forward" in vars(module):
      raise UnsupportedError("instance-level torch forward replacement is unsupported")
    tensors = []
    layout = _layout(module, tensors, set())
    count = len(tensors)

    pos_spec = []
    dyn_idx = 0
    for arg in args:
      if isinstance(arg, torch.Tensor):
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
    for name, val in kwargs.items():
      if isinstance(val, torch.Tensor):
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
    return _operation(layout, count, tuple(pos_spec), tuple(kw_spec), options_key)(*tensors)

  return apply
