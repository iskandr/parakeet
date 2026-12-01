"""Stage a native PyTorch module's forward with its current tensor leaves."""

from __future__ import annotations

import functools
import inspect
from dataclasses import dataclass, make_dataclass

from .errors import UnsupportedError
from .lib.adverbs import LibFunction
from .torch import Tensor, torch_op


def _sequential(self, input):
  for layer in self.layers:
    input = layer(input)
  return input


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
  forward = _sequential if cls.forward is torch.nn.Sequential.forward else cls.forward
  namespace.update(__parakeet_record__=True, __call__=forward, forward=forward)
  return make_dataclass(cls.__name__ + "State", field_names, namespace=namespace, eq=False, frozen=True)


@dataclass(frozen=True)
class _State:
  cls: type
  children: tuple

  def build(self, leaves):
    fields = tuple(_build(c, leaves) for c in self.children)
    return self.cls(*fields)


def _build(node, leaves):
  if isinstance(node, _State):
    return node.build(leaves)
  if isinstance(node, tuple):
    return tuple(_build(c, leaves) for c in node)
  return None if node is None else Tensor(leaves[node])


def _static(value):
  return (
    value is None
    or type(value) in (int, bool, float, str)
    or isinstance(value, tuple)
    and all(_static(x) for x in value)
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
  args = tuple(Tensor(x) for x in leaves[schema.parameter_count :])
  pos = len(args) - len(schema.arg_names)
  result = el.call(state, list(args[:pos]), dict(zip(schema.arg_names, args[pos:], strict=True)))
  return _array_outputs(result)


_invoke_module = LibFunction("torch_module_forward", _invoke)


@functools.lru_cache(maxsize=128)
def _operation(layout, parameter_count, arg_names, options):
  from .api import jit

  schema = type("ForwardSchema", (), dict(layout=layout, parameter_count=parameter_count, arg_names=arg_names))

  def forward(*leaves):
    return _invoke_module(schema, leaves)

  return torch_op(jit(forward, **dict(options)))


def compile_module(module, **options):
  """Compile one source forward and propagate gradients to its real parameters."""
  import torch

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
    tensors.extend((*args, *kwargs.values()))
    if not tensors or any(not isinstance(x, torch.Tensor) for x in tensors):
      raise UnsupportedError("compiled torch modules require tensor arguments")
    device = tensors[0].device.type
    if backend not in (None, "auto", "cuda" if device == "cuda" else "multicore"):
      raise UnsupportedError(f"torch module backend {backend!r} does not match the {device} tensor backend")
    return _operation(layout, count, tuple(kwargs), tuple(sorted(options.items())))(*tensors)

  return apply
