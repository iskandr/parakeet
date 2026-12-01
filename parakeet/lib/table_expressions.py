"""Elaborate static column expressions in a lexical environment of columns and explicit locals."""

import ast
import io
import tokenize

from ..errors import StaticValueError, TypeInferenceError, UnsupportedError
from ..ndtypes import Bool
from ..syntax.values import ArrayVal
from .core import register


def _tokens(expr):
  tokens = list(tokenize.generate_tokens(io.StringIO(expr).readline))
  names = {t.string for t in tokens if t.type == tokenize.NAME}
  locals_ = {}
  output = []
  it = iter(tokens)
  for t in it:
    if t.type == tokenize.OP and t.string == "@":
      name = next(it)
      if name.type != tokenize.NAME:
        raise UnsupportedError("expected a local variable name after @")
      alias = "_local_" + name.string
      while alias in names or alias in locals_:
        alias = "_" + alias
      locals_[alias] = name.string
      output.append((tokenize.NAME, alias))
    elif t.type == tokenize.OP and t.string in ("&", "|"):
      # pandas gives these operators the precedence of 'and' and 'or'.
      output.append((tokenize.NAME, "and" if t.string == "&" else "or"))
    else:
      output.append((t.type, t.string))
  return tokenize.untokenize(output), locals_


class _VectorExpression(ast.NodeTransformer):
  """Limit the grammar to pure expressions before expanding elementwise comparisons."""

  def generic_visit(self, node):
    if not isinstance(
      node,
      (
        ast.BinOp,
        ast.UnaryOp,
        ast.Name,
        ast.Constant,
        ast.Load,
        ast.Add,
        ast.Sub,
        ast.Mult,
        ast.Div,
        ast.FloorDiv,
        ast.Mod,
        ast.Pow,
        ast.USub,
        ast.UAdd,
        ast.Invert,
        ast.Eq,
        ast.NotEq,
        ast.Lt,
        ast.LtE,
        ast.Gt,
        ast.GtE,
      ),
    ):
      raise UnsupportedError(f"unsupported column expression syntax: {type(node).__name__}")
    return super().generic_visit(node)

  def visit_BoolOp(self, node):
    combine = ast.BitAnd if isinstance(node.op, ast.And) else ast.BitOr
    result, *rest = map(self.visit, node.values)
    for term in rest:
      result = ast.BinOp(result, combine(), term)
    return result

  def visit_Compare(self, node):
    left = self.visit(node.left)
    parts = []
    for op, right in zip(node.ops, node.comparators, strict=True):
      right = self.visit(right)
      parts.append(ast.Compare(left, [self.visit(op)], [right]))
      left = right
    result, *rest = parts
    for term in rest:
      result = ast.BinOp(result, ast.BitAnd(), term)
    return result

  def visit_UnaryOp(self, node):
    if isinstance(node.op, ast.Not):
      return ast.UnaryOp(ast.Invert(), self.visit(node.operand))
    return self.generic_visit(node)


def _expression(el, frame, expr, assignment):
  if not isinstance(expr, str):
    raise el.error(StaticValueError, "column expression must be a compile-time string")
  try:
    source, locals_ = _tokens(expr)
    (statement,) = ast.parse(source.strip()).body
  except (SyntaxError, tokenize.TokenError, ValueError, StopIteration) as exc:
    raise el.error(UnsupportedError, "expected one column expression") from exc
  name = None
  if (
    assignment
    and isinstance(statement, ast.Assign)
    and len(statement.targets) == 1
    and isinstance(statement.targets[0], ast.Name)
  ):
    name = statement.targets[0].id
    if name in locals_:
      raise el.error(UnsupportedError, "column expressions cannot assign to a caller variable")
  elif not isinstance(statement, ast.Expr):
    raise el.error(UnsupportedError, "expected a column expression")
  body = ast.fix_missing_locations(_VectorExpression().visit(statement.value))
  bindings = {}
  columns = el.getattr(frame, "columns")
  for key in dict.fromkeys(n.id for n in ast.walk(body) if isinstance(n, ast.Name)):
    if key in locals_:
      bindings[key] = el.load_name(locals_[key])
    elif key in columns:
      bindings[key] = el.subscript(frame, key)
    else:
      raise el.error(TypeInferenceError, f"unknown column {key!r} in expression")
  # The original caller frame supplies locations and explicit @locals. Publish column
  # bindings only for the lifetime of this pure expression.
  previous = el.frame.env
  el.frame.env = {**previous, **bindings}
  try:
    value = el.eval(body)
  finally:
    el.frame.env = previous
  return value if name is None else el.call(el.getattr(frame, "_pk_setitem"), [name, value])


def register_expressions(frame_type, series_type, masked_type):
  @register(frame_type.eval)
  def eval_columns(el, self, expr):
    return _expression(el, self, expr, assignment=True)

  @register(frame_type.query)
  def query_columns(el, self, expr):
    mask = _expression(el, self, expr, assignment=False)
    data = mask.values if isinstance(mask, series_type) else mask
    if isinstance(data, masked_type):
      data = data.data
    if not isinstance(data, ArrayVal) or data.elt is not Bool or data.rank != 1:
      raise el.error(UnsupportedError, "query requires a one-dimensional boolean row mask")
    return el.subscript(self, mask)
