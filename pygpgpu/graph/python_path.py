# The python backend of a @graph: the body run as written, as the oracle.
#
# The serial run is what every device backend must agree with, so it runs the
# body EXACTLY as python does: the statements compile inside a synthetic
# function (a body `return` is a python statement -- a module-level `exec`
# cannot carry one), the graph's own parameters and the kernels the body
# names are that function's parameters (a kernel defined AFTER the graph, a
# test-local one, resolves this way -- an exec-globals lookup cannot), and
# the launches inside are the interpreter's `["python"]` brackets. The tokens
# are real futures, so `wait`/`result` block and a `with` joins.
from __future__ import annotations

import ast
from types import CodeType, FunctionType
from typing import Callable, Dict, List, Tuple, cast

from ..futures import Future
from ..kernel.translator.source_text import parse_kernel_body


def compile_body(raw_func: FunctionType, names: List[str]) -> CodeType:
    """The body compiled INSIDE a synthetic function spelled with `names`.

    A module-level `exec` cannot carry a `return` ("'return' outside
    function"), but the graph's body is a FUNCTION body -- a body `return`
    is exactly how the author answers the call's values. The synthetic
    function's parameters are `names` (a method graph's receiver name first,
    then the graph's own parameters, the kernels the body calls, and the
    body's creations, in that order): every name the body reads as a local
    is one of them, bound positionally by `run_body` -- the receiver from
    the call's instance, the parameters from the call.
    """
    statements: List[ast.stmt] = _function_body(parse_kernel_body(raw_func))
    args: ast.arguments = ast.arguments(
        posonlyargs=[],
        args=[ast.arg(arg=name) for name in names],
        kwonlyargs=[], kw_defaults=[], defaults=[])
    function_def: ast.FunctionDef = ast.FunctionDef(
        name="_graph_body", args=args,
        body=statements, decorator_list=[],
        returns=None, type_comment=None, type_params=[])
    module: ast.Module = ast.Module(body=[function_def], type_ignores=[])
    ast.fix_missing_locations(module)
    filename: str = getattr(raw_func.__code__, "co_filename", "<graph>")
    return compile(module, filename, "exec")


def _function_body(tree: ast.Module) -> List[ast.stmt]:
    definition: ast.stmt = tree.body[0]
    if isinstance(definition, (ast.FunctionDef, ast.AsyncFunctionDef)):
        return definition.body
    return tree.body


def run_body(raw_func: FunctionType, code: CodeType, names: List[str],
             bound: Tuple[object, ...], python_kernels: List[object],
             created_arrays: List[object]) -> object:
    """One serial run of the body: the compiled function, called with its names' values.

    `bound` is the call's positional values (the graph's own parameters, in
    the graph's order), `python_kernels` the `["python"]` bracket of every
    kernel the body names, and `created_arrays` a fresh numpy array per body
    creation -- all in the same order `compile_body` spelled them. The
    function's return -- a body `return`'s own value, or None -- IS the
    call's answer, which is what the device path's plan-carried
    `returned_params` rebuild.
    """
    scope: Dict[str, object] = {}
    exec(code, getattr(raw_func, "__globals__", {}),
         scope)  # noqa: S102 - the graph body itself
    body_function: object = scope["_graph_body"]
    callable_body = cast("Callable[..., object]", body_function)
    return callable_body(*bound, *python_kernels, *created_arrays)


def launch_body(raw_func: FunctionType, code: CodeType, names: List[str],
                bound: Tuple[object, ...], python_kernels: List[object],
                created_arrays: List[object]) -> Future:
    """The serial run on the interpreter's worker pool, answering a Future."""
    from ..kernel.python_backend.frame import _pool

    future: Future = Future()

    def run() -> None:
        try:
            future.set_result(run_body(raw_func, code, names, bound,
                                       python_kernels, created_arrays))
        except BaseException as error:
            future.set_exception(error)

    _pool().submit(run)
    return future
