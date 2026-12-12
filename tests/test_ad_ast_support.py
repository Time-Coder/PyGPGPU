"""The AD expression vocabulary survives `copy.deepcopy` on every interpreter.

`pygpgpu.ad.ast_support` builds adjoint expressions as `ast` subclasses that carry
python's operators (`a * a`, `(u <= v)`), and the transforms deep-copy those nodes
when they graft a partial onto their own tree. `copy.deepcopy` reconstructs an
`ast` subclass through `__reduce_ex__`, which on CPython 3.12 answers
`(_BinOpE, ())` -- an EMPTY argument tuple -- and then restores `__dict__`. A
required-parameter `__init__` therefore made every deep copy raise

    TypeError: _BinOpE.__init__() missing 3 required positional arguments

and the whole AD suite failed on the 3.12 CI cells (113 tests) while 3.13+ never
reached the constructor and stayed green. The parameters are optional now, and
these tests pin the reconstruction on whatever interpreter runs them -- the
failure reproduces on 3.12 only, which is exactly why a guard that runs
everywhere is the honest one.
"""
from __future__ import annotations

import ast
import copy

import pytest

from pygpgpu.ad import ast_support


@pytest.mark.parametrize("node", [
    pytest.param(ast_support.binop(ast.Mult(), ast.Constant(value=2), ast.Constant(value=3)),
                 id="binop"),
    pytest.param(ast_support.negate(ast.Constant(value=1.5)), id="unaryop"),
    pytest.param(ast_support._CompareE([ast.Lt()], ast.Constant(value=1),
                                       ast.Constant(value=2)), id="compare"),
],)
def test_an_expression_node_deep_copies(node):
    """The copy answers the same class and the same fields, on every interpreter."""
    rebuilt = copy.deepcopy(node)
    assert type(rebuilt) is type(node)
    assert ast.dump(rebuilt) == ast.dump(node)


def test_a_zero_argument_construction_is_a_legal_ast_node():
    """The shape `__reduce_ex__` uses to rebuild: an empty node, then `__dict__`."""
    for cls in (ast_support._BinOpE, ast_support._UnaryOpE, ast_support._CompareE):
        empty = cls()
        assert isinstance(empty, ast.AST)
    compare = ast_support._CompareE()
    assert compare.comparators == [], "a zero-argument Compare must not carry [None]"


def test_the_operators_still_build_the_same_nodes():
    """The optional parameters did not change what the operators produce."""
    left = ast_support.constant(2)
    right = ast_support.constant(3)
    product = left * right
    assert isinstance(product, ast_support._BinOpE)
    assert isinstance(product.op, ast.Mult)
    negative = -left
    assert isinstance(negative, ast_support._UnaryOpE)
    comparison = left < right
    assert isinstance(comparison, ast_support._CompareE)
    assert len(comparison.comparators) == 1
    assert ast.dump(comparison.comparators[0]) == ast.dump(right)
