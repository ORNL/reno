"""Tests for string parsing."""

import pytest

from reno import ops, parser
from reno.components import Distribution, Flow, Scalar, Stock, Variable
from reno.model import Model

import reno as r


@pytest.mark.parametrize(
    "string,expected,expected_type",
    [
        ("5.0", 5.0, float),
        (" 5.0", 5.0, float),
        ("5.0 ", 5.0, float),
        (" 5.0 ", 5.0, float),
        ("13", 13, int),
        (" 13", 13, int),
        (" 13 ", 13, int),
        ("10", 10, int),
        ("something", "something", str),
    ],
)
def test_int_float_parsing(string, expected, expected_type):
    val = parser.parse_value(string)
    assert isinstance(val, expected_type)
    assert val == expected


@pytest.mark.parametrize(
    "string,expected_args,expected_kwargs",
    [
        ("Normal(5.0, 10)", [5.0, 10], {}),
        ("Normal(5.0, std=10)", [5.0], {"std": 10}),
        ("Normal(5.0, std =13.2)", [5.0], {"std": 13.2}),
        ("Scalar(1.0)", [1.0], {}),
        ("Scalar([1.0, 6.0, 2.0])", [[1.0, 6.0, 2.0]], {}),
        ("Normal(Scalar(5.0), Scalar(10.0))", [Scalar(5.0), Scalar(10.0)], {}),
        ("Normal(Scalar(5.0), 10.0)", [Scalar(5.0), 10.0], {}),
        ("Normal(Scalar(5.0), std=Scalar(10.0))", [Scalar(5.0)], {"std": Scalar(10.0)}),
        ("Normal(Scalar(5.0), 10.0, False)", [Scalar(5.0), 10.0, False], {}),
        ("Categorical([0.5, 0.5], False, False)", [[0.5, 0.5], False, False], {}),
    ],
)
def test_param_parsing(string, expected_args, expected_kwargs):
    args, kwargs, *_ = parser.parse_function_args(string)
    for i, arg in enumerate(args):
        if isinstance(arg, Scalar):
            assert arg.value == expected_args[i].value
        else:
            assert arg == expected_args[i]
    for kw, arg in kwargs.items():
        if isinstance(arg, Scalar):
            assert arg.value == expected_kwargs[kw].value
        else:
            assert arg == expected_kwargs[kw]
    # assert args == expected_args
    # assert kwargs == expected_kwargs


def test_full_op_parse():
    out = parser.parse_class_or_scalar(" Normal(5.0, std =13.2)")
    assert isinstance(out, ops.Normal)
    assert out.sub_equation_parts[0].value == 5.0
    assert out.sub_equation_parts[1].value == 13.2


def test_full_scalar_parse():
    """Parsing an explicit Scalar shouldn't result in Scalar(Scalar)"""
    out = parser.parse("Scalar(3)")
    print(out)
    assert not isinstance(out.value, Scalar)
    assert out.value == 3


def test_full_assignment_op_parse():
    out = parser.parse(" (= (= Scalar(5.0)))")
    assert isinstance(out, ops.assign)


def test_blank_parse():
    assert parser.parse_class_or_scalar(" ") is None


@pytest.mark.parametrize(
    "string,expected_name,expected_args",
    [
        ("(+ 5 3)", "+", ["5", "3"]),
        ("(+ (5 3))", "+", ["(5 3)"]),
        ("(+ (5) 3)", "+", ["(5)", "3"]),
        ("(+ ((5)) 3)", "+", ["((5))", "3"]),
        ("(+ 'thing' 3)", "+", ["'thing'", "3"]),
        ("(+ (+ 2 'thing') 3)", "+", ["(+ 2 'thing')", "3"]),
        ("+ 5 3", "+", ["5", "3"]),
        ("+ 5 (+ 3 6)", "+", ["5", "(+ 3 6)"]),
        ("(+ 5 (+ 3 6))", "+", ["5", "(+ 3 6)"]),
        ("(= Scalar(5.0))", "=", ["Scalar(5.0)"]),
        ("(= (= Scalar(5.0)))", "=", ["(= Scalar(5.0))"]),
    ],
)
def test_prefix_op_str(string, expected_name, expected_args):
    """We should be able to separate out arguments in raw strings
    of prefix syntax."""
    name, args = parser.parse_op_str(string)

    assert name == name
    assert args == expected_args


@pytest.mark.parametrize(
    "string,expected_result",
    [
        ("(+ 5 3)", 8),
        ("(+ (- 5 2) 3)", 6),
        ("(+ (- 5 (maximum 3 4)) (minimum 2 1))", 2),
    ],
)
def test_prefix_parsing_math(string, expected_result):
    """Basic math operations should parse and evaluate correctly."""
    op = parser.parse(string)
    assert op.eval(0) == expected_result


def test_prefix_parsing_w_resolution():
    """References should correctly resolve during prefix parsing."""
    v = Variable(Scalar(2))
    v.name = "v"
    v.populate(1)

    op = parser.parse("(+ 3 'v')", {"v": v})
    assert op.eval(0) == 5


def test_prefix_parsing_w_piecewise_example():
    m = Model()
    m.decision = Variable(ops.Bernoulli(0.5))
    m.f = Flow(
        r.piecewise(
            [Scalar(100), Scalar(0)],
            [ops.eq(m.decision, Scalar(1)), ops.eq(m.decision, Scalar(0))],
        )
    )
    m.s = Stock()
    m.s += m.f

    p_op = parser.parse(str(m.f.eq), {r.qual_name(): r for r in m.all_refs()})
    assert len(p_op.conditions) == 2
    assert len(p_op.equations) == 2

    assert m.decision in p_op.conditions[0].seek_refs()


def test_prefix_mixed_classsyntax():
    """The distribution reprs are formatted like python functions, parsing
    should handle this appropriately."""
    op = parser.parse(str(ops.sum(ops.Bernoulli(0.5))))
    assert isinstance(op.sub_equation_parts[0], Distribution)


def test_parse_multiple_arrays():
    """An op with multiple array parameters shouldn't get mixed up."""
    m = Model()
    m.v = Variable()
    op_str = str(
        ops.interpolate(
            m.v,
            # Scalar([1.0, 2.0, 3.0]),
            # Scalar([2.0, 3.0, 4.0]))
            Scalar([0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0]),
            Scalar([0.05, 0.105, 0.225, 0.36, 0.54, 0.84, 1.24, 2.36, 3.34, 3.86, 4.0]),
        )
    )
    print(op_str)
    op = parser.parse(op_str, refs={"v": m.v})

    assert isinstance(op, ops.interpolate)
    assert (
        op.sub_equation_parts[1].value
        == [0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0]
    ).all()


def test_to_string_of_array():
    """Arrays in arguments in string outputs need to have commas, which numpy leaves out by default."""
    m = Model()
    m.v1 = Variable(ops.Categorical([0.5, 0.5], False, False))

    assert str(m.v1.eq) == "Categorical([0.5, 0.5], False, False)"


def test_parse_component_with_array_arg():
    """An op that contains an array should correctly parse back in, commas and all."""

    m = Model()
    m.v1 = Variable(ops.Categorical([0.5, 0.5], False, False))

    op = parser.parse(str(m.v1.eq), {})
    assert isinstance(op, ops.Categorical)
    assert (op.sub_equation_parts[0].value == m.v1.eq.sub_equation_parts[0].value).all()


def test_parse_ref_nested_in_classyntax():
    """Using references (e.g. variables) inside e.g. distributions, should
    correctly parse out from the strings."""
    m = Model()
    m.a = Variable(3)
    m.b = Variable(ops.Normal(m.a))

    m()

    print(m.to_dict())
    m2 = Model.from_dict(m.to_dict())
    print(m2.b.eq)
    print(m2.a.eq)
    print(m.a.eq)
    m2()
