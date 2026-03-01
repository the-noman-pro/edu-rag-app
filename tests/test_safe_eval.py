"""Tests for the safe math evaluator — workflow/nodes/safe_eval.py."""

import pytest
from workflow.nodes.safe_eval import safe_eval


class TestBasicArithmetic:
    def test_addition(self):
        assert safe_eval("2 + 3") == 5

    def test_subtraction(self):
        assert safe_eval("10 - 4") == 6

    def test_multiplication(self):
        assert safe_eval("6 * 7") == 42

    def test_division(self):
        assert safe_eval("10 / 4") == 2.5

    def test_floor_division(self):
        assert safe_eval("10 // 3") == 3

    def test_exponentiation(self):
        assert safe_eval("2 ** 10") == 1024

    def test_modulo(self):
        assert safe_eval("10 % 3") == 1

    def test_unary_negation(self):
        assert safe_eval("-5 + 3") == -2

    def test_unary_positive(self):
        assert safe_eval("+5") == 5


class TestPrecedence:
    def test_precedence_mul_before_add(self):
        assert safe_eval("2 + 3 * 4") == 14

    def test_parentheses_override(self):
        assert safe_eval("(2 + 3) * 4") == 20

    def test_nested_parentheses(self):
        assert safe_eval("((2 + 3) * (4 - 1))") == 15

    def test_complex_expression(self):
        assert safe_eval("2 ** 3 + 4 * 5 - 10 / 2") == 23.0


class TestEdgeCases:
    def test_zero(self):
        assert safe_eval("0") == 0

    def test_large_number(self):
        assert safe_eval("999999999 + 1") == 1000000000

    def test_float_literal(self):
        assert safe_eval("3.14") == 3.14

    def test_float_arithmetic(self):
        assert abs(safe_eval("0.1 + 0.2") - 0.3) < 1e-9

    def test_negative_result(self):
        assert safe_eval("3 - 10") == -7

    def test_whitespace_handling(self):
        assert safe_eval("  2 + 3  ") == 5

    def test_division_by_zero_raises(self):
        with pytest.raises(ZeroDivisionError):
            safe_eval("1 / 0")


class TestSecurity:
    def test_rejects_import(self):
        with pytest.raises(ValueError, match="Unsupported"):
            safe_eval('__import__("os")')

    def test_rejects_function_call(self):
        with pytest.raises(ValueError, match="Unsupported"):
            safe_eval("print(1)")

    def test_rejects_attribute_access(self):
        with pytest.raises(ValueError, match="Unsupported"):
            safe_eval("().__class__")

    def test_rejects_string_literal(self):
        with pytest.raises(ValueError, match="Unsupported"):
            safe_eval('"hello"')

    def test_rejects_list_comprehension(self):
        with pytest.raises(ValueError):
            safe_eval("[x for x in range(10)]")

    def test_rejects_empty_string(self):
        with pytest.raises(ValueError, match="Invalid expression"):
            safe_eval("")

    def test_rejects_nonsense(self):
        with pytest.raises(ValueError):
            safe_eval("abc + def")

    def test_rejects_system_command(self):
        with pytest.raises(ValueError):
            safe_eval("__import__('os').system('whoami')")
