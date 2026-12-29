"""MCP server providing safe AST-evaluated arithmetic and unit conversion."""

from __future__ import annotations

import ast
import math
import operator
from typing import Any, Callable

from mcp.server.mcpserver import MCPServer

mcp = MCPServer("calculator", instructions="Safe arithmetic evaluation and unit conversions.")

_BINARY_OPS: dict[type[ast.operator], Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_UNARY_OPS: dict[type[ast.unaryop], Callable[[float], float]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

_ALLOWED_FUNCS: dict[str, Callable[..., float]] = {
    "abs": abs,
    "round": round,
    "min": min,
    "max": max,
    "sqrt": math.sqrt,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "log": math.log,
    "log10": math.log10,
    "exp": math.exp,
    "ceil": math.ceil,
    "floor": math.floor,
    "pow": math.pow,
}

_ALLOWED_CONSTANTS: dict[str, float] = {
    "pi": math.pi,
    "e": math.e,
    "tau": math.tau,
}

_MAX_EXPONENT = 1000


def _eval_node(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return float(node.value)
    if isinstance(node, ast.Name) and node.id in _ALLOWED_CONSTANTS:
        return _ALLOWED_CONSTANTS[node.id]
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY_OPS:
        left = _eval_node(node.left)
        right = _eval_node(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > _MAX_EXPONENT:
            raise ValueError(f"Exponent {right} exceeds maximum allowed magnitude ({_MAX_EXPONENT}).")
        return float(_BINARY_OPS[type(node.op)](left, right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return float(_UNARY_OPS[type(node.op)](_eval_node(node.operand)))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        func = _ALLOWED_FUNCS.get(node.func.id)
        if func is None:
            raise ValueError(f"Unsupported function: '{node.func.id}'")
        if node.keywords:
            raise ValueError("Keyword arguments are not supported in expressions.")
        args = [_eval_node(arg) for arg in node.args]
        return float(func(*args))
    raise ValueError(f"Unsupported expression construct: {type(node).__name__}")


# Conversion factors to a category base unit.
_UNIT_CATEGORIES: dict[str, dict[str, float]] = {
    "length": {
        "m": 1.0,
        "km": 1000.0,
        "cm": 0.01,
        "mm": 0.001,
        "in": 0.0254,
        "ft": 0.3048,
        "yd": 0.9144,
        "mi": 1609.344,
    },
    "mass": {
        "kg": 1.0,
        "g": 0.001,
        "mg": 1e-6,
        "lb": 0.45359237,
        "oz": 0.028349523125,
    },
    "volume": {
        "l": 1.0,
        "ml": 0.001,
        "gal": 3.785411784,
        "qt": 0.946352946,
        "cup": 0.2365882365,
    },
    "time": {
        "s": 1.0,
        "ms": 0.001,
        "min": 60.0,
        "h": 3600.0,
        "day": 86400.0,
    },
    "data": {
        "b": 1.0,
        "kb": 1024.0,
        "mb": 1024.0**2,
        "gb": 1024.0**3,
        "tb": 1024.0**4,
    },
}

_UNIT_ALIASES: dict[str, str] = {
    "meter": "m", "meters": "m", "kilometer": "km", "kilometers": "km",
    "centimeter": "cm", "millimeter": "mm", "inch": "in", "inches": "in",
    "foot": "ft", "feet": "ft", "yard": "yd", "yards": "yd", "mile": "mi", "miles": "mi",
    "kilogram": "kg", "kilograms": "kg", "gram": "g", "grams": "g",
    "milligram": "mg", "pound": "lb", "pounds": "lb", "lbs": "lb", "ounce": "oz", "ounces": "oz",
    "liter": "l", "liters": "l", "litre": "l", "milliliter": "ml", "gallon": "gal", "gallons": "gal",
    "second": "s", "seconds": "s", "sec": "s", "minute": "min", "minutes": "min",
    "hour": "h", "hours": "h", "hr": "h", "days": "day",
    "byte": "b", "bytes": "b", "kilobyte": "kb", "megabyte": "mb", "gigabyte": "gb", "terabyte": "tb",
    "celsius": "c", "fahrenheit": "f", "kelvin": "k",
}


def _norm_unit(unit: str) -> str:
    key = unit.strip().lower()
    return _UNIT_ALIASES.get(key, key)


def _convert_temp(value: float, src: str, dst: str) -> float:
    if src == "c":
        kelvin = value + 273.15
    elif src == "f":
        kelvin = (value - 32.0) * 5.0 / 9.0 + 273.15
    elif src == "k":
        kelvin = value
    else:
        raise ValueError(f"Unsupported temperature unit: '{src}'")

    if dst == "c":
        return kelvin - 273.15
    if dst == "f":
        return (kelvin - 273.15) * 9.0 / 5.0 + 32.0
    if dst == "k":
        return kelvin
    raise ValueError(f"Unsupported temperature unit: '{dst}'")


@mcp.tool()
def calculate(expression: str) -> dict[str, Any]:
    """Evaluate a mathematical expression safely (no eval). Supports + - * / // % **, parentheses, pi, e, and common math functions."""
    expr = expression.strip()
    if not expr:
        raise ValueError("Expression must not be empty.")
    if len(expr) > 500:
        raise ValueError("Expression exceeds maximum length of 500 characters.")
    tree = ast.parse(expr, mode="eval")
    result = _eval_node(tree)
    if not math.isfinite(result):
        raise ValueError(f"Result is not finite: {result}")
    return {"expression": expr, "result": result}


@mcp.tool()
def convert_units(value: float, from_unit: str, to_unit: str) -> dict[str, Any]:
    """Convert a numeric value between compatible units (length, mass, volume, time, data, temperature)."""
    src = _norm_unit(from_unit)
    dst = _norm_unit(to_unit)

    if src in ("c", "f", "k") and dst in ("c", "f", "k"):
        converted = _convert_temp(value, src, dst)
        return {"value": value, "from_unit": src, "to_unit": dst, "result": converted}

    for category, factors in _UNIT_CATEGORIES.items():
        if src in factors and dst in factors:
            base = value * factors[src]
            converted = base / factors[dst]
            return {
                "value": value,
                "from_unit": src,
                "to_unit": dst,
                "category": category,
                "result": converted,
            }

    raise ValueError(f"Cannot convert from '{from_unit}' to '{to_unit}'.")


if __name__ == "__main__":
    mcp.run(transport="stdio")
