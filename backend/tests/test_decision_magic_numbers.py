import ast
from pathlib import Path

GENERATOR_PATH = Path(__file__).resolve().parents[1] / "app" / "engines" / "signals" / "generator.py"
ALLOWED_LITERALS = {0, 1, 2, 0.0, 0.5, 1.0, 100.0, -100.0}


def test_no_unexplained_numeric_literals_in_signal_generator_decision_block() -> None:
    """Fail if new magic numbers (weights, biases, thresholds) are introduced in generator.py."""
    source = GENERATOR_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source)

    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "generate":
            # Check body statements up to the threshold comparison (first 40 lines of generate body)
            for stmt in node.body:
                for child in ast.walk(stmt):
                    if isinstance(child, ast.Constant) and isinstance(child.value, (int, float)):
                        if getattr(child, "lineno", 0) <= node.lineno + 55:
                            assert child.value in ALLOWED_LITERALS, (
                                f"Unexplained numeric literal {child.value!r} at line {child.lineno} in generator.py; "
                                "move decision weights/biases/thresholds to Settings."
                            )
