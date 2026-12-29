"""AST-based static safety checker for untrusted Python code."""

from __future__ import annotations

import ast
from dataclasses import dataclass, field

DEFAULT_BLOCKED_IMPORTS: frozenset[str] = frozenset(
    {
        "os",
        "subprocess",
        "socket",
        "ssl",
        "urllib",
        "requests",
        "httpx",
        "aiohttp",
        "http",
        "ftplib",
        "smtplib",
        "telnetlib",
        "shutil",
        "ctypes",
        "cffi",
        "multiprocessing",
        "pty",
        "fcntl",
        "signal",
        "importlib",
        "resource",
        "webbrowser",
        "winreg",
    }
)

DEFAULT_BLOCKED_CALLS: frozenset[str] = frozenset(
    {
        "eval",
        "exec",
        "compile",
        "__import__",
        "breakpoint",
        "input",
        "globals",
        "locals",
        "vars",
    }
)

DEFAULT_BLOCKED_DUNDER_ATTRS: frozenset[str] = frozenset(
    {
        "__builtins__",
        "__class__",
        "__bases__",
        "__subclasses__",
        "__mro__",
        "__globals__",
        "__code__",
        "__closure__",
        "__dict__",
        "__import__",
        "__loader__",
        "__spec__",
    }
)

DEFAULT_BLOCKED_QUALIFIED_CALLS: frozenset[str] = frozenset(
    {
        "os.system",
        "os.popen",
        "os.exec",
        "os.execl",
        "os.execv",
        "os.spawn",
        "os.remove",
        "os.unlink",
        "os.rmdir",
        "subprocess.run",
        "subprocess.Popen",
        "subprocess.call",
        "subprocess.check_output",
        "subprocess.check_call",
        "pathlib.Path.unlink",
        "pathlib.Path.rmdir",
    }
)


@dataclass(frozen=True)
class Violation:
    line: int
    col: int
    kind: str
    message: str


@dataclass
class CheckResult:
    ok: bool
    violations: list[Violation] = field(default_factory=list)

    def format_errors(self) -> str:
        return "\n".join(
            f"Line {v.line}:{v.col} [{v.kind}] {v.message}" for v in self.violations
        )


def _dotted_name(node: ast.AST) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        parent = _dotted_name(node.value)
        return f"{parent}.{node.attr}" if parent else None
    return None


def check_code_ast(
    code: str,
    *,
    blocked_imports: frozenset[str] = DEFAULT_BLOCKED_IMPORTS,
    blocked_calls: frozenset[str] = DEFAULT_BLOCKED_CALLS,
    blocked_dunder_attrs: frozenset[str] = DEFAULT_BLOCKED_DUNDER_ATTRS,
    blocked_qualified_calls: frozenset[str] = DEFAULT_BLOCKED_QUALIFIED_CALLS,
    block_open: bool = False,
) -> CheckResult:
    """Parse Python source with ``ast`` and report disallowed imports, calls, and attrs."""
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return CheckResult(
            ok=False,
            violations=[
                Violation(
                    line=exc.lineno or 0,
                    col=exc.offset or 0,
                    kind="syntax_error",
                    message=exc.msg or "Invalid Python syntax",
                )
            ],
        )

    violations: list[Violation] = []
    aliases: dict[str, str] = {}
    calls_to_block = blocked_calls | ({"open"} if block_open else set())

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root in blocked_imports or alias.name in blocked_imports:
                    violations.append(
                        Violation(
                            line=node.lineno,
                            col=node.col_offset,
                            kind="blocked_import",
                            message=f"Import of '{alias.name}' is not allowed.",
                        )
                    )
                local_name = alias.asname or root
                aliases[local_name] = alias.name if alias.asname else root

        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            root = module.split(".")[0] if module else ""
            if root in blocked_imports or module in blocked_imports:
                violations.append(
                    Violation(
                        line=node.lineno,
                        col=node.col_offset,
                        kind="blocked_import",
                        message=f"Import from '{module}' is not allowed.",
                    )
                )
            for alias in node.names:
                full = f"{module}.{alias.name}" if module else alias.name
                local_name = alias.asname or alias.name
                aliases[local_name] = full

        elif isinstance(node, ast.Attribute):
            if node.attr in blocked_dunder_attrs:
                violations.append(
                    Violation(
                        line=node.lineno,
                        col=node.col_offset,
                        kind="blocked_attribute",
                        message=f"Access to attribute '{node.attr}' is not allowed.",
                    )
                )

        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                name = node.func.id
                if name in calls_to_block:
                    violations.append(
                        Violation(
                            line=node.lineno,
                            col=node.col_offset,
                            kind="blocked_call",
                            message=f"Call to '{name}()' is not allowed.",
                        )
                    )
                resolved = aliases.get(name)
                if resolved and resolved in blocked_qualified_calls:
                    violations.append(
                        Violation(
                            line=node.lineno,
                            col=node.col_offset,
                            kind="blocked_call",
                            message=f"Call to '{resolved}()' is not allowed.",
                        )
                    )
            else:
                dotted = _dotted_name(node.func)
                if dotted:
                    head, *rest = dotted.split(".")
                    resolved_head = aliases.get(head, head)
                    resolved = ".".join([resolved_head, *rest]) if rest else resolved_head
                    if dotted in blocked_qualified_calls or resolved in blocked_qualified_calls:
                        violations.append(
                            Violation(
                                line=node.lineno,
                                col=node.col_offset,
                                kind="blocked_call",
                                message=f"Call to '{resolved}()' is not allowed.",
                            )
                        )

    violations.sort(key=lambda v: (v.line, v.col, v.kind))
    return CheckResult(ok=not violations, violations=violations)
