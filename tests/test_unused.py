"""The harness holds no function that only tests use, and no error that cannot be raised."""

import ast
from collections import Counter
from importlib import import_module
from pathlib import Path

import pytest

import memh

SRC = Path(memh.__file__).parent

# (file, function) -> why it may stay although nothing in the harness names it
EXCEPTIONS: dict[tuple[str, str], str] = {}

Function = ast.FunctionDef | ast.AsyncFunctionDef


def parse_modules() -> dict[str, ast.Module]:
    return {
        path.relative_to(SRC).as_posix(): ast.parse(path.read_text(encoding="utf-8"))
        for path in sorted(SRC.rglob("*.py"))
    }


def names_used(tree: ast.AST) -> Counter[str]:
    used: Counter[str] = Counter()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            used[node.id] += 1
        elif isinstance(node, ast.Attribute):
            used[node.attr] += 1
        elif isinstance(node, ast.alias):
            used[node.name] += 1
    return used


def checked_functions(file: str, tree: ast.Module) -> list[Function]:
    """The module-level functions and public `ResultStore` methods without a decorator."""
    found = [node for node in tree.body if isinstance(node, Function)]
    for node in tree.body:
        if file == "store.py" and isinstance(node, ast.ClassDef) and node.name == "ResultStore":
            found += [
                method
                for method in node.body
                if isinstance(method, Function) and not method.name.startswith("_")
            ]
    # A decorated function is called by its framework, as typer commands are.
    return [node for node in found if not node.decorator_list]


def test_every_function_is_named_elsewhere_in_the_harness() -> None:
    modules = parse_modules()
    used: Counter[str] = Counter()
    for tree in modules.values():
        used += names_used(tree)

    unused = {
        (file, function.name)
        for file, tree in modules.items()
        for function in checked_functions(file, tree)
        # A function that names itself is not used by that.
        if used[function.name] == names_used(function)[function.name]
    }

    new = [f"{file}: {name}" for file, name in sorted(unused - set(EXCEPTIONS))]
    assert not new, f"named nowhere else in src/memh: {', '.join(new)}"
    outdated = [f"{file}: {name}" for file, name in sorted(set(EXCEPTIONS) - unused)]
    assert not outdated, f"exceptions that are no longer needed: {', '.join(outdated)}"


@pytest.mark.parametrize(
    ("module", "name"),
    [
        ("memh.store", "ResultStore.judge_validated"),
        ("memh.gen.freeze", "read_info"),
        ("memh.trace", "tool_calls"),
        ("memh.plan", "is_supported"),
    ],
)
def test_a_function_only_tests_used_is_gone(module: str, name: str) -> None:
    *owners, last = name.split(".")
    owner: object = import_module(module)
    for part in owners:
        owner = getattr(owner, part)

    assert not hasattr(owner, last)


def test_there_is_no_error_for_an_arm_type_that_does_not_exist() -> None:
    modules = parse_modules()

    texts = [
        node.value
        for file in ("plan.py", "runner.py")
        for node in ast.walk(modules[file])
        if isinstance(node, ast.Constant) and isinstance(node.value, str)
    ]
    assert not [text for text in texts if "is not supported yet" in text]
    assert not [text for text in texts if "no memory system for this arm" in text]

    [make_memory] = [
        node
        for node in modules["runner.py"].body
        if isinstance(node, ast.FunctionDef) and node.name == "make_memory"
    ]
    # The one error left is that of a semantic folder without an embedder.
    assert len([node for node in ast.walk(make_memory) if isinstance(node, ast.Raise)]) == 1
