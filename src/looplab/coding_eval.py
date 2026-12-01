"""Small original Python problems with deterministic, isolated execution tests."""

import ast
import json
import platform
import random
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

BUILTINS = frozenset(
    """abs all any bool dict divmod enumerate filter float int isinstance iter len
    list map max min next range reversed round set sorted str sum tuple zip""".split()
)
METHODS = frozenset(
    """append clear copy count extend fromkeys get index insert items join keys pop
    remove reverse setdefault sort update values""".split()
)
NODES = frozenset(
    """
    Module FunctionDef arguments arg Return Assign AugAssign AnnAssign If For While
    Break Continue Pass Expr Constant Name List Tuple Set Dict Subscript Slice
    ListComp SetComp DictComp GeneratorExp comprehension Call keyword Attribute
    Lambda IfExp BoolOp BinOp UnaryOp Compare Load Store And Or Add Sub Mult
    Div FloorDiv Mod USub UAdd Not Eq NotEq Lt LtE Gt GtE In NotIn Is IsNot
    Starred
    """.split()
)
FENCE = re.compile(r"```(?:python|py)?\s*\n(.*?)\n```", re.DOTALL | re.IGNORECASE)
WORKER = """
import json, resource, sys
resource.setrlimit(resource.RLIMIT_CPU, (2, 2))
resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))
request = json.load(sys.stdin)
environment = {"__builtins__": {name: getattr(__builtins__, name) for name in request["builtins"]}}
exec(compile(request["code"], "<candidate>", "exec"), environment)
solve = environment["solve"]
def equal(left, right):
    if type(left) is not type(right):
        return False
    if isinstance(right, list):
        return len(left) == len(right) and all(equal(a, b) for a, b in zip(left, right))
    return left == right
outcomes = []
for args, expected in request["tests"]:
    try:
        outcomes.append(equal(solve(*args), expected))
    except Exception:
        outcomes.append(False)
print(json.dumps(outcomes))
"""


@dataclass(frozen=True)
class CodingTask:
    slug: str
    problem: str
    tests: list[tuple[list, object]]

    @property
    def prompt(self) -> str:
        return (
            "Write a Python 3 function for the task below. Use no imports or classes. "
            "Return the result from solve; do not use input() or print(). "
            "Your final response must contain only code, optionally in one Python code fence.\n\n"
            + self.problem
        )


def validate(source: str, *, allow_literal_initializers: bool = False) -> None:
    """Admit only bounded-source, pure-function syntax before subprocess isolation."""
    if not source or len(source) > 12_000:
        raise ValueError("Missing or oversized source")
    tree = ast.parse(source)
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            continue
        if (
            allow_literal_initializers
            and isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and node.targets[0].id.isupper()
            and isinstance(node.value, ast.Constant)
            and type(node.value.value) in (int, str, bool, type(None))
        ):
            continue
        allowed = (
            "function definitions and permitted constants"
            if allow_literal_initializers
            else "function definitions"
        )
        raise ValueError(f"The module must contain only {allowed}")
    functions = {
        node.name for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)
    }
    if not any(
        isinstance(node, ast.FunctionDef) and node.name == "solve" for node in tree.body
    ):
        raise ValueError("Missing top-level solve")
    nodes = NODES | {"Pow"} if allow_literal_initializers else NODES
    for node in ast.walk(tree):
        if type(node).__name__ not in nodes:
            raise ValueError(f"Unsupported Python syntax: {type(node).__name__}")
        if isinstance(node, (ast.BinOp, ast.AugAssign)) and isinstance(
            node.op, ast.Pow
        ):
            if not (
                isinstance(node, ast.BinOp)
                and isinstance(node.left, ast.Constant)
                and isinstance(node.right, ast.Constant)
                and type(node.left.value) is int
                and type(node.right.value) is int
                and 0 <= node.left.value <= 10_000
                and 0 <= node.right.value <= 64
            ):
                raise ValueError("Exponentiation requires bounded integer literals")
        if isinstance(node, (ast.Name, ast.arg, ast.FunctionDef)):
            name = (
                node.id
                if isinstance(node, ast.Name)
                else node.arg
                if isinstance(node, ast.arg)
                else node.name
            )
            if "__" in name:
                raise ValueError("Dunder names are forbidden")
        if isinstance(node, ast.FunctionDef) and node.decorator_list:
            raise ValueError("Decorated functions are forbidden")
        if isinstance(node, ast.Attribute) and node.attr not in METHODS:
            raise ValueError(f"Unsupported attribute: {node.attr}")
        if isinstance(node, ast.Call):
            callee = node.func
            if isinstance(callee, ast.Name) and callee.id in BUILTINS | functions:
                continue
            if isinstance(callee, ast.Attribute) and callee.attr in METHODS:
                continue
            raise ValueError("Unsupported call target")


def _subprocess(
    code: str, tests: list[tuple[list, object]]
) -> subprocess.CompletedProcess:
    executable = Path(sys.executable).resolve()
    prefix = Path(sys.base_prefix).resolve()
    sandbox = Path("/usr/bin/sandbox-exec")
    if platform.system() != "Darwin" or not sandbox.is_file():
        raise RuntimeError("Isolated coding evaluation requires macOS sandbox-exec")
    profile = f"""
        (version 1)
        (allow default)
        (deny network*)
        (deny file-write*)
        (deny process-fork)
        (deny file-read-data (subpath "/Users") (subpath "/Volumes")
            (subpath "/private/etc") (subpath "/private/tmp"))
        (allow file-read-data (subpath {json.dumps(str(prefix))}))
        (deny process-exec)
        (allow process-exec (literal {json.dumps(str(executable))}))
    """
    with tempfile.TemporaryDirectory(prefix="looplab-code-") as cwd:
        return subprocess.run(
            [str(sandbox), "-p", profile, str(executable), "-I", "-S", "-c", WORKER],
            input=json.dumps(
                {"code": code, "tests": tests, "builtins": sorted(BUILTINS)}
            ),
            capture_output=True,
            text=True,
            timeout=5,
            cwd=cwd,
            env={},
            check=False,
        )


def verify_worker() -> None:
    """Fail closed if the local interpreter or sandbox cannot grade a trusted sample."""
    sample = _subprocess("def solve(x):\n    return x + 1", [([2], 3), ([2], 4)])
    if sample.returncode != 0 or json.loads(sample.stdout) != [True, False]:
        raise RuntimeError(
            f"Coding sandbox preflight exited {sample.returncode}: {sample.stderr.strip()}"
        )


def grade(
    response: str, task: CodingTask, *, allow_literal_initializers: bool = False
) -> dict:
    source = response.strip()
    fenced = FENCE.fullmatch(source)
    if fenced:
        source = fenced[1]
    outcome = {
        "status": "restricted",
        "tests_passed": 0,
        "tests_total": len(task.tests),
    }
    try:
        validate(source, allow_literal_initializers=allow_literal_initializers)
    except (ValueError, SyntaxError) as error:
        return {**outcome, "detail": str(error)}
    try:
        result = _subprocess(source, task.tests)
    except subprocess.TimeoutExpired:
        return {**outcome, "status": "timeout"}
    if result.returncode != 0:
        return {**outcome, "status": "execution_error"}
    checks = json.loads(result.stdout)
    if len(checks) != len(task.tests):
        raise RuntimeError("Worker returned an incomplete test set")
    passed = sum(checks)
    return {
        **outcome,
        "tests_passed": passed,
        "status": "passed" if all(checks) else "failed",
    }


def tasks(seed: int = 36472) -> dict[str, CodingTask]:
    rng = random.Random(seed)
    intervals = [[], [[3, 4], [1, 3], [8, 9], [2, 2]]]
    windows = [([], 0), ([0, 0, 9, 0], 0), ([1, 2, 1, 1], 3)]
    ranking = [([], 3), ([9, 5, 5, 9, 8], 3), ([1, 2, 2], 0)]
    coins = [([2, 4], 3), ([3, 4, 7], 0), ([1, 3, 4], 6), ([], 3)]
    for _ in range(20):
        bounds = [
            sorted(rng.sample(range(-12, 20), 2)) for _ in range(rng.randrange(13))
        ]
        intervals.append(bounds)
        windows.append(
            ([rng.randrange(8) for _ in range(rng.randrange(13))], rng.randrange(22))
        )
        ranking.append(
            (
                [rng.randrange(-5, 6) for _ in range(rng.randrange(20))],
                rng.randrange(12),
            )
        )
        coins.append((rng.sample(range(1, 14), rng.randrange(1, 9)), rng.randrange(40)))

    def merged(bounds: list[list[int]]) -> list[list[int]]:
        result: list[list[int]] = []
        for start, end in sorted(bounds):
            if result and start <= result[-1][1]:
                result[-1][1] = max(result[-1][1], end)
            else:
                result.append([start, end])
        return result

    def longest(values: list[int], k: int) -> int:
        return max(
            (
                j - i
                for i in range(len(values))
                for j in range(i + 1, len(values) + 1)
                if sum(values[i:j]) <= k
            ),
            default=0,
        )

    def frequent(values: list[int], k: int) -> list[int]:
        return sorted(set(values), key=lambda x: (-values.count(x), values.index(x)))[
            :k
        ]

    def minimum(denominations: list[int], amount: int) -> int:
        reachable = {0}
        for count in range(amount + 1):
            if amount in reachable:
                return count
            reachable = {
                x + coin
                for x in reachable
                for coin in denominations
                if x + coin <= amount
            }
        return -1

    specs = [
        CodingTask(
            "merge-intervals",
            "Implement solve(intervals). Each item is a list [left, right] with integer endpoints and left <= right. The input can be unsorted or empty. Merge overlapping closed intervals, including shared endpoints, and return the sorted merged intervals as a list of lists.",
            [([bounds], merged(bounds)) for bounds in intervals]
            + [([[[i, i + 1] for i in reversed(range(4096))]], [[0, 4096]])],
        ),
        CodingTask(
            "longest-budget-window",
            "Implement solve(nums, k). nums is a list of nonnegative integers, and k is a nonnegative integer. Return the largest length of a contiguous subarray whose sum is at most k, or 0 if none exists. Use linear time in the length of nums.",
            [([values, k], longest(values, k)) for values, k in windows]
            + [
                ([20_000 * [1], 700], 700),
                ([5_000 * [0] + [2] + 4_000 * [0], 1], 5_000),
            ],
        ),
        CodingTask(
            "stable-top-frequency",
            "Implement solve(nums, k). Return a list of up to k distinct integers from nums in decreasing order of frequency. Break ties by first appearance in nums. The input can be empty and k is nonnegative.",
            [([values, k], frequent(values, k)) for values, k in ranking]
            + [
                (
                    [list(range(6_000, 0, -1)) * 2 + list(range(100)), 100],
                    list(range(99, 0, -1)) + [6_000],
                )
            ],
        ),
        CodingTask(
            "minimum-coins",
            "Implement solve(coins, amount). coins is a list of distinct positive denominations, possibly empty. With unlimited copies of each denomination, return the minimum number of coins that total exactly the nonnegative amount, or -1 if impossible. Return 0 for amount 0.",
            [
                ([denominations, amount], minimum(denominations, amount))
                for denominations, amount in coins
            ]
            + [([[6, 9, 14], 2000], 144), ([[7, 14], 999], -1)],
        ),
    ]
    return {task.slug: task for task in specs}
