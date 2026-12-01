"""Synthetic benchmarks with symbolic answers and deterministic group splits."""

import hashlib
import random
from dataclasses import dataclass
from typing import Callable, Literal

from .graph import TokenPair

NODE_CLASSES = 20
ZERO, ONE, MARKER = 20, 21, 22
VOCAB_SIZE = 23
ADD, MULTIPLY = 5, 6
MODULUS = 5
SEQUENCE_CLASSES = 8
QUERY_BITS = 3
BENCHMARK_VERSION = 1

Split = Literal["train", "validation", "test"]


@dataclass(frozen=True)
class Problem:
    body: tuple[TokenPair, ...]
    query: TokenPair
    # Group IDs ignore query choices and order-insensitive presentations.
    group_key: bytes


@dataclass(frozen=True)
class Case:
    sample_id: str
    group_id: str
    tokens: tuple[TokenPair, ...]
    target: int
    difficulty: int
    shortcut: int


Sampler = Callable[[random.Random, int, int, int], Problem]
Solver = Callable[[tuple[TokenPair, ...], TokenPair, int], tuple[int, int]]


@dataclass(frozen=True)
class Benchmark:
    name: str
    classes: int
    train_length: int
    long_length: int
    shortcut_name: str
    sample: Sampler
    solve: Solver


def graph_problem(
    rng: random.Random,
    length: int,
    difficulty: int,
    ordinal: int,
    *,
    reachability: bool,
) -> Problem:
    order = rng.sample(range(NODE_CLASSES), length)
    split_at = length // 2 if reachability else length
    primary, secondary = order[:split_at], order[split_at:]
    edges = [
        (node, component[(i + 1) % len(component)])
        for component in (primary, secondary)
        for i, node in enumerate(component)
    ]
    key = bytes(value for edge in sorted(edges) for value in edge)
    rng.shuffle(edges)
    if reachability:
        # Alternate reachable targets and matched targets in the other component.
        target_group = primary if ordinal % 2 == 0 else secondary
        query = (primary[0], target_group[difficulty])
    else:
        query = (primary[0], MARKER)
    return Problem(tuple(edges), query, key)


def cycle_sample(
    rng: random.Random, length: int, difficulty: int, ordinal: int
) -> Problem:
    return graph_problem(rng, length, difficulty, ordinal, reachability=False)


def reach_sample(
    rng: random.Random, length: int, difficulty: int, ordinal: int
) -> Problem:
    return graph_problem(rng, length, difficulty, ordinal, reachability=True)


def cycle_answer(
    body: tuple[TokenPair, ...], query: TokenPair, difficulty: int
) -> tuple[int, int]:
    successors = dict(body)
    start, _ = query
    node = start
    for _ in range(difficulty):
        node = successors[node]
    return node, successors[start]


def reach_answer(
    body: tuple[TokenPair, ...], query: TokenPair, difficulty: int
) -> tuple[int, int]:
    successors = dict(body)
    start, target = query
    node = start
    for _ in range(len(body)):
        node = successors[node]
        if node == target:
            return 1, int(successors[start] == target)
    return 0, 0


def arithmetic_sample(
    rng: random.Random, length: int, difficulty: int, ordinal: int
) -> Problem:
    operators = [(ADD, value) for value in range(1, MODULUS)]
    operators += [(MULTIPLY, value) for value in range(2, MODULUS)]
    body = tuple(rng.choices(operators, k=length))
    key = bytes(value for instruction in body for value in instruction)
    return Problem(body, (rng.randrange(MODULUS), MARKER), key)


def arithmetic_answer(
    body: tuple[TokenPair, ...], query: TokenPair, difficulty: int
) -> tuple[int, int]:
    state, _ = query
    first = state
    for i, (operator, operand) in enumerate(body[:difficulty]):
        state = ((state + operand) if operator == ADD else (state * operand)) % MODULUS
        if i == 0:
            first = state
    return state, first


def sequence_sample(
    rng: random.Random, length: int, difficulty: int, ordinal: int
) -> Problem:
    values = rng.choices(range(SEQUENCE_CLASSES), k=length)
    return Problem(
        tuple((value, MARKER) for value in values),
        (MARKER, MARKER),
        bytes(sorted(values)),
    )


def sequence_answer(
    body: tuple[TokenPair, ...], query: TokenPair, difficulty: int
) -> tuple[int, int]:
    values = [value for value, _ in body]
    return sorted(values)[difficulty - 1], min(values)


BENCHMARKS = {
    item.name: item
    for item in (
        Benchmark(
            "cycle_traversal",
            NODE_CLASSES,
            12,
            18,
            "one_edge",
            cycle_sample,
            cycle_answer,
        ),
        Benchmark(
            "graph_reachability", 2, 12, 18, "direct_edge", reach_sample, reach_answer
        ),
        Benchmark(
            "arithmetic_chain",
            MODULUS,
            6,
            10,
            "first_operation",
            arithmetic_sample,
            arithmetic_answer,
        ),
        Benchmark(
            "sequence_selection",
            SEQUENCE_CLASSES,
            12,
            18,
            "minimum_value",
            sequence_sample,
            sequence_answer,
        ),
    )
}


def group_split(group_id: str) -> Split:
    bucket = int(group_id, 16) % 10
    if bucket < 8:
        return "train"
    return "validation" if bucket == 8 else "test"


def make_cases(
    benchmark: Benchmark,
    split: Split,
    length: int,
    difficulties: tuple[int, ...],
    per_difficulty: int,
    seed: int,
    *,
    exclude: set[str] | None = None,
) -> list[Case]:
    """Generate equal strata without duplicate stochastic groups."""
    rng = random.Random(f"{benchmark.name}:{seed}")
    cases: list[Case] = []
    seen = set() if exclude is None else exclude.copy()
    for difficulty in difficulties:
        count = 0
        for _ in range(100 * per_difficulty + 1000):
            problem = benchmark.sample(rng, length, difficulty, count)
            group_id = hashlib.blake2b(
                benchmark.name.encode() + b"\0" + problem.group_key, digest_size=16
            ).hexdigest()
            if group_id in seen or group_split(group_id) != split:
                continue
            bits = f"{difficulty:0{QUERY_BITS}b}"
            tokens = (
                *problem.body,
                *((ZERO + int(bit), MARKER) for bit in bits),
                problem.query,
            )
            target, shortcut = solve_sequence(benchmark, tokens)
            if benchmark.name == "graph_reachability" and target != int(count % 2 == 0):
                raise RuntimeError(
                    "Reachability label disagrees with the sampled target"
                )
            sample_id = hashlib.blake2b(
                benchmark.name.encode()
                + b"\0"
                + bytes(value for pair in tokens for value in pair),
                digest_size=16,
            ).hexdigest()
            cases.append(
                Case(sample_id, group_id, tokens, target, difficulty, shortcut)
            )
            seen.add(group_id)
            count += 1
            if count == per_difficulty:
                break
        else:
            raise ValueError(
                f"Insufficient unique {benchmark.name} groups for {split}, difficulty {difficulty}"
            )
    return cases


def solve_sequence(
    benchmark: Benchmark, tokens: tuple[TokenPair, ...]
) -> tuple[int, int]:
    """Decode a serialized query and return its answer and shortcut prediction."""
    difficulty = 0
    for token, _ in tokens[-(QUERY_BITS + 1) : -1]:
        difficulty = 2 * difficulty + (token - ZERO)
    return benchmark.solve(tokens[: -(QUERY_BITS + 1)], tokens[-1], difficulty)


def benchmark_splits(
    benchmark: Benchmark, train_count: int, eval_count: int, data_seed: int
) -> dict[str, list[Case]]:
    seen: set[str] = set()
    splits = {}
    in_range, harder = (1, 2, 3), (4, 5)
    for index, (name, split, length, difficulties, count) in enumerate(
        (
            ("train", "train", benchmark.train_length, in_range, train_count),
            ("validation", "validation", benchmark.train_length, in_range, eval_count),
            ("test_id", "test", benchmark.train_length, in_range, eval_count),
            ("test_difficulty", "test", benchmark.train_length, harder, eval_count),
            ("test_length", "test", benchmark.long_length, in_range, eval_count),
        )
    ):
        cases = make_cases(
            benchmark,
            split,
            length,
            difficulties,
            count,
            data_seed + index,
            exclude=seen,
        )
        seen.update(case.group_id for case in cases)
        splits[name] = cases
    return splits
