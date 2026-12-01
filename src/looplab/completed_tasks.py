"""Deterministic tasks for separating completed errors from token limits."""

import random
from dataclasses import asdict, dataclass

SEED = 632879
PILOT_FAMILIES = ("fold", "floor", "alias", "registers", "routes")
EXTENSION_FAMILIES = ("bitwise", "short_circuit", "route_ties")
FAMILIES = (*PILOT_FAMILIES, *EXTENSION_FAMILIES)
SPLITS = ("pilot", "train", "validation", "test")


@dataclass(frozen=True)
class Case:
    id: str
    family: str
    split: str
    difficulty: int
    prompt: str
    target: int


def python_case(family: str, length: int, rng: random.Random) -> tuple[str, int]:
    values = rng.sample(range(-9, 10), length)
    start = rng.randint(-8, -2)
    if family == "fold":
        program = f"total = {start}\nfor x in {values}:\n    if x > 0:\n        total += 2 * x\n    else:\n        total -= x\nprint(total)"
        target = start + sum(2 * x if x > 0 else -x for x in values)
    elif family == "floor":
        program = f"a = {start}\nfor x in {values}:\n    a = (a + x) // 3 - (a - x) % 5\nprint(a)"
        target = start
        for x in values:
            _, remainder = divmod(target - x, 5)
            quotient, _ = divmod(target + x, 3)
            target = quotient - remainder
    elif family == "alias":
        initial = rng.sample(range(1, 10), 3)
        program = (
            f"a = {initial}\nb = a\nc = a[:]\nfor i, x in enumerate({values}):\n"
            "    a[i % 3] += x\n"
            "    if i == 2:\n        a = b[:]\n"
            "    b[(i + 1) % 3] -= a[i % 3]\n"
            "print(a[0] + 2 * b[1] + 3 * c[2])"
        )
        old = initial.copy()
        local = old
        for i, x in enumerate(values):
            position = i % 3
            local[position] += x
            if i == 2:
                local = old.copy()
            old[(position + 1) % 3] -= local[position]
        target = local[0] + 2 * old[1] + 3 * initial[2]
    elif family == "registers":
        second = rng.randint(2, 8)
        program = (
            f"a, b, total = {start}, {second}, 0\nfor i, x in enumerate({values}):\n"
            "    if (a + b + x) % 3 == 0:\n        a, b = b - x, a + 2 * x\n"
            "    else:\n        a = a + x - b\n        b = (b + a) % 11\n"
            "    total += a - b if i % 2 else a + b\n"
            "print(total + a - 2 * b)"
        )
        a, b = start, second
        increments = []
        for i, x in enumerate(values):
            if (a + b + x) % 3 == 0:
                previous_a = a
                a = b - x
                b = previous_a + 2 * x
            else:
                a += x - b
                _, b = divmod(b + a, 11)
            increments.append(a + (-1) ** i * b)
        target = sum(increments) + a - 2 * b
    elif family == "bitwise":
        program = (
            f"a = {start}\nfor x in {values}:\n"
            "    a = ((a ^ x) + (a >> 1)) % 13 - 6\n"
            "print(a)"
        )
        target = start
        for x in values:
            combined = (target & 255) ^ (x & 255)
            signed = combined - 256 if combined >= 128 else combined
            target = (signed + target // 2) % 13 - 6
    elif family == "short_circuit":
        program = (
            "seen = []\n"
            "def mark(x):\n    seen.append(x)\n    return x % 3 == 0\n"
            "total = 0\n"
            f"for i, x in enumerate({values}):\n"
            "    if (i % 2 == 0 and mark(x)) or mark(x - 2):\n"
            "        total += x\n"
            "print(total + sum(seen[::2]) - 2 * len(seen))"
        )
        seen = []
        total = 0
        for i, x in enumerate(values):
            if i % 2 == 0:
                seen.append(x)
                if x % 3 == 0:
                    total += x
                    continue
            seen.append(x - 2)
            if (x - 2) % 3 == 0:
                total += x
        target = (
            total
            + sum(value for i, value in enumerate(seen) if i % 2 == 0)
            - 2 * len(seen)
        )
    else:
        raise ValueError(f"Unknown Python task family {family}")
    prompt = (
        "What integer does this Python 3 program print? Give only that integer "
        f"in your final answer.\n```python\n{program}\n```"
    )
    return prompt, target


def routes_case(
    length: int, rng: random.Random, *, count_ties: bool = False
) -> tuple[str, int]:
    layers = [["S"], *[list(pair) for pair in ("AB", "CD", "EF", "GH")[:length]], ["T"]]
    best = {"S": (0, 1)}
    rows = []
    for left, right in zip(layers, layers[1:]):
        stage = {node: [] for node in right}
        edges = []
        for before in left:
            for after in right:
                weight = rng.randint(1, 4 if count_ties else 9)
                distance, count = best[before]
                stage[after].append((distance + weight, count))
                edges.append(f"{before}->{after} costs {weight}")
        best = {}
        for node, values in stage.items():
            distance = min(cost for cost, _ in values)
            best[node] = (
                distance,
                sum(count for cost, count in values if cost == distance),
            )
        rows.append(", ".join(edges))
    if count_ties:
        prompt = (
            "How many distinct directed routes from S to T attain the minimum total "
            "cost? The lines list the edges between successive layers. Give only the "
            "number of minimum-cost routes as an integer in your final answer.\n"
            + "\n".join(rows)
        )
        return prompt, best["T"][1]
    prompt = (
        "Find the minimum total cost of a directed route from S to T. The lines "
        "list the edges between successive layers. Give only the minimum cost "
        "as an integer in your final answer.\n" + "\n".join(rows)
    )
    return prompt, best["T"][0]


def dataset(split: str, families: tuple[str, ...], per_family: int) -> list[dict]:
    if split not in SPLITS or per_family < 1 or not families:
        raise ValueError("Expected a valid split with at least one case per family")
    if any(family not in FAMILIES for family in families) or len(set(families)) != len(
        families
    ):
        raise ValueError("Task families must be known and unique")
    cases = []
    for family in families:
        rng = random.Random(f"{SEED}:{split}:{family}")
        for index in range(per_family):
            difficulty = index % 2
            if family == "routes":
                prompt, target = routes_case(2 + difficulty, rng)
            elif family == "route_ties":
                prompt, target = routes_case(3 + difficulty, rng, count_ties=True)
            else:
                length = (3 if family == "fold" else 4) + 2 * difficulty
                prompt, target = python_case(family, length, rng)
            cases.append(
                asdict(
                    Case(
                        f"{split}-{family}-{index + 1:02d}",
                        family,
                        split,
                        difficulty,
                        prompt,
                        target,
                    )
                )
            )
    random.Random(f"{SEED}:{split}:order").shuffle(cases)
    return cases
