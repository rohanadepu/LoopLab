"""Paired coding challenges with separate public examples and hidden test oracles."""

import heapq
import itertools
import json
import math
import random
from collections import Counter, deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import cache

from looplab.coding_eval import CodingTask

SEED = 862402
MOD = 1_000_000_007
TestCase = tuple[list, object]


@dataclass(frozen=True)
class Challenge:
    task: CodingTask
    split: str
    public: tuple[TestCase, ...]

    @property
    def prompt(self) -> str:
        examples = "\n".join(
            f"solve({', '.join(repr(arg) for arg in args)}) returns {expected!r}"
            for args, expected in self.public
        )
        return f"{self.task.prompt}\n\nPublic examples:\n{examples}"


def longest_overlap(intervals: list[list[int]]) -> int:
    endpoints = sorted(
        (t, delta) for a, b in intervals for t, delta in ((a, 1), (b, -1))
    )
    best = active = 0
    for _, delta in endpoints:
        active += delta
        best = max(best, active)
    return best


def signed_window(values: list[int], target: int) -> int:
    best = min(
        (
            j - i
            for i in range(len(values))
            for j in range(i + 1, len(values) + 1)
            if sum(values[i:j]) >= target
        ),
        default=0,
    )
    return best


def schedule(jobs: list[list[int]]) -> list[int]:
    best = (0, 0)
    for mask in itertools.product((False, True), repeat=len(jobs)):
        selected = sorted(job for take, job in zip(mask, jobs) if take)
        if all(a[1] <= b[0] for a, b in itertools.pairwise(selected)):
            best = max(best, (sum(job[2] for job in selected), -len(selected)))
    return [best[0], -best[1]]


def supersequence(a: str, b: str) -> str:
    @cache
    def visit(i: int, j: int) -> str:
        if i == len(a) or j == len(b):
            return a[i:] + b[j:]
        if a[i] == b[j]:
            return a[i] + visit(i + 1, j + 1)
        return min(
            a[i] + visit(i + 1, j), b[j] + visit(i, j + 1), key=lambda s: (len(s), s)
        )

    return visit(0, 0)


def grid_path(grid: list[list[int]], budget: int) -> list[int]:
    rows, cols = len(grid), len(grid[0])
    queue = deque([(0, 0, 0, 0)])
    seen = {(0, 0, 0)}
    best = []
    while queue:
        r, c, used, d = queue.popleft()
        if best and d > best[0]:
            break
        if (r, c) == (rows - 1, cols - 1):
            best = min(best, [d, used]) if best else [d, used]
            continue
        for a, b in ((r + 1, c), (r - 1, c), (r, c + 1), (r, c - 1)):
            if 0 <= a < rows and 0 <= b < cols:
                count = used + grid[a][b]
                state = a, b, count
                if count <= budget and state not in seen:
                    seen.add(state)
                    queue.append((*state, d + 1))
    return best or [-1, -1]


def nonadjacent(values: list[int], k: int) -> list | None:
    totals = [
        sum(values[i] for i in indices)
        for indices in itertools.combinations(range(len(values)), k)
        if all(a + 1 < b for a, b in itertools.pairwise(indices))
    ]
    if not totals:
        return None
    best = max(totals)
    return [best, totals.count(best) % MOD]


def trail(edges: list[list[int]], start: int) -> list[int]:
    @cache
    def visit(node: int, remaining: tuple[tuple[int, int], ...]) -> list[int] | None:
        if not remaining:
            return [node]
        for i, (a, b) in enumerate(remaining):
            if a == node:
                tail = visit(b, remaining[:i] + remaining[i + 1 :])
                if tail is not None:
                    return [node, *tail]
        return None

    return visit(start, tuple(sorted(map(tuple, edges)))) or []


def shortest_counts(n: int, edges: list[list[int]], source: int) -> list[list[int]]:
    children: dict[int, list[tuple[int, int]]] = {i: [] for i in range(n)}
    for a, b, w in edges:
        children[a].append((b, w))
    costs: dict[int, int] = {source: 0}
    counts = Counter({source: 1})
    queue = [(0, source)]
    while queue:
        d, a = heapq.heappop(queue)
        if d != costs[a]:
            continue
        for b, weight in children[a]:
            candidate = d + weight
            if b not in costs or candidate < costs[b]:
                costs[b] = candidate
                counts[b] = counts[a]
                heapq.heappush(queue, (candidate, b))
            elif candidate == costs[b]:
                counts[b] += counts[a]
    return [[costs[i], counts[i] % MOD] if i in costs else [-1, 0] for i in range(n)]


def challenges(seed: int = SEED) -> dict[str, Challenge]:
    rng = random.Random(seed)
    out: dict[str, Challenge] = {}

    def add(
        slug: str,
        split: str,
        problem: str,
        reference: Callable[..., object],
        public: list[list],
        small: list[list],
        stress: Sequence[TestCase] = (),
    ) -> None:
        seen = {json.dumps(point) for point in public}
        hidden = []
        for args in small:
            key = json.dumps(args)
            if key not in seen:
                hidden.append((args, reference(*args)))
                seen.add(key)
        for args, answer in stress:
            key = json.dumps(args)
            if key not in seen:
                hidden.append((args, answer))
                seen.add(key)
        out[slug] = Challenge(
            CodingTask(slug, problem, hidden),
            split,
            tuple((args, reference(*args)) for args in public),
        )

    intervals = [
        [
            [a, a + rng.randrange(1, 8)]
            for a in rng.choices(range(-6, 20), k=rng.randrange(1, 18))
        ]
        for _ in range(18)
    ]
    add(
        "maximum-overlap",
        "calibration",
        "Implement solve(intervals), returning the maximum number of simultaneously active half-open intervals [start, end). Endpoints are integers and start < end. Return 0 for empty input. There can be up to 50,000 intervals.",
        longest_overlap,
        [[[[0, 2], [1, 4]]], [[[0, 1], [1, 2]]]],
        [[[]], *[[x] for x in intervals]],
        [([[[i, i + 8] for i in range(25_000, -1, -1)]], 8)],
    )

    add(
        "signed-shortest-window",
        "calibration",
        "Implement solve(nums, goal). Return the length of the shortest nonempty contiguous subarray with sum at least goal, or 0 when no such subarray exists. nums may contain negative integers, goal is positive, and len(nums) can be up to 30,000.",
        signed_window,
        [[[2, -1, 2], 3], [[2, 2, -5], 3]],
        [
            [[], 5],
            [[-4, 3, 2], 5],
            *[
                [
                    rng.choices(range(-10, 12), k=rng.randrange(4, 23)),
                    rng.randrange(3, 60),
                ]
                for _ in range(20)
            ],
        ],
        [([12_000 * [1, -1], 3], 0), ([29_999 * [-1] + [8], 8], 1)],
    )

    job_lists = [
        [
            [a, a + rng.randrange(1, 9), rng.randrange(-4, 18)]
            for a in rng.choices(range(15), k=rng.randrange(3, 12))
        ]
        for _ in range(20)
    ]
    add(
        "weighted-schedule",
        "calibration",
        "Implement solve(jobs). Each job is [start, end, reward] with start < end. Select nonoverlapping half-open jobs. Return [maximum total reward, smallest number of jobs among selections earning that reward]. Rewards may be negative. Selecting no jobs is allowed. There can be up to 20,000 jobs.",
        schedule,
        [[[[0, 3, 8], [0, 1, 4], [1, 3, 4]]], [[[4, 5, 2], [1, 4, 5]]]],
        [[[]], [[[0, 1, -5], [0, 2, 0]]], *[[x] for x in job_lists]],
        [([[[i, i + 1, 1] for i in range(20_000, 0, -1)]], [20_000, 20_000])],
    )

    add(
        "lexicographic-supersequence",
        "test",
        "Implement solve(a, b) for lowercase strings up to 80 characters. Return the shortest string that contains both a and b as subsequences. If multiple shortest strings exist, return the lexicographically smallest one.",
        supersequence,
        [["ab", "ba"], ["", "q"]],
        [
            ["", ""],
            ["abc", "bac"],
            ["zz", "aa"],
            *[
                ["".join(rng.choices("abcd", k=rng.randrange(2, 16))) for _ in range(2)]
                for _ in range(20)
            ],
        ],
        [(["z" * 80, "a" * 80], "a" * 80 + "z" * 80)],
    )

    grids = []
    for _ in range(20):
        m, n = rng.randrange(2, 7), rng.randrange(2, 7)
        grid = [rng.choices((0, 1), k=n) for _ in range(m)]
        grid[0][0] = grid[-1][-1] = 0
        grids.append([grid, rng.randrange(5)])
    add(
        "obstacle-grid-routing",
        "test",
        "Implement solve(grid, k). Start at the upper-left and move one cell orthogonally per step to the lower-right. You can enter at most k cells containing 1, counting each entry, and the endpoints contain 0. Return [fewest steps, fewest obstacle entries among paths with that step count], or [-1, -1] if unreachable. The grid is nonempty, rectangular, and at most 35 by 35. k is in 0..8.",
        grid_path,
        [[[[0, 1], [0, 0]], 1], [[[0, 1, 0]], 0]],
        [[[[0]], 0], *grids],
        [([[[0] * 35 for _ in range(35)], 8], [68, 0])],
    )

    add(
        "count-best-nonadjacent",
        "test",
        "Implement solve(nums, k). Pick exactly k distinct indices, with no pair of consecutive indices. Return [maximum sum, number of distinct index selections attaining that sum modulo 1000000007]. Return None if k selections are impossible. k=0 has one solution of sum 0. Values may be negative. The list has at most 350 elements and k is nonnegative.",
        nonadjacent,
        [[[4, 4, 4, 4], 2], [[-5, -2], 1]],
        [
            [[], 0],
            [[1], 2],
            [[-5, -10, -12], 2],
            *[
                [rng.choices(range(-6, 8), k=rng.randrange(4, 17)), rng.randrange(8)]
                for _ in range(20)
            ],
        ],
        [([[0] * 350, 80], [0, math.comb(350 - 80 + 1, 80) % MOD])],
    )

    edge_lists = [
        [
            [[rng.randrange(5), rng.randrange(5)] for _ in range(rng.randrange(1, 10))],
            rng.randrange(5),
        ]
        for _ in range(10)
    ]
    for _ in range(13):
        walk = rng.choices(range(5), k=rng.randrange(3, 11))
        edges = [list(edge) for edge in itertools.pairwise(walk)]
        rng.shuffle(edges)
        edge_lists.append([edges, walk[0]])
    add(
        "lexicographic-directed-trail",
        "test",
        "Implement solve(edges, start). Use every directed edge exactly once in a walk starting at start. Return the lexicographically smallest full list of visited integer nodes, including start, or [] if no walk exists. The edge list may contain duplicate edges and self-loops. There can be up to 12,000 edges. If edges is empty return [start].",
        trail,
        [[[[0, 1], [1, 0], [0, 2]], 0], [[[1, 0]], 0]],
        [[[], 4], [[[0, 1], [0, 2]], 0], [[[0, 0], [2, 2]], 0], *edge_lists],
        [([[[i, i + 1] for i in range(1999, -1, -1)], 0], list(range(2001)))],
    )

    networks = []
    for _ in range(20):
        n = rng.randrange(2, 9)
        edges = [
            [rng.randrange(n), rng.randrange(n), rng.randrange(1, 7)]
            for _ in range(rng.randrange(1, 24))
        ]
        networks.append([n, edges, rng.randrange(n)])
    add(
        "count-shortest-routes",
        "test",
        "Implement solve(n, edges, source). Each edge [u, v, w] is directed with integer weight w >= 1, and nodes are 0..n-1. Return a list of [shortest distance, number of shortest routes modulo 1000000007] in node order. Use [-1, 0] if unreachable and [0, 1] for source. Parallel edges are distinct routes even for identical triples. n <= 450 and there can be up to 20,000 edges.",
        shortest_counts,
        [[3, [[0, 1, 1], [0, 1, 1], [1, 2, 1], [0, 2, 2]], 0], [2, [], 1]],
        [[1, [], 0], [3, [[0, 1, 5], [0, 2, 1], [2, 1, 1]], 0], *networks],
        [
            (
                [100, [[i, i + 1, 1] for i in range(99) for _ in range(6)], 0],
                [[i, pow(6, i, MOD)] for i in range(100)],
            )
        ],
    )

    return out
