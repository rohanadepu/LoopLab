"""Reproducible pointer chasing on shuffled directed cycles."""

import hashlib
import random
from dataclasses import dataclass
from typing import Literal, Sequence

import torch
from torch import Tensor

GraphSplit = Literal["train", "validation", "test"]
TokenPair = tuple[int, int]
GRAPH_VERSION = 2


@dataclass(frozen=True)
class GraphTask:
    n_nodes: int

    def __post_init__(self) -> None:
        if not 8 <= self.n_nodes <= 64:
            raise ValueError("n_nodes must be in [8, 64]")

    @property
    def hop_bits(self) -> int:
        return (self.n_nodes - 1).bit_length()

    @property
    def vocab_size(self) -> int:
        return self.n_nodes + 3  # Zero bit, one bit, and readout marker.

    @property
    def seq_len(self) -> int:
        return self.n_nodes + self.hop_bits + 1


@dataclass(frozen=True)
class GraphExample:
    tokens: tuple[TokenPair, ...]
    target: int
    hops: int
    start: int
    successors: tuple[int, ...]


@dataclass(frozen=True)
class GraphBatch:
    tokens: Tensor
    targets: Tensor
    hops: Tensor

    @classmethod
    def from_examples(
        cls, examples: Sequence[GraphExample], device: torch.device
    ) -> "GraphBatch":
        return cls(
            torch.tensor([example.tokens for example in examples], device=device),
            torch.tensor([example.target for example in examples], device=device),
            torch.tensor([example.hops for example in examples], device=device),
        )


def graph_split(successors: tuple[int, ...]) -> GraphSplit:
    """Assign a canonical labeled graph to a split independently of query and order."""
    digest = hashlib.blake2b(
        bytes(successors), digest_size=8, person=b"looplab.graph.v1"
    )
    bucket = int.from_bytes(digest.digest(), byteorder="big") % 10
    if bucket < 8:
        return "train"
    return "validation" if bucket == 8 else "test"


def generate_examples(
    task: GraphTask,
    split: GraphSplit,
    hop_counts: Sequence[int],
    samples_per_hop: int,
    seed: int,
    *,
    exclude: Sequence[GraphExample] = (),
) -> list[GraphExample]:
    """Generate equally sized hop strata with a distinct graph for every example."""
    if samples_per_hop < 1 or not hop_counts or len(set(hop_counts)) != len(hop_counts):
        raise ValueError(
            "Provide unique hop counts and a positive number of samples per hop"
        )
    if any(not 1 <= hops < task.n_nodes for hops in hop_counts):
        raise ValueError("Hop counts must be positive and shorter than the cycle")
    rng = random.Random(seed)
    examples: list[GraphExample] = []
    seen = {example.successors for example in exclude}
    total = samples_per_hop * len(hop_counts)
    for _ in range(max(1000, 100 * total)):
        order = rng.sample(range(task.n_nodes), k=task.n_nodes)
        successors = [0] * task.n_nodes
        for source, destination in zip(order, order[1:] + order[:1]):
            successors[source] = destination
        graph = tuple(successors)
        if graph in seen or graph_split(graph) != split:
            continue
        seen.add(graph)
        hops = hop_counts[len(examples) % len(hop_counts)]
        start_index = rng.randrange(task.n_nodes)
        start = order[start_index]
        target = order[(start_index + hops) % task.n_nodes]
        edge_order = rng.sample(range(task.n_nodes), k=task.n_nodes)
        marker = task.n_nodes + 2
        edge_tokens = [(src, graph[src]) for src in edge_order]
        hop_tokens = [
            (task.n_nodes + int(bit), marker) for bit in f"{hops:0{task.hop_bits}b}"
        ]
        tokens = (*edge_tokens, *hop_tokens, (start, marker))
        examples.append(GraphExample(tokens, target, hops, start, graph))
        if len(examples) == total:
            return examples
    raise ValueError(
        f"Could not generate {total} unique graphs for {split}; increase n_nodes"
    )


def solve_tokens(task: GraphTask, tokens: Sequence[TokenPair]) -> int:
    """Read the serialized task and follow its edges without using the label."""
    successors = dict(tokens[: task.n_nodes])
    node, _ = tokens[-1]
    hops = 0
    for bit, _ in tokens[task.n_nodes : -1]:
        hops = 2 * hops + bit - task.n_nodes
    for _ in range(hops):
        node = successors[node]
    return node
