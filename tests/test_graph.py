from collections import Counter
from itertools import combinations

import pytest

from looplab.graph import GraphTask, generate_examples, graph_split, solve_tokens


def test_graph_corpus_is_balanced_reproducible_and_group_disjoint() -> None:
    task = GraphTask(12)
    train = generate_examples(task, "train", (1, 2, 3, 4), 16, 42)
    validation = generate_examples(task, "validation", (1, 2, 3, 4), 16, 43)
    test = generate_examples(task, "test", (1, 2, 3, 4), 16, 44)
    ood = generate_examples(task, "test", (5, 6), 16, 45, exclude=test)
    assert train == generate_examples(task, "train", (1, 2, 3, 4), 16, 42)
    assert Counter(case.hops for case in train) == Counter(
        {hop: 16 for hop in range(1, 5)}
    )
    assert Counter(case.hops for case in ood) == Counter({5: 16, 6: 16})

    graph_sets = []
    for corpus, split in [
        (train, "train"),
        (validation, "validation"),
        (test, "test"),
        (ood, "test"),
    ]:
        graph_set = {case.successors for case in corpus}
        assert len(graph_set) == len(corpus)
        assert {graph_split(graph) for graph in graph_set} == {split}
        graph_sets.append(graph_set)
        for case in corpus:
            assert len(case.tokens) == task.seq_len
            assert case.target != case.start
            assert solve_tokens(task, case.tokens) == case.target
            edges = case.tokens[: task.n_nodes]
            reordered = tuple(reversed(edges)) + case.tokens[task.n_nodes :]
            assert solve_tokens(task, reordered) == case.target

    assert all(a.isdisjoint(b) for a, b in combinations(graph_sets, 2))


def test_generator_rejects_invalid_requests() -> None:
    task = GraphTask(8)
    with pytest.raises(ValueError, match="shorter than the cycle"):
        generate_examples(task, "test", (8,), 1, 42)
    with pytest.raises(ValueError, match="unique hop counts"):
        generate_examples(task, "test", (2, 2), 1, 42)
