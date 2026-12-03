"""Regression tests for deterministic graph and crawling primitives."""
import pytest
import numpy as np

import ghostgraph as gg


def test_hash_ring_rejects_empty_route_and_is_stable():
    with pytest.raises(LookupError):
        gg.Ring([]).node_for("example.com")
    ring = gg.Ring(["a", "b"])
    assert ring.node_for("example.com") == ring.node_for("example.com")


def test_frontier_releases_empty_host_queues_and_can_reschedule():
    frontier = gg.Frontier(0.0)
    frontier.push("one.example", "/first")
    assert frontier.pop_ready(0.0) == ("one.example", "/first")
    assert "one.example" not in frontier.q
    assert "one.example" not in frontier.sched

    frontier.push("one.example", "/again")
    assert frontier.pop_ready(0.0) == ("one.example", "/again")
    assert "one.example" not in frontier.q


def test_frontier_rejects_non_finite_clock_values():
    frontier = gg.Frontier(1.0)
    with pytest.raises(ValueError):
        frontier.push("example.com", "/", float("nan"))
    with pytest.raises(ValueError):
        frontier.pop_ready(float("inf"))
    with pytest.raises(ValueError):
        gg.Frontier(True)


def test_bloom_and_hll_basic_contracts():
    bloom = gg.Bloom(100, 0.01)
    assert bloom.add("url")
    assert not bloom.add("url")
    assert "url" in bloom
    hll = gg.HLL(8)
    for value in range(1000):
        hll.add(f"host-{value}")
    assert abs(hll.count() - 1000) / 1000 < 0.15


def test_lsh_replacing_document_removes_old_fingerprint():
    index = gg.LSH()
    index.add("doc", 0)
    index.add("doc", (1 << 64) - 1)
    assert index.query(0, 0) is None
    assert index.query((1 << 64) - 1, 0) == "doc"


def test_robots_combines_consecutive_agents_and_prefers_specific_group():
    rules = gg.parse_robots(
        "User-agent: *\nDisallow: /private\n"
        "User-agent: ExampleBot\nUser-agent: ExampleCrawler\nDisallow: /secret\n"
        "User-agent: OtherBot\nDisallow: /other\n"
    , agent="ExampleBot/1.0")
    assert not gg.allowed(rules, "/secret/data")
    assert gg.allowed(rules, "/private/data")


def test_robots_supports_wildcard_and_end_anchor():
    rules = gg.parse_robots("User-agent: *\nDisallow: /*.pdf$\nAllow: /public/*.pdf$")
    assert not gg.allowed(rules, "/docs/file.pdf")
    assert gg.allowed(rules, "/public/file.pdf")
    assert gg.allowed(rules, "/docs/file.pdf?download=1")


def test_pagerank_rejects_invalid_parameters():
    graph = gg.CSRGraph(1, np.array([], dtype=np.int64), np.array([], dtype=np.int64))
    with pytest.raises(ValueError):
        gg.pagerank(graph, d=1.0)
    with pytest.raises(ValueError):
        gg.pagerank(graph, d=float("nan"))
    with pytest.raises(ValueError):
        gg.pagerank(graph, d=True)
    with pytest.raises(ValueError):
        gg.pagerank(graph, tol=float("nan"))
    with pytest.raises(ValueError):
        gg.pagerank(graph, tol=True)
    with pytest.raises(ValueError):
        gg.pagerank(graph, tol="1e-6")


def test_csr_graph_rejects_non_integer_endpoints():
    with pytest.raises(TypeError):
        gg.CSRGraph(2, [0.5], [1])
