<p align="center"><img src="banner.svg" width="100%"></p>

> Map the structure of the web, not the people on it.

**ghostgraph** is a single-file, headless toolkit of data structures and algorithms for web-graph analysis. It does not fetch, crawl, or ingest Common Crawl, CT logs, or RIPE RIS itself; provide parsed data to its primitives. No GUI, no telemetry.

| Component | What it does |
|---|---|
| `Ring` | Consistent hashing, 128 vnodes. Adding a node moves ~1/N of hosts |
| `Frontier` | Per-host politeness heap, injected clock, fully deterministic |
| `Bloom` | Seen-URL filter in fixed memory |
| `HLL` | HyperLogLog: unique hosts in 4 KB, ~1.6% error |
| `simhash` + `LSH` | Near-duplicate candidate retrieval; 4×16-bit bands guarantee a shared band for pairs within Hamming distance 3, but worst-case buckets can still be linear |
| `CSRGraph` + `pagerank` | Link graph and power iteration on numpy |
| `scc` | Iterative Tarjan, safe on 200k-deep chains |
| `robots` | Longest-match robots.txt rules |

## Run

```bash
pip install numpy
python ghostgraph.py selftest   # deterministic checks
python ghostgraph.py bench      # PageRank on 200k nodes / 1M edges
```

`bench` prints timings for the current machine; performance depends on CPU, NumPy build, and graph distribution.

Respect robots.txt and rate limits. Infrastructure and link-structure analysis only.

MIT
