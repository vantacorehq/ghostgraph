<p align="center"><img src="banner.svg" width="100%"></p>

> Map the structure of the web, not the people on it.

**ghostgraph** is a single-file, headless engine for web-graph analysis. One module, no GUI, no telemetry. Targets public data: Common Crawl, CT logs, RIPE RIS.

| Component | What it does |
|---|---|
| `Ring` | Consistent hashing, 128 vnodes. Adding a node moves ~1/N of hosts |
| `Frontier` | Per-host politeness heap, injected clock, fully deterministic |
| `Bloom` | Seen-URL filter in fixed memory |
| `HLL` | HyperLogLog: unique hosts in 4 KB, ~1.6% error |
| `simhash` + `LSH` | Near-duplicate detection, sub-linear Hamming<=3 lookup |
| `CSRGraph` + `pagerank` | Link graph and power iteration on numpy |
| `scc` | Iterative Tarjan, safe on 200k-deep chains |
| `robots` | Longest-match robots.txt rules |

## Run

```bash
pip install numpy
python ghostgraph.py selftest   # deterministic checks
python ghostgraph.py bench      # PageRank on 200k nodes / 1M edges
```

Measured: PageRank on 200k nodes and 1M edges in ~0.1 s, SCC in ~0.5 s, 100k ring lookups in ~0.1 s.

Respect robots.txt and rate limits. Infrastructure and link-structure analysis only.

MIT
