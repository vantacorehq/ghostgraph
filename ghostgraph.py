#!/usr/bin/env python3
"""
ghostgraph: single-file distributed web-graph engine.

  Ring       consistent hashing with virtual nodes (host -> shard)
  Frontier   per-host politeness heap, injected clock (deterministic)
  Bloom      seen-URL filter, fixed memory
  HLL        HyperLogLog, unique-host cardinality in 4 KB
  simhash    64-bit near-duplicate fingerprints
  LSH        banded index, sub-linear Hamming<=3 lookup (pigeonhole, 4 bands)
  CSRGraph   compressed sparse row link graph
  pagerank   dangling-aware power iteration (numpy)
  scc        iterative Tarjan, no recursion limit
  robots     longest-match robots.txt rules

Usage:  python ghostgraph.py selftest | bench
Deps:   numpy (graph part only). Everything else is stdlib.
"""
from __future__ import annotations
import bisect, hashlib, heapq, math, re, sys, time
from collections import deque

M64 = (1 << 64) - 1


def h64(s: str) -> int:
    return int.from_bytes(hashlib.blake2b(s.encode(), digest_size=8).digest(), "big")


# ---------------------------------------------------------------- sharding
class Ring:
    def __init__(self, nodes, vnodes=128):
        if not isinstance(vnodes, int) or isinstance(vnodes, bool) or vnodes < 1:
            raise ValueError("vnodes must be a positive integer")
        self.vnodes, self._ring, self._nodes = vnodes, [], set()
        for node in nodes:
            self.add(node)

    def add(self, node):
        if node in self._nodes:
            return
        self._nodes.add(node)
        for i in range(self.vnodes):
            bisect.insort(self._ring, (h64(f"{node}#{i}"), node))

    def remove(self, node):
        if node not in self._nodes:
            return
        self._nodes.remove(node)
        self._ring = [entry for entry in self._ring if entry[1] != node]

    def node_for(self, host):
        if not self._ring:
            raise LookupError("cannot route with an empty hash ring")
        return self._ring[bisect.bisect(self._ring, (h64(host), "")) % len(self._ring)][1]


# ---------------------------------------------------------------- frontier
class Frontier:
    def __init__(self, delay=1.0):
        if isinstance(delay, bool) or not isinstance(delay, (int, float)) or not math.isfinite(delay) or delay < 0:
            raise ValueError("politeness delay must be finite and non-negative")
        self.delay, self.q, self.heap, self.sched = delay, {}, [], set()

    def push(self, host, url, now=0.0):
        if isinstance(now, bool) or not isinstance(now, (int, float)) or not math.isfinite(now):
            raise ValueError("frontier timestamp must be finite")
        self.q.setdefault(host, deque()).append(url)
        if host not in self.sched:
            heapq.heappush(self.heap, (now, host))
            self.sched.add(host)

    def pop_ready(self, now):
        if isinstance(now, bool) or not isinstance(now, (int, float)) or not math.isfinite(now):
            raise ValueError("frontier timestamp must be finite")
        if not self.heap or self.heap[0][0] > now:
            return None
        _, host = heapq.heappop(self.heap)
        url = self.q[host].popleft()
        if self.q[host]:
            heapq.heappush(self.heap, (now + self.delay, host))
        else:
            self.sched.discard(host)
            # A crawler may visit an unbounded number of hosts over its lifetime.
            # Drop empty queues so completed hosts do not accumulate forever.
            del self.q[host]
        return host, url


# ---------------------------------------------------------------- sketches
class Bloom:
    def __init__(self, n, fp=0.01):
        if not isinstance(n, int) or isinstance(n, bool) or n < 1:
            raise ValueError("expected capacity must be a positive integer")
        if not 0.0 < fp < 1.0:
            raise ValueError("false-positive rate must be between 0 and 1")
        self.m = max(8, int(-n * math.log(fp) / math.log(2) ** 2))
        self.k = max(1, round(self.m / n * math.log(2)))
        self.b = bytearray((self.m + 7) // 8)

    def _idx(self, x):
        d = hashlib.blake2b(x.encode(), digest_size=16).digest()
        a, b = int.from_bytes(d[:8], "big"), int.from_bytes(d[8:], "big") | 1
        return [(a + i * b) % self.m for i in range(self.k)]

    def add(self, x) -> bool:
        """True if x was (probably) new."""
        new = False
        for i in self._idx(x):
            if not (self.b[i >> 3] >> (i & 7)) & 1:
                new = True
                self.b[i >> 3] |= 1 << (i & 7)
        return new

    def __contains__(self, x):
        return all((self.b[i >> 3] >> (i & 7)) & 1 for i in self._idx(x))


class HLL:
    def __init__(self, p=12):
        if not isinstance(p, int) or not 4 <= p <= 16:
            raise ValueError("precision p must be between 4 and 16")
        self.p, self.m = p, 1 << p
        self.r = bytearray(self.m)

    def add(self, x):
        h = h64(x)
        i, rest = h >> (64 - self.p), h & ((1 << (64 - self.p)) - 1)
        rank = (64 - self.p) - rest.bit_length() + 1
        if rank > self.r[i]:
            self.r[i] = rank

    def count(self) -> float:
        m = self.m
        e = (0.7213 / (1 + 1.079 / m)) * m * m / sum(2.0 ** -v for v in self.r)
        z = self.r.count(0)
        return m * math.log(m / z) if e <= 2.5 * m and z else e


# ---------------------------------------------------------------- dedup
_TOK = re.compile(r"\w+")


def simhash(text, shingle=3) -> int:
    if not isinstance(shingle, int) or isinstance(shingle, bool) or shingle < 1:
        raise ValueError("shingle size must be a positive integer")
    t = _TOK.findall(text.lower())
    v = [0] * 64
    for g in (" ".join(t[i:i + shingle]) for i in range(max(1, len(t) - shingle + 1))):
        h = h64(g)
        for b in range(64):
            v[b] += 1 if (h >> b) & 1 else -1
    return sum(1 << b for b in range(64) if v[b] > 0)


def hamming(a, b):
    return bin(a ^ b).count("1")


class LSH:
    """4 bands x 16 bits: any pair with Hamming<=3 shares >=1 band exactly."""

    def __init__(self, bands=4):
        if not isinstance(bands, int) or isinstance(bands, bool) or bands < 1 or 64 % bands:
            raise ValueError("bands must be a positive divisor of 64")
        self.nb, self.w = bands, 64 // bands
        self.t, self.fp = [{} for _ in range(bands)], {}

    def _keys(self, h):
        return [(h >> (i * self.w)) & ((1 << self.w) - 1) for i in range(self.nb)]

    def query(self, h, k=3):
        if not isinstance(k, int) or isinstance(k, bool) or not 0 <= k <= 64:
            raise ValueError("Hamming threshold must be between 0 and 64")
        for t, key in zip(self.t, self._keys(h)):
            for doc in t.get(key, ()):
                if hamming(h, self.fp[doc]) <= k:
                    return doc
        return None

    def add(self, doc, h):
        if doc in self.fp:
            for table, key in zip(self.t, self._keys(self.fp[doc])):
                bucket = table.get(key, [])
                table[key] = [item for item in bucket if item != doc]
                if not table[key]:
                    del table[key]
        self.fp[doc] = h
        for table, key in zip(self.t, self._keys(h)):
            table.setdefault(key, []).append(doc)


# ---------------------------------------------------------------- graph
def _np():
    import numpy as np
    return np


class CSRGraph:
    def __init__(self, n, src, dst):
        np = _np()
        if not isinstance(n, int) or isinstance(n, bool) or n < 1:
            raise ValueError("graph must contain at least one node")
        raw_src, raw_dst = np.asarray(src), np.asarray(dst)
        if raw_src.ndim != 1 or raw_dst.ndim != 1 or raw_src.shape != raw_dst.shape:
            raise ValueError("source and destination arrays must be 1-D and have equal lengths")
        if not np.issubdtype(raw_src.dtype, np.integer) or not np.issubdtype(raw_dst.dtype, np.integer):
            raise TypeError("edge endpoints must be integers")
        src, dst = raw_src.astype(np.int64, copy=False), raw_dst.astype(np.int64, copy=False)
        if src.size and (src.min() < 0 or src.max() >= n or dst.min() < 0 or dst.max() >= n):
            raise ValueError("edge endpoint is outside graph bounds")
        o = np.argsort(src, kind="stable")
        self.n, self.dst = n, dst[o]
        self.indptr = np.zeros(n + 1, np.int64)
        np.cumsum(np.bincount(src, minlength=n), out=self.indptr[1:])

    @property
    def outdeg(self):
        return _np().diff(self.indptr)


def pagerank(g, d=0.85, tol=1e-10, max_iter=200):
    np = _np()
    if isinstance(d, bool) or not isinstance(d, (int, float)) or not math.isfinite(d) or not 0.0 <= d < 1.0:
        raise ValueError("damping factor must be finite and in [0, 1)")
    if (
        isinstance(tol, bool)
        or not isinstance(tol, (int, float))
        or not math.isfinite(tol)
        or tol <= 0
    ):
        raise ValueError("tolerance must be finite and positive")
    if not isinstance(max_iter, int) or isinstance(max_iter, bool) or max_iter < 1:
        raise ValueError("max_iter must be a positive integer")
    n, deg = g.n, g.outdeg
    src, safe, r = np.repeat(np.arange(n), deg), np.maximum(deg, 1), np.full(n, 1.0 / n)
    for _ in range(max_iter):
        c = np.where(deg > 0, r / safe, 0.0)
        new = (1 - d) / n + d * (np.bincount(g.dst, weights=c[src], minlength=n) + r[deg == 0].sum() / n)
        done = np.abs(new - r).sum() < tol
        r = new
        if done:
            break
    return r


def scc(g):
    """Iterative Tarjan. Returns (component id per node, component count)."""
    ip, dst, n = g.indptr.tolist(), g.dst.tolist(), g.n
    idx, low, on, comp = [-1] * n, [0] * n, [False] * n, [-1] * n
    st, counter, c = [], 0, 0
    for root in range(n):
        if idx[root] != -1:
            continue
        idx[root] = low[root] = counter; counter += 1
        st.append(root); on[root] = True
        work = [(root, ip[root])]
        while work:
            v, p = work.pop()
            if p < ip[v + 1]:
                work.append((v, p + 1))
                w = dst[p]
                if idx[w] == -1:
                    idx[w] = low[w] = counter; counter += 1
                    st.append(w); on[w] = True
                    work.append((w, ip[w]))
                elif on[w]:
                    low[v] = min(low[v], idx[w])
            else:
                if low[v] == idx[v]:
                    while True:
                        w = st.pop(); on[w] = False; comp[w] = c
                        if w == v:
                            break
                    c += 1
                if work:
                    u = work[-1][0]
                    low[u] = min(low[u], low[v])
    return comp, c


# ---------------------------------------------------------------- robots
def parse_robots(text, agent="*"):
    """Parse robots groups and combine all groups matching the most specific agent token."""
    groups, agents, rules = [], [], []
    has_directive = False

    def finish():
        if agents:
            groups.append((tuple(agents), list(rules)))

    for raw in text.splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line or ":" not in line:
            continue
        key, value = (part.strip() for part in line.split(":", 1))
        key = key.lower()
        if key == "user-agent":
            if has_directive:
                finish()
                agents, rules = [], []
                has_directive = False
            if value:
                agents.append(value.lower())
        elif key in ("allow", "disallow") and agents:
            has_directive = True
            if value:
                rules.append((key == "allow", value))
    finish()

    token = str(agent).lower()
    matching = [
        (len(candidate), group_rules)
        for group_agents, group_rules in groups
        for candidate in group_agents
        if candidate == "*" or (candidate and candidate in token)
    ]
    specific = [length for length, _ in matching if length > 1]
    best = max(specific) if specific else 1 if any(length == 1 for length, _ in matching) else 0
    return [rule for length, group_rules in matching if length == best for rule in group_rules]


def allowed(rules, path):
    """Apply longest-match Allow/Disallow rules, including * wildcards and terminal $."""
    best, result = -1, True
    for allow, pattern in rules:
        anchored = pattern.endswith("$")
        body = pattern[:-1] if anchored else pattern
        expression = "^" + re.escape(body).replace(r"\*", ".*")
        if anchored:
            expression += "$"
        if re.search(expression, path) is None:
            continue
        specificity = len(body.replace("*", ""))
        if specificity > best or (specificity == best and allow):
            best, result = specificity, allow
    return result


# ---------------------------------------------------------------- selftest
def selftest():
    import random
    np = _np()
    try:
        Frontier(-1)
        raise AssertionError("negative politeness delay accepted")
    except ValueError:
        pass
    try:
        simhash("text", 0)
        raise AssertionError("zero shingle size accepted")
    except ValueError:
        pass
    hosts = [f"h{i}.example" for i in range(4000)]
    r = Ring(["n1", "n2", "n3", "n4"])
    before = {h: r.node_for(h) for h in hosts}
    r.add("n5")
    moved = sum(before[h] != r.node_for(h) for h in hosts) / len(hosts)
    assert moved < 0.30, moved

    f = Frontier(1.0)
    for i in range(3):
        f.push("a.com", f"/{i}", 0)
    assert f.pop_ready(0) == ("a.com", "/0") and f.pop_ready(0.5) is None
    assert f.pop_ready(1.0) == ("a.com", "/1")

    b = Bloom(10000, 0.01)
    for i in range(10000):
        b.add(f"u{i}")
    assert all(f"u{i}" in b for i in range(10000))
    fpr = sum(f"x{i}" in b for i in range(10000)) / 10000
    assert fpr < 0.03, fpr

    hl = HLL(12)
    for i in range(50000):
        hl.add(f"host{i}")
    assert abs(hl.count() - 50000) / 50000 < 0.05, hl.count()

    rnd, lsh, hs = random.Random(1), LSH(), []
    for i in range(2000):
        x = rnd.getrandbits(64)
        hs.append(x)
        lsh.add(i, x)
    for i in range(0, 2000, 7):
        y = hs[i]
        for bit in rnd.sample(range(64), 3):
            y ^= 1 << bit
        assert lsh.query(y, 3) is not None
    assert lsh.query(rnd.getrandbits(64), 3) is None

    a = simhash("the quick brown fox jumps over the lazy dog near the river bank today")
    a2 = simhash("the quick brown fox jumps over the lazy dog near the river bank now")
    c = simhash("quantum chromodynamics describes strong interaction between quarks")
    assert hamming(a, a2) < hamming(a, c)

    try:
        CSRGraph(3, [0], [3])
        raise AssertionError("out-of-range graph edge accepted")
    except ValueError:
        pass
    g = CSRGraph(4, [0, 1, 2, 3, 3], [2, 2, 0, 2, 0])
    pr = pagerank(g)
    assert abs(pr.sum() - 1) < 1e-8 and int(np.argmax(pr)) == 2

    g2 = CSRGraph(6, [0, 1, 2, 3, 4, 2], [1, 2, 0, 4, 5, 3])
    comp, k = scc(g2)
    assert k == 4 and comp[0] == comp[1] == comp[2] and comp[3] != comp[4]
    n = 200000  # deep chain: must not hit recursion limit
    assert scc(CSRGraph(n, list(range(n - 1)), list(range(1, n))))[1] == n

    ru = parse_robots("User-agent: *\nDisallow: /private\nAllow: /private/open")
    assert not allowed(ru, "/private/x") and allowed(ru, "/private/open/y") and allowed(ru, "/pub")
    print("selftest: all OK")


def bench():
    np = _np()
    rng = np.random.default_rng(0)
    n, m = 200_000, 1_000_000
    g = CSRGraph(n, rng.integers(0, n, m), rng.integers(0, n, m))
    t = time.perf_counter(); pr = pagerank(g); t1 = time.perf_counter() - t
    t = time.perf_counter(); _, k = scc(g); t2 = time.perf_counter() - t
    r = Ring([f"w{i}" for i in range(16)])
    t = time.perf_counter()
    for i in range(100_000):
        r.node_for(f"host{i}")
    t3 = time.perf_counter() - t
    print(f"pagerank  {n} nodes / {m} edges: {t1:.2f}s  (sum={pr.sum():.6f})")
    print(f"scc       {k} components: {t2:.2f}s")
    print(f"ring      100k lookups: {t3:.2f}s")


if __name__ == "__main__":
    {"selftest": selftest, "bench": bench}.get(sys.argv[1] if len(sys.argv) > 1 else "", lambda: print(__doc__))()
