# Served-request routing — end-to-end effect (measured with cache affinity decisive)

This branch exists so the served-request fix (PR #1) can be measured end-to-end.
That fix corrects *which request* the router makes its decision for; on the stock
load balancer, cache overlap does not drive worker selection, so the fix alone
does not change the served worker. Cache overlap only becomes decisive with the
companion affinity fix (PR #2). To isolate the served-request fix we therefore
hold the affinity fix constant and vary only the served-request fix:

- **buggy** = `fix/router-cache-affinity` (affinity fix only; served-request bug present)
- **fixed** = `bench/a1-e2e-with-a3` (this branch; both fixes)

`benchmarks/measure_a1_e2e.py` drives the real router. Each trial warms worker w1
with a prefix A and w2 with a different prefix C, then sends the follow-up turn
B (= A + new) under WSPT with a pre-seeded competitor whose prefix is C and whose
WSPT score is highest — so the scheduler pops the competitor ahead of B. With the
bug, the router decides for the *popped competitor* (→ w2, which holds C, not A)
and serves B there; with the fix, it decides for B (→ w1, which holds A).

## Result — 1×A100, Qwen2.5-7B, 30K prefix + 2K new, 8 trials/arm

| Metric | buggy | fixed |
|---|---|---|
| Decided for the competitor (wrong request) | 8/8 | 0/8 |
| B served on worker | w2 (cold) ×8 | w1 (cache holder) ×8 |
| Cache miss | 8/8 | 0/8 |
| Median end-to-end TTFT | 3.37 s | **0.46 s** |
| **Speedup** | — | **7.3× median** (6.1× mean) |

A miss re-prefills the full 30K-token prompt; a hit prefills only the ~2K new
tokens. The effect only appears with the affinity fix in place — which is why the
two changes are complementary but shipped as separate PRs.

## Reproduce

Two vLLM workers with prefix caching on ports 8001/8002 (Qwen2.5-7B,
`--max-model-len 32768 --enable-prefix-caching`), then:

```bash
# on this branch:
python benchmarks/measure_a1_e2e.py --label fixed --trials 8 --out a1_fixed.jsonl
git checkout fix/router-cache-affinity
python benchmarks/measure_a1_e2e.py --label buggy --trials 8 --out a1_buggy.jsonl
```

The harness sets `settings.tokenizer_load_from_file=True` so the router uses the
model's real tokenizer.
