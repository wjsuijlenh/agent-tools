# A3 — making KV-cache affinity decisive in routing

This documents the affinity-decisive fix (dossier A3) end-to-end. It is the
companion to the deterministic unit test `tests/unit/test_cache_affinity_routing.py`
(which proves the routing decision without a GPU) and to the A1 PR's
`RESULTS.md` (which measured what a cache miss costs: 5.6–16× TTFT).

## The defect

In `routing/load_balance.py`, KV-cache overlap only credited a worker's score
when the request was a **same-group re-use** (`if is_same_group and reuse_after > 0`),
and `select_worker`'s single-top-overlap branch selected `max(all_workers, key=score)`.
So for a fresh request the cache-overlap signal contributed nothing, the
never-learning LinTS term dominated, and a worker holding the request's prefix
could lose to a cache-cold worker.

## The fix

1. `calculate_score`: apply an un-gated cache-affinity term (`affinity_base * overlap`)
   to **every** request; keep the same-group-reuse history bonus as an add-on.
2. `select_worker`: when exactly one worker is the clear cache-overlap winner,
   select **that** worker (not the global max-score worker).

## Measured behaviour — real router + real vLLM (A100, Qwen2.5-7B, 2 workers)

`benchmarks/measure_affinity_routing.py` warms worker w1 with a prefix A, then
sends the agent turn B (= A + new) through the **real router** and reports which
worker it chose. (find_matches is stubbed to ground truth — w1 holds A; the router
decision and vLLM prefill are real. Prefix sized to the workers' 8K context here;
the ratio grows with prefix size per the A1 sweep.)

| | `dev` (before) | fixed (after) |
|---|---|---|
| worker chosen for B (3 runs) | **w1, w2, w1** — non-deterministic; misses the cache ~1/3 of the time | **w1 every time** — always the cache holder |
| B latency via router (hit path) | — | **0.264 s** |
| B on cold worker w2 (miss ref) | 0.566 s | 0.566 s |

`dev` routing is a coin-flip driven by LinTS noise; the fix makes cache overlap
decisive, so the served request is routed to the worker that already holds its
prefix. The deterministic unit test pins this: with a clear overlap lead the fixed
selector returns the overlap worker on 25/25 trials (fails on `dev`).

## Why this matters together with A1

A1 (separate PR) ensures the router routes for the request it actually serves;
A3 (this) ensures that intent lands on the cache-holding worker. Only with both
does the 5.6–16× cache-hit TTFT benefit measured in the A1 PR's `RESULTS.md`
actually get realized at runtime.
