# Making KV-cache affinity decisive in routing — end-to-end results

Reproduction material for [openJiuwen-ai/agent-tools#2](https://github.com/openJiuwen-ai/agent-tools/pull/2)
(`fix(infer_router): make KV-cache overlap decisive in worker selection`).

This is the GPU-backed companion to the deterministic unit test
`tests/unit/test_cache_affinity_routing.py`, which ships in that PR and pins the
routing decision without a GPU.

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

## Measured behaviour — end-to-end, real router + real vLLM

`measure_cache_affinity_e2e.py` runs the same agent-turn workload
through the **real router** on `dev` vs the PR branch, 15 independent trials each.
Every trial warms worker w1 with a fresh ~30K-token prefix A, then sends the
follow-up turn B (= A + 2K new) through the router and times the client-observed
TTFT and which worker served it. (The KV-overlap lookup `find_matches` is stubbed
to ground truth — w1 holds A; the router *decision* and the real vLLM prefill are
what we measure.) The PR branch is `dev` plus this change only, so the delta
isolates it.

Setup: 1×A100 80GB, Qwen2.5-7B-Instruct, two vLLM workers at `--max-model-len
32768 --enable-prefix-caching --enforce-eager`, prefix 30K / new 2K.

| Metric | `dev` (before) | fixed (after) |
|---|---|---|
| Follow-up routed to the cache holder | 7/15 (47%) | **15/15 (100%)** |
| Cache-miss rate | **53%** | **0%** |
| Mean end-to-end TTFT | 1.98 s | **0.47 s** — **4.3× faster** |
| Median end-to-end TTFT | 3.29 s | **0.47 s** |
| Max TTFT (tail) | 3.34 s | **0.48 s** |
| Per-request cost: HIT vs MISS | 0.46 s vs 3.31 s (**7.2×**) | — |

`dev` routing is a coin-flip driven by LinTS noise (misses the cache ~half the
time); the fix makes cache overlap decisive, so the follow-up is routed to the
worker that already holds its prefix **every time**. A miss re-prefills the whole
30K-token prompt (~3.3 s); a hit prefills only the ~2K new tokens (~0.46 s). The
deterministic unit test pins the decision: with a clear overlap lead the fixed
selector returns the overlap worker on 25/25 trials (fails on `dev`).

## Notes on running it

- **Tokenizer.** The router's `TokenizerManager` defaults to a character-ordinal
  fallback (`tokenizer_load_from_file=False`); the harness enables the real
  tokenizer through that public config knob so token counts are correct. Without
  it, the fallback inflates the token count ~5× and can distort router
  bookkeeping — a separate issue from the routing change measured here.
- **Two co-resident vLLM workers on one GPU** must be launched **sequentially**
  (w1 fully up, then w2); a parallel launch races on kernel compilation and the
  second engine's memory budget shrinks.

## Relationship to PR #1

[PR #1](https://github.com/openJiuwen-ai/agent-tools/pull/1) ensures the router
routes for the request it actually serves; this PR ensures that intent lands on
the cache-holding worker. Only with both is the cache-hit TTFT benefit realized
at runtime. They are independent changes.
