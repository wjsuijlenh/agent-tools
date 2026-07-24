"""Does the router send a request to the worker that holds its prefix? (A3)

Before the affinity-decisive fix, KV-cache overlap did not drive worker selection:
the never-learning LinTS score dominated, so a request whose prefix is cached on
worker w1 could be routed to a cold worker anyway. This script measures the fix
end-to-end against two real vLLM workers:

  1. warm w1 (8001) with a large prefix A (real vLLM prefix cache);
  2. send the agent turn B (= A + new) through the REAL router;
  3. report which worker the router chose, and B's TTFT there;
  4. for reference, time the same B on the COLD worker w2 (8002) -- the miss the
     router now avoids by routing on cache overlap.

The KV-overlap lookup (find_matches) is stubbed to ground truth (w1 holds A);
populating the radix tree in-process is out of scope (see test_prefill_overlap.py).
The router DECISION and the real vLLM prefill are real. Requires two vLLM workers
on 8001/8002 (see the A1 PR's benchmarks/RESULTS.md for launch commands).
"""

import os
import sys
import time
import uuid

import httpx
from loguru import logger
from transformers import AutoTokenizer

# This benchmark reports results through loguru (a logging tool) rather than
# print(); a bare "{message}" sink keeps the output as a plain results table.
logger.remove()
logger.add(sys.stdout, format="{message}", level="INFO")

MODEL = "Qwen/Qwen2.5-7B-Instruct"
W1_URL, W2_URL = "http://127.0.0.1:8001", "http://127.0.0.1:8002"
PREFIX_TOKENS, NEW_TOKENS = 6_400, 800


def make_text(tok, nonce, n):
    unit = ("The inference router must forward each request to the worker that "
            "already holds its prompt prefix in the KV cache. ")
    ids = tok(f"[ctx {nonce}] ", add_special_tokens=False).input_ids
    ids += tok(unit, add_special_tokens=False).input_ids * (n // 10 + 1)
    return tok.decode(ids[:n])


def ttft_ms(base_url, prompt, client):
    t0 = time.perf_counter()
    with client.stream("POST", f"{base_url}/v1/completions",
                       json={"model": MODEL, "prompt": prompt, "max_tokens": 4,
                             "temperature": 0.0, "stream": True}, timeout=600.0) as r:
        r.raise_for_status()
        for line in r.iter_lines():
            if line and line.startswith("data:") and line.strip() != "data: [DONE]":
                return (time.perf_counter() - t0) * 1000.0
    return (time.perf_counter() - t0) * 1000.0


def main():
    os.environ.setdefault("ENABLE_AUTH", "false")
    from fastapi.testclient import TestClient

    from openjiuwentools.infer_router.api import server
    from openjiuwentools.infer_router.config.config import create_settings
    from openjiuwentools.infer_router.schemas.agent_hints import WorkerInfo, WorkerType

    cfg = create_settings()
    cfg.enable_auth = False
    cfg.kv_cache_enable_radix_tree = True
    cfg.kv_event_mode = "inner_event"
    app = server.create_app(cfg)

    tok = AutoTokenizer.from_pretrained(MODEL)
    nonce = uuid.uuid4().hex[:8]
    a_text = make_text(tok, f"A-{nonce}", PREFIX_TOKENS)
    b_text = a_text + make_text(tok, f"N-{nonce}", NEW_TOKENS)

    def mkw(wid, url, grp):
        return WorkerInfo(worker_id=wid, model=MODEL, url=url, group=grp,
                          worker_type=WorkerType.COMBINED, current_load=0.0)

    w1, w2 = mkw("w1", W1_URL, "g1"), mkw("w2", W2_URL, "g2")

    # Ground-truth index: w1 holds prefix A (=> the agent turn B belongs on w1).
    def find_matches_stub(token_ids, model, *a, **k):
        return {"w1": len(token_ids)}

    server.kvcache_manager.find_matches = find_matches_stub

    chosen = []
    real_route = server.router.route_to_workers

    def route_spy(hint, *a, **k):
        pid, did = real_route(hint, *a, **k)
        chosen.append(pid)
        return pid, did

    server.router.route_to_workers = route_spy

    raw = httpx.Client()
    with TestClient(app) as client:
        server.worker_manager.workers = {"w1": w1, "w2": w2}
        server.worker_manager.groups = {}
        server.worker_manager.add_to_group(w1)
        server.worker_manager.add_to_group(w2)

        # Warm w1's real vLLM cache with prefix A (route directly to 8001).
        logger.info("warming w1 (8001) with prefix A...")
        raw.post(f"{W1_URL}/v1/completions",
                 json={"model": MODEL, "prompt": a_text, "max_tokens": 1, "temperature": 0.0},
                 timeout=600.0).raise_for_status()

        # Send the agent turn B through the REAL router and time it.
        server.scheduler.global_queue.clear()
        t0 = time.perf_counter()
        r = client.post("/v1/completions",
                        json={"model": MODEL, "prompt": b_text, "max_tokens": 4, "stream": False})
        dt_router = (time.perf_counter() - t0) * 1000.0
        r.raise_for_status()

        # Reference: the same B on the COLD worker w2 (the miss A3 now avoids).
        miss = ttft_ms(W2_URL, b_text, raw)

    served = chosen[-1] if chosen else "?"
    verdict = "cache-holder w1 -> HIT" if served == "w1" else "NOT the cache holder!"
    logger.info("\n=== A3: affinity-decisive routing (real router + real vLLM, A100) ===")
    logger.info(f"  prefix/new tokens        : {PREFIX_TOKENS} / {NEW_TOKENS}")
    logger.info(f"  router routed B to       : {served}   ({verdict})")
    logger.info(f"  B latency via router     : {dt_router / 1000:.3f} s  (routed to {served})")
    logger.info(f"  B TTFT on COLD w2 (ref)  : {miss / 1000:.3f} s  (the miss A3 avoids)")
    if served == "w1":
        speedup = miss / max(dt_router, 1)
        logger.info(f"  => A3 routes to the cached worker; avoided ~{speedup:.1f}x slower cold path.")


if __name__ == "__main__":
    main()
