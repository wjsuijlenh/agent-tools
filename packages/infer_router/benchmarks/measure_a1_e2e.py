"""Isolate the served-request fix's end-to-end effect, with cache affinity decisive.

The served-request fix alone changes routing *intent* but not the served worker
on the stock load balancer (cache overlap isn't decisive until the affinity fix,
PR #2). So to measure it we hold the affinity fix constant and vary only the
served-request fix, by running on two branches of the fork:
  - buggy = `fix/router-cache-affinity`  (affinity fix only; the served-request bug present)
  - fixed = `bench/a1-e2e-with-a3`       (this branch: served-request fix + affinity fix)

Scenario per trial (the case where the bug bites):
  - warm w1 with prefix A, warm w2 with a different prefix C (real vLLM caches);
  - agent turn B = A + new  -> its prefix A is cached on w1;
  - WSPT + a pre-seeded competitor whose hint is prefix C and whose WSPT score is
    highest, so get_next_request() pops the competitor ahead of B;
  - send B through the real router, time client TTFT and record the served worker.
With affinity decisive: the fixed router routes for B -> w1 (HIT); the buggy one
routes for the popped competitor -> w2 (MISS, w2 holds C not A).

Run once per branch (editable install reflects the checked-out tree; needs two
vLLM workers on 8001/8002 and `settings.tokenizer_load_from_file=True`, which the
harness sets):
  # on this branch (fixed):
  python measure_a1_e2e.py --label fixed --trials 8 --out a1_fixed.jsonl
  # on fix/router-cache-affinity (buggy):
  python measure_a1_e2e.py --label buggy --trials 8 --out a1_buggy.jsonl
"""

import argparse
import json
import os
import sys
import time
import uuid

import httpx
from loguru import logger

logger.remove()
logger.add(sys.stdout, format="{message}", level="INFO")

MODEL = "Qwen/Qwen2.5-7B-Instruct"
W1_URL, W2_URL = "http://127.0.0.1:8001", "http://127.0.0.1:8002"


def make_text(tok, nonce, n):
    unit = ("The inference router must forward each request to the worker that "
            "already holds its prompt prefix in the KV cache. ")
    ids = tok(f"[ctx {nonce}] ", add_special_tokens=False).input_ids
    ids += tok(unit, add_special_tokens=False).input_ids * (n // 10 + 1)
    return tok.decode(ids[:n])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True, help="fixed | buggy")
    ap.add_argument("--trials", type=int, default=8)
    ap.add_argument("--prefix-tokens", type=int, default=30_000)
    ap.add_argument("--new-tokens", type=int, default=2_000)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    os.environ.setdefault("ENABLE_AUTH", "false")
    from fastapi.testclient import TestClient
    from transformers import AutoTokenizer

    from openjiuwentools.infer_router.api import server
    from openjiuwentools.infer_router.config.config import create_settings, settings
    from openjiuwentools.infer_router.schemas.agent_hints import RouteHint, WorkerInfo, WorkerType

    settings.tokenizer_load_from_file = True  # real tokenizer (avoid the char-ordinal fallback)
    cfg = create_settings()
    cfg.enable_auth = False
    cfg.kv_cache_enable_radix_tree = True
    cfg.kv_event_mode = "inner_event"
    cfg.default_scheduling_strategy = "WSPT"
    cfg.tokenizer_load_from_file = True
    app = server.create_app(cfg)

    tok = AutoTokenizer.from_pretrained(MODEL)

    def mkw(wid, url, grp):
        return WorkerInfo(worker_id=wid, model=MODEL, url=url, group=grp,
                          worker_type=WorkerType.COMBINED, current_load=0.0)

    w1, w2 = mkw("w1", W1_URL, "g1"), mkw("w2", W2_URL, "g2")

    def register_both():
        server.worker_manager.workers = {"w1": w1, "w2": w2}
        server.worker_manager.groups = {}
        server.worker_manager.add_to_group(w1)
        server.worker_manager.add_to_group(w2)

    chosen = []
    real_route = server.router.route_to_workers

    def route_spy(hint, *a, **k):
        pid, did = real_route(hint, *a, **k)
        chosen.append((pid, getattr(hint, "request_id", "?")))
        return pid, did

    server.router.route_to_workers = route_spy

    raw = httpx.Client()
    outf = open(args.out, "w")
    with TestClient(app) as client:
        for i in range(args.trials):
            nonce = uuid.uuid4().hex[:8]
            a_text = make_text(tok, f"A-{nonce}", args.prefix_tokens)
            c_text = make_text(tok, f"C-{nonce}", args.prefix_tokens)
            b_text = a_text + make_text(tok, f"N-{nonce}", args.new_tokens)
            c_ids = tok(c_text, add_special_tokens=False).input_ids

            register_both()
            # warm w1 with A, w2 with C (real vLLM prefix caches)
            raw.post(f"{W1_URL}/v1/completions",
                     json={"model": MODEL, "prompt": a_text, "max_tokens": 1, "temperature": 0.0},
                     timeout=600.0).raise_for_status()
            raw.post(f"{W2_URL}/v1/completions",
                     json={"model": MODEL, "prompt": c_text, "max_tokens": 1, "temperature": 0.0},
                     timeout=600.0).raise_for_status()

            # ground truth: C-tokens belong on w2, everything else (A, B) on w1
            def gt(token_ids, model, *a, _c=c_ids, **k):
                return {"w2": len(token_ids)} if list(token_ids) == list(_c) else {"w1": len(token_ids)}

            server.kvcache_manager.find_matches = gt

            # WSPT + a competitor (prefix C) that pops ahead of B
            server.scheduler.set_strategy("WSPT")
            server.scheduler.global_queue.clear()
            competitor = RouteHint(
                priority=1000, estimated_output_tokens=1, next_turn_prefill=False,
                request_id=f"competitor-{nonce}", model=MODEL, token_ids=list(c_ids),
            )
            server.scheduler.submit(competitor, overlap_scores={"w2": len(c_ids)})

            register_both()
            chosen.clear()
            t0 = time.perf_counter()
            r = client.post("/v1/completions",
                            json={"model": MODEL, "prompt": b_text, "max_tokens": 1,
                                  "temperature": 0.0, "stream": False})
            dt_ms = (time.perf_counter() - t0) * 1000.0
            r.raise_for_status()

            served, routed_for = chosen[-1] if chosen else ("?", "?")
            hit = served == "w1"
            routed_for_competitor = str(routed_for).startswith("competitor")
            row = {"label": args.label, "trial": i, "served": served, "hit": hit,
                   "routed_for_competitor": routed_for_competitor, "ttft_ms": round(dt_ms, 1)}
            outf.write(json.dumps(row) + "\n")
            outf.flush()
            logger.info(f"[{args.label}] t{i:2d}: routed_for={'competitor' if routed_for_competitor else 'B'} "
                        f"served={served} {'HIT ' if hit else 'MISS'} TTFT={dt_ms/1000:.3f}s")
    outf.close()
    logger.info(f"[{args.label}] done -> {args.out}")


if __name__ == "__main__":
    main()
