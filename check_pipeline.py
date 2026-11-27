#!/usr/bin/env python3
"""Black-box check of the Cost-Aware RAG pipeline through its HTTP API (stdlib only).

Usage:   python check_pipeline.py [--base http://127.0.0.1:8000]
IMPORTANT: delete cache.db (and restart the API) first, otherwise earlier runs can turn
the "miss" scenarios into hits. Costs a handful of real Gemini calls if run against the
real backend. Never reads or prints any API key.
"""
import argparse, json, sys, urllib.request

PRICING = {"gemini-3.5-flash-lite": (0.30, 2.50), "gemini-3.6-flash": (0.75, 3.75)}  # $/1M tokens (from app/main.py)
ap = argparse.ArgumentParser(); ap.add_argument("--base", default="http://127.0.0.1:8000")
BASE = ap.parse_args().base.rstrip("/")

def call(path, body=None):
    req = urllib.request.Request(BASE + path, data=None if body is None else json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read())
ask = lambda q: call("/query", {"query": q})
results = []
def check(name, ok, detail=""):
    results.append((name, ok)); print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  — {detail}" if detail else ""))
def info(msg): print(f"  [INFO] {msg}")
def show(tag, r):
    keys = ("status", "model", "model_type", "complexity_score", "similarity", "total_tokens", "estimated_cost_usd",
            "estimated_saved_cost_usd", "quality_fallback", "availability_fallback")
    print(f"  {tag}: " + ", ".join(f"{k}={r[k]}" for k in keys if k in r))
    if "cache_diagnostic" in r: print(f"      cache_diagnostic={r['cache_diagnostic']}")
    if r.get("sources") is not None: print(f"      sources={len(r['sources'])}  answer={r['answer'][:90]!r}")

print("\n== 1. Simple factual question (expect cache MISS, small model, grounded sources)")
q1 = "What is machine learning?"; m0 = call("/metrics"); r1 = ask(q1); show("resp", r1)
check("miss on first ask", r1["status"] == "cache_miss", "if this is a hit, delete cache.db and restart")
if r1["status"] == "cache_miss":
    check("non-empty answer", bool(r1["answer"].strip()))
    check("retrieval returned sources", len(r1["sources"]) >= 1)
    check("small model selected", r1["model_type"] == "small" or r1["quality_fallback"], f"model_type={r1['model_type']}")
    check("token arithmetic", r1["total_tokens"] == r1["input_tokens"] + r1["output_tokens"] and r1["total_tokens"] > 0)
    if r1["model"] in PRICING and not r1["quality_fallback"]:
        p = PRICING[r1["model"]]; exp = (r1["input_tokens"] * p[0] + r1["output_tokens"] * p[1]) / 1e6
        check("cost matches pricing table", abs(r1["estimated_cost_usd"] - exp) < 1e-7, f"{r1['estimated_cost_usd']} vs {exp:.8f}")

print("\n== 2. Exact repeat (expect cache HIT and NO new generation)")
m1 = call("/metrics"); r2 = ask(q1); m2 = call("/metrics"); show("resp", r2)
check("cache hit", r2["status"] == "cache_hit")
check("same answer returned", r2.get("answer") == r1["answer"])
check("similarity ~1.0", r2.get("similarity", 0) >= 0.99)
check("no new tokens spent on hit", m2["total_tokens"] == m1["total_tokens"])
check("hit counted, saved cost reported", m2["cache_hits"] == m1["cache_hits"] + 1 and r2.get("estimated_saved_cost_usd", 0) >= 0)
info(f"gemini_calls before/after hit: {m1['gemini_calls']} -> {m2['gemini_calls']}")

print("\n== 3. Semantically similar rewording (should hit the cache; depends on the embedding model)")
r3 = ask("What does machine learning mean?"); show("resp", r3)
check("paraphrase served from cache", r3["status"] == "cache_hit", "observed " + r3["status"])

print("\n== 4. Unrelated question (expect cache MISS)")
r4 = ask("What is deep learning?"); show("resp", r4)
check("miss for a different topic", r4["status"] == "cache_miss")

print("\n== 5. Question requiring RAG retrieval")
r5 = ask("What is supervised learning?"); show("resp", r5)
check("miss + sources", r5["status"] == "cache_miss" and len(r5.get("sources", [])) >= 1)
if r5.get("sources"): check("retrieved text is about supervised learning", any("supervised" in s["content"].lower() for s in r5["sources"]))

print("\n== 6. Complex question (expect complexity >= 2, large model unless budget/availability fallback)")
r6 = ask("Compare the difference between supervised learning and unsupervised learning."); show("resp", r6)
if r6["status"] == "cache_miss" and r6.get("model"):
    check("complexity score >= 2", r6["complexity_score"] >= 2, f"score={r6['complexity_score']}")
    check("large model selected", r6["model_type"] == "large", f"model_type={r6['model_type']} availability_fallback={r6['availability_fallback']}")
else:
    info("no context retrieved / cache hit, so routing was NOT exercised end-to-end by this request")

print("\n== 7. Question the documents cannot answer (expect refusal, NO model call, zero cost)")
m3 = call("/metrics"); r7 = ask("Who won the football world cup in 2018?"); m4 = call("/metrics"); show("resp", r7)
check("no sources", r7.get("sources") == [])
check("model is None (no LLM call)", r7.get("model") is None)
check("closed-domain refusal text", "could not find" in r7["answer"].lower())
check("zero tokens and zero cost", r7["total_tokens"] == 0 and r7["estimated_cost_usd"] == 0)
check("no tokens added to metrics", m4["total_tokens"] == m3["total_tokens"])
info(f"gemini_calls before/after this no-LLM request: {m3['gemini_calls']} -> {m4['gemini_calls']}")

print("\n== 8. Intent validation: 'advantages' cached, then 'disadvantages' must NOT reuse it")
ask("What are the advantages of machine learning?"); r8 = ask("What are the disadvantages of machine learning?"); show("resp", r8)
check("opposite intent is not a cache hit", r8["status"] == "cache_miss", f"diag={r8.get('cache_diagnostic')}")

print("\n== Summary"); print(f"  /metrics: {call('/metrics')}"); print(f"  /cost:    {call('/cost')}")
failed = [n for n, ok in results if not ok]
print(f"\n{len(results) - len(failed)}/{len(results)} checks passed" + (f"; FAILED: {failed}" if failed else ""))
sys.exit(1 if failed else 0)
