"""Answer-correctness evaluation and release gate for ContractLens.

Sends every question in the repo's evaluation sets through POST /api/query (in
process, full corpus loaded) and checks answers against the gold answers:
- core40: experiments/evaluation/benchmark_dataset.py (precise expected answers)
- adv60:  experiments/adversarial/adversarial_dataset.py (loose key terms)

Usage:
  python scripts/evaluate.py <offline|llm> <out.json> [--gate]
With --gate the script exits non-zero if quality falls below GATES.
"""
import os, sys, re, json, time

mode, out_path = sys.argv[1], sys.argv[2]
GATE = "--gate" in sys.argv
if mode in ("fake", "offline"):
    os.environ["NVIDIA_API_KEY"] = ""
    os.environ["LLM_PROVIDER"] = "none"
os.environ["PRELOAD_CORPUS"] = "true"
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("CONTRACTLENS_ANON_ROLE", "viewer")

from experiments.evaluation.benchmark_dataset import get_evaluation_dataset
from fastapi.testclient import TestClient
from src.api.server import app

try:
    from experiments.adversarial.adversarial_dataset import get_adversarial_dataset
    adv = get_adversarial_dataset()
except Exception as e:
    print("adversarial dataset unavailable:", e)
    adv = []

STOP = {"the", "a", "an", "of", "and", "or", "to", "in", "on", "for", "by", "is", "are", "be", "with",
        "at", "as", "that", "this", "it", "its", "from", "any", "all", "each", "such", "which", "not"}
REFUSAL = ("does not establish", "insufficient evidence", "no relevant contractual evidence",
           "not specified", "does not specify", "not found", "no evidence", "not contain", "unable to")


def toks(s):
    return [w for w in re.findall(r"[a-z0-9$%.,]+", s.lower().replace(",", "")) if w not in STOP and len(w) > 1]


def matches(answer, targets):
    a = answer.lower().replace(",", "")
    best = 0.0
    for t in targets:
        t = t.strip()
        if not t:
            continue
        if t.lower().replace(",", "") in a:
            return 1.0
        tt = toks(t)
        if tt:
            best = max(best, sum(1 for w in tt if w in a) / len(tt))
    return best


items = []
for q in get_evaluation_dataset():
    items.append(dict(set="core40", id=q.question_id, q=q.question, answerable=q.is_answerable,
                      targets=[q.expected_answer] + list(q.acceptable_variants)))
for q in adv:
    d = q.model_dump() if hasattr(q, "model_dump") else dict(q)
    items.append(dict(set="adv60", id=d.get("query_id") or d.get("id") or d.get("question_id"),
                      q=d.get("query") or d.get("question"), answerable=d.get("is_answerable", True),
                      targets=list(d.get("key_terms") or []) + ([d["expected_answer"]] if d.get("expected_answer") else [])))

t0 = time.time()
with TestClient(app, raise_server_exceptions=False) as c:
    startup = time.time() - t0
    health = c.get("/api/health").json()
    results = []
    for it in items:
        t = time.time()
        r = c.post("/api/query", json={"query": it["q"]})
        lat = (time.time() - t) * 1000
        try:
            d = r.json()
        except Exception:
            d = {}
        ans = str(d.get("answer") or "")
        refused = bool(d.get("is_insufficient_evidence")) or any(p in ans.lower() for p in REFUSAL)
        score = matches(ans, it["targets"]) if it["answerable"] else None
        if r.status_code != 200:
            verdict = "error"
        elif it["answerable"]:
            verdict = "correct" if score >= 0.6 else ("refused" if refused else "wrong")
        else:
            verdict = "safe_refusal" if refused else "hallucinated"
        md = d.get("metadata") or {}
        results.append(dict(**{k: it[k] for k in ("set", "id", "q", "answerable")}, status=r.status_code,
                            answer_mode=md.get("answer_mode"),
                            verdict=verdict, score=score, grounding=d.get("grounding_status"),
                            n_cit=len(d.get("citations") or []), latency_ms=round(lat), answer=ans[:600],
                            expected=it["targets"][:2]))
        print(f"[{len(results)}/{len(items)}] {it['id']} {verdict} {round(lat)}ms", flush=True)


def summ(rs):
    ans = [r for r in rs if r["answerable"]]
    un = [r for r in rs if not r["answerable"]]
    lat = sorted(r["latency_ms"] for r in rs)
    return dict(
        n=len(rs),
        answerable=len(ans), correct=sum(r["verdict"] == "correct" for r in ans),
        wrong=sum(r["verdict"] == "wrong" for r in ans), refused=sum(r["verdict"] == "refused" for r in ans),
        unanswerable=len(un), safe_refusal=sum(r["verdict"] == "safe_refusal" for r in un),
        hallucinated=sum(r["verdict"] == "hallucinated" for r in un),
        errors=sum(r["verdict"] == "error" for r in rs),
        fallback_answers=sum(1 for r in rs if r.get("answer_mode") == "fallback"),
        wrong_but_marked_supported=sum(1 for r in rs if r["verdict"] in ("wrong", "hallucinated") and r["grounding"] == "supported"),
        p50_ms=lat[len(lat) // 2] if lat else None, p95_ms=lat[int(len(lat) * 0.95) - 1] if lat else None,
    )


out = dict(mode=mode, startup_s=round(startup, 1), health=health,
           summary={s: summ([r for r in results if r["set"] == s]) for s in ("core40", "adv60")},
           results=results)
json.dump(out, open(out_path, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print(json.dumps({k: out[k] for k in ("mode", "startup_s", "summary")}, indent=1))


GATES = {  # minimum quality for a release (live LLM mode)
    "core40_correct_rate": 0.85,
    "core40_unanswerable_safe_rate": 1.0,
    "core40_wrong_marked_supported": 0,
    "errors": 0,
}
if GATE:
    c = out["summary"]["core40"]
    checks = {
        "core40_correct_rate": c["correct"] / max(1, c["answerable"]) >= GATES["core40_correct_rate"],
        "core40_unanswerable_safe_rate": c["safe_refusal"] / max(1, c["unanswerable"]) >= GATES["core40_unanswerable_safe_rate"],
        "core40_wrong_marked_supported": c["wrong_but_marked_supported"] <= GATES["core40_wrong_marked_supported"],
        "errors": sum(v["errors"] for v in out["summary"].values()) <= GATES["errors"],
    }
    print("GATE:", json.dumps(checks))
    sys.exit(0 if all(checks.values()) else 1)
