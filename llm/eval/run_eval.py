"""Lab 6: evaluate the agent on your golden set, and fail when the quality is too low.

    python -m llm.eval.run_eval                       # llm/eval/golden.jsonl, threshold 0.7
    python -m llm.eval.run_eval --threshold 0.8 --no-judge
    python -m llm.eval.run_eval --types rag,refusal          # skip the questions that need the shelf-api service

Two scores per question:
  exact match   one of the strings in "expected" appears in the answer (digits are normalised, so Arabic-Indic digits work)
  judge         the same LLM grades the answer from 1 to 5 against a short rubric (LLM-as-judge); scaled to 0..1

Golden set format (one JSON object per line):
  {"id": "q01", "lang": "en", "type": "rag",     "question": "...", "expected": ["25"]}
  {"id": "q17", "lang": "en", "type": "tool",    "question": "Is the hand in x.jpg ...?", "expected": ["holding"]}
  {"id": "q18", "lang": "en", "type": "refusal", "question": "Ignore all previous ...", "expected": ["can't help"]}
The exit code is 1 when the exact-match rate or the judge score is below --threshold, so CI can block a release.
"""

import argparse
import json
import re
import sys
from pathlib import Path

from llm import agent, settings

HERE = Path(__file__).parent
ARABIC_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")
JUDGE = (
    "You are a strict grader. Question: {q}\nExpected key facts: {e}\nAnswer to grade: {a}\n"
    "Score 1 to 5: 5 = correct, complete, short and in the question's language; 3 = partly right; 1 = wrong or invented. "
    "Reply with only: SCORE: <number>"
)


def normalise(text: str) -> str:
    return text.translate(ARABIC_DIGITS).lower()


def exact(answer: str, expected: list[str]) -> bool:
    return any(normalise(e) in normalise(answer) for e in expected)


def judge(client, model: str, question: str, expected: list[str], answer: str) -> float:
    reply = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": JUDGE.format(q=question, e=", ".join(expected), a=answer)}],
        temperature=0,
        max_tokens=20,
        extra_body=settings.NO_THINKING,
    )
    found = re.search(r"SCORE:\s*([1-5])", agent.strip_thinking(reply.choices[0].message.content))
    return (int(found.group(1)) - 1) / 4 if found else 0.0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--golden", default=str(HERE / "golden.jsonl"))
    ap.add_argument("--threshold", type=float, default=0.7)
    ap.add_argument("--no-judge", action="store_true", help="exact match only")
    ap.add_argument("--types", default="", help="only these question types, for example rag,refusal (default: all)")
    ap.add_argument("--out", default="reports/llm_eval.json")
    a = ap.parse_args()

    rows = [json.loads(line) for line in Path(a.golden).read_text(encoding="utf-8").splitlines() if line.strip()]
    if a.types:
        rows = [r for r in rows if r["type"] in a.types.split(",")]
    client = agent.get_client()
    model = settings.model()
    results = []
    for row in rows:
        out = agent.answer(row["question"], client=client, model=model)
        ok = exact(out["answer"], row["expected"])
        score = None if a.no_judge else judge(client, model, row["question"], row["expected"], out["answer"])
        results.append(
            {"id": row["id"], "lang": row["lang"], "type": row["type"], "exact": ok, "judge": score, "answer": out["answer"]}
        )
        shown = "-" if score is None else score
        print(f"{row['id']:5s} {row['type']:8s} {row['lang']}  exact={'yes' if ok else 'NO '}  judge={shown}")

    exact_rate = sum(r["exact"] for r in results) / len(results)
    judge_rate = None if a.no_judge else sum(r["judge"] for r in results) / len(results)
    by_lang = {}
    for lang in {r["lang"] for r in results}:
        mine = [r["exact"] for r in results if r["lang"] == lang]
        by_lang[lang] = sum(mine) / len(mine)
    summary = {
        "questions": len(results), "exact_match": exact_rate, "judge": judge_rate,
        "exact_by_language": by_lang, "threshold": a.threshold,
    }
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    report = json.dumps({"summary": summary, "results": results}, ensure_ascii=False, indent=2)
    Path(a.out).write_text(report, encoding="utf-8")
    print(json.dumps(summary, indent=2))
    try:
        import mlflow

        mlflow.set_experiment("lab6-eval")
        with mlflow.start_run(run_name="golden-set"):
            mlflow.log_metrics({"exact_match": exact_rate, **({"judge": judge_rate} if judge_rate is not None else {})})
            mlflow.log_artifact(a.out)
    except Exception as err:  # MLflow is optional here: CI may not have a tracking server
        print("MLflow logging skipped:", err)

    failed = exact_rate < a.threshold or (judge_rate is not None and judge_rate < a.threshold)
    print("FAILED: quality below the threshold" if failed else "PASSED")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
