"""Evidence-grounded qualitative judge for the complete scored run."""

import json
import os
from collections import defaultdict
from pathlib import Path

from agent.reasoning import run_structured

CODE = Path(__file__).resolve().parents[1]
ROOT = CODE.parent
SCHEMA = CODE / "agent/schemas/llm_judge.schema.json"


def run_judge(model=None):
    trace_path = CODE / "evaluation/scored_agent_traces.jsonl"
    if not trace_path.is_file():
        raise RuntimeError("Scored agent traces are missing")
    traces = [json.loads(line) for line in trace_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    evidence_by_case = {}
    decision_trace_path = CODE / "evaluation/llm_decision_traces.jsonl"
    if not decision_trace_path.is_file():
        raise RuntimeError("LLM decision evidence traces are missing")
    for line in decision_trace_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        batch = json.loads(line)
        for item in batch["input"]["cases"]:
            evidence_by_case[item["request"]["case_id"]] = {
                "candidate_metrics": item["evidence_options"],
                "completed_comparisons": item["completed_comparisons"],
                "creative_evidence": item["creative_evidence"],
                "request_evidence_refs": item["evidence_refs"],
            }
    grouped = defaultdict(list)
    for trace in traces:
        if "model_decision" not in trace:
            raise RuntimeError(f"No LLM decision trace for {trace['case_id']}; run the agent with --reasoning codex")
        request, plan = trace["request"], trace["plan"]
        grouped[request["campaign_id"]].append({
            "request": {key: request.get(key) for key in ("case_id", "objective", "question", "success_event",
                "secondary_metric", "secondary_operator", "secondary_limit_pct", "budget_usd", "as_of")},
            "decision_metrics": json.loads(plan["decision_metrics_json"]),
            "allocations": json.loads(plan["allocations_json"]),
            "unallocated_budget_usd": float(plan["unallocated_budget_usd"]),
            "creative_recommendations": json.loads(plan["creative_recommendations_json"]),
            "comparisons": json.loads(plan["comparisons_json"]),
            "evidence_refs": json.loads(plan["evidence_refs_json"]),
            "retrieved_evidence": evidence_by_case.get(request["case_id"], {}),
            "rationale": plan["rationale"],
            "model_decision": trace["model_decision"],
        })
    judge_model = model or os.environ.get("CODEX_JUDGE_MODEL", "gpt-6.1-terra")
    rubric = (
        "Act as a skeptical independent evaluator of marketing-budget recommendations. Score each case from 0 to 2 "
        "in each requested dimension: 0 = materially wrong/unsupported, 1 = mixed or incomplete, 2 = well supported. "
        "Check objective alignment against request.objective and success_event; never reward click volume when the "
        "business outcome differs. Check metric interpretation, guardrail status and threshold, whether citations and "
        "data actually support claims, uncertainty/sample size/incomplete outcomes, and whether creative edits or tests "
        "are grounded and avoid causal overclaim. Do not assume the planner is correct. If evidence is missing, score "
        "down and identify the precise issue. Do not invent facts. Evaluate all supplied cases exactly once."
    )
    evaluations, traces_out = [], []
    usage_totals = {"calls": 0, "input_tokens": 0, "output_tokens": 0}
    for campaign, cases in grouped.items():
        prompt = rubric + "\n\nCases to evaluate (JSON):\n" + json.dumps(cases, ensure_ascii=False, separators=(",", ":"))
        response, usage = run_structured(prompt, SCHEMA, model=judge_model, timeout=360)
        result = response.get("evaluations", [])
        expected = {case["request"]["case_id"] for case in cases}
        actual = [item.get("case_id") for item in result]
        if len(actual) != len(set(actual)) or set(actual) != expected:
            raise RuntimeError(f"Judge response coverage mismatch for {campaign}")
        evaluations.extend(result)
        traces_out.append({"campaign_id": campaign, "case_ids": sorted(expected), "input": cases,
                           "output": response, "usage": usage})
        for key in usage_totals:
            usage_totals[key] += usage[key]

    evaluations.sort(key=lambda item: next(i for i, trace in enumerate(traces)
                                            if trace["case_id"] == item["case_id"]))
    dimensions = ("objective_alignment", "metric_interpretation", "guardrail_reasoning", "evidence_support",
                  "uncertainty_handling", "creative_or_test_quality")
    report = {"judge_model": judge_model, "cases_judged": len(evaluations), "dimensions": {},
              "unsupported_claims_reported": sum(len(item["unsupported_or_inconsistent_claims"]) for item in evaluations),
              "evaluations": evaluations, "usage": usage_totals}
    for dimension in dimensions:
        scores = [item[dimension] for item in evaluations]
        report["dimensions"][dimension] = {"mean_score_out_of_2": round(sum(scores) / len(scores), 3) if scores else None,
                                            "score_0": sum(value == 0 for value in scores),
                                            "score_1": sum(value == 1 for value in scores),
                                            "score_2": sum(value == 2 for value in scores)}
    (CODE / "evaluation/llm_judge_results.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with (CODE / "evaluation/llm_judge_traces.jsonl").open("w", encoding="utf-8", newline="\n") as stream:
        for trace in traces_out:
            stream.write(json.dumps(trace, ensure_ascii=False, separators=(",", ":")) + "\n")
    usage_path = CODE / "evaluation/llm_usage.json"
    if usage_path.is_file():
        usage_report = json.loads(usage_path.read_text(encoding="utf-8"))
        usage_report["evaluation_judge"] = {"model": judge_model, **usage_totals}
        usage_report["total_tokens"] += usage_totals["input_tokens"] + usage_totals["output_tokens"]
        usage_report["all_model_calls"] = (usage_report["reasoning"]["calls"] +
            usage_report["creative_vision"].get("calls", 0) + usage_totals["calls"])
        usage_path.write_text(json.dumps(usage_report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    result = run_judge()
    print(json.dumps({"cases_judged": result["cases_judged"], "dimensions": result["dimensions"],
                      "usage": result["usage"]}, indent=2))
