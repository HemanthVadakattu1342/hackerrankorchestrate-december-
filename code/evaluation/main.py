"""Structural and constraint checks for generated campaign plans."""

import csv
import json
import sqlite3
import subprocess
import sys
import tempfile
from collections import defaultdict
from datetime import date
from pathlib import Path
CODE = Path(__file__).resolve().parents[1]
if str(CODE) not in sys.path:
    sys.path.insert(0, str(CODE))
from agent.constraints import guardrail_passes

ROOT = CODE.parent


def load_db(name, table):
    with sqlite3.connect(ROOT / "dataset" / name) as connection:
        connection.row_factory = sqlite3.Row
        return [dict(row) for row in connection.execute(f'SELECT * FROM "{table}"')]


def main():
    request_rows = list(csv.DictReader((ROOT / "dataset/marketing_requests.csv").open(encoding="utf-8-sig", newline="")))
    plan_rows = list(csv.DictReader((ROOT / "output.csv").open(encoding="utf-8", newline="")))
    requests = {row["case_id"]: row for row in request_rows}
    plans = {row["case_id"]: row for row in plan_rows}
    scopes = {row["scope_id"]: row for row in load_db("case_scopes.sqlite", "case_scopes")}
    deliveries = load_db("delivery_report.sqlite", "delivery_report")
    delivery_lookup = {(row["scope_id"], row["ad_id"]): row for row in deliveries}
    outcomes = load_db("outcome_reports.sqlite", "outcome_reports")
    secondary = load_db("secondary_reports.sqlite", "secondary_reports")
    limits = load_db("ad_limits.sqlite", "ad_limits")
    ads = {row["ad_id"]: row for row in load_db("ads.sqlite", "ads")}
    video_segments = load_db("video_segment_metrics.sqlite", "video_segment_metrics")
    known_sources = {row["report_id"] for row in outcomes + secondary}
    known_sources |= {row["comparison_id"] for row in load_db("ab_tests.sqlite", "ab_tests")}
    known_sources |= {row["segment_report_id"] for row in video_segments}
    known_sources |= {row["limit_id"] for row in limits}
    known_sources |= set(scopes)
    known_sources |= {row["campaign_id"] for row in requests.values()}
    known_sources |= {row["delivery_id"] for row in deliveries}
    known_sources |= set(requests)
    known_sources |= set(ads)
    known_sources |= {row["media_path"].replace("\\", "/") for row in ads.values() if row["media_path"]}
    outcomes_by_id = {row["report_id"]: row for row in outcomes}
    secondary_by_id = {row["report_id"]: row for row in secondary}
    delivery_by_id = {row["delivery_id"]: row for row in deliveries}
    video_segment_by_id = {row["segment_report_id"]: row for row in video_segments}
    failures = defaultdict(list)
    global_issues = []
    if len(plan_rows) != len(request_rows):
        global_issues.append(f"CSV row count is {len(plan_rows)}, expected {len(request_rows)}")
    plan_ids = [row["case_id"] for row in plan_rows]
    if len(plan_ids) != len(set(plan_ids)):
        global_issues.append("duplicate case_id in output.csv")
    expected_ids = [row["case_id"] for row in request_rows]
    if plan_ids != expected_ids:
        global_issues.append("output rows are missing, extra, or reordered relative to input")
    expected_header = ["case_id", "allocations_json", "unallocated_budget_usd", "decision_metrics_json",
                       "creative_recommendations_json", "comparisons_json", "evidence_refs_json", "rationale"]
    if plan_rows and list(plan_rows[0]) != expected_header:
        global_issues.append("CSV header or column order differs from the required schema")
    llm_mode = any("model_selected" in json.loads(row["decision_metrics_json"])[0]
                   for row in plan_rows if json.loads(row["decision_metrics_json"]))
    trace_path = ROOT / "code/evaluation/scored_agent_traces.jsonl"
    if llm_mode and not trace_path.is_file():
        global_issues.append("LLM-mode scored decision traces are missing")
    if llm_mode and trace_path.is_file():
        scored_trace_lines = [json.loads(line) for line in trace_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        trace_ids = [trace.get("case_id") for trace in scored_trace_lines]
        if trace_ids != expected_ids:
            global_issues.append("scored decision trace coverage/order differs from marketing requests")
        if any("model_decision" not in trace for trace in scored_trace_lines):
            global_issues.append("one or more scored traces omit the LLM decision response")
    decision_trace_path = ROOT / "code/evaluation/llm_decision_traces.jsonl"
    if llm_mode and not decision_trace_path.is_file():
        global_issues.append("campaign-batched LLM reasoning traces are missing")
    if llm_mode and decision_trace_path.is_file():
        batches = [json.loads(line) for line in decision_trace_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        batch_ids = [case_id for batch in batches for case_id in batch.get("case_ids", [])]
        if len(batch_ids) != len(set(batch_ids)) or set(batch_ids) != set(expected_ids):
            global_issues.append("campaign-batched LLM reasoning traces do not cover each scored request exactly once")
    for case_id, request in requests.items():
        plan = plans.get(case_id)
        if plan is None:
            failures[case_id].append("missing output row")
            continue
        try:
            allocations = json.loads(plan["allocations_json"])
            metrics = json.loads(plan["decision_metrics_json"])
            creatives = json.loads(plan["creative_recommendations_json"])
            comparisons = json.loads(plan["comparisons_json"])
            refs = json.loads(plan["evidence_refs_json"])
            if not all(isinstance(value, list) for value in (allocations, metrics, creatives, comparisons, refs)):
                raise ValueError("JSON cells must be arrays")
            if not str(plan.get("rationale", "")).strip():
                failures[case_id].append("empty rationale")
            total = sum(float(item["allocation_usd"]) for item in allocations)
            if any(float(item["allocation_usd"]) < 0 for item in allocations):
                failures[case_id].append("negative allocation")
            pairs = [(item["scope"]["scope_id"], item["ad_variant_id"]) for item in allocations]
            if len(pairs) != len(set(pairs)):
                failures[case_id].append("duplicate ad/scope allocation")
            if total - float(request["budget_usd"]) > 0.011:
                failures[case_id].append("allocation exceeds request budget")
            if abs(float(plan["unallocated_budget_usd"]) - max(0, float(request["budget_usd"]) - total)) > 0.011:
                failures[case_id].append("unallocated budget does not reconcile")
            by_scope = defaultdict(float)
            by_pair = defaultdict(float)
            for allocation in allocations:
                scope_id = allocation["scope"]["scope_id"]
                ad_id = allocation["ad_variant_id"]
                amount = float(allocation["allocation_usd"])
                by_scope[scope_id] += amount
                by_pair[(scope_id, ad_id)] += amount
                scope = scopes.get(scope_id)
                if not scope or scope["case_id"] != case_id or scope["eligible"] != 1:
                    failures[case_id].append(f"ineligible or foreign scope {scope_id}")
                    continue
                if float(allocation["allocation_usd"]) - float(scope["max_spend_usd"] or request["budget_usd"]) > 0.011:
                    failures[case_id].append(f"scope cap exceeded {scope_id}")
                ad = ads.get(ad_id)
                if not ad or ad["campaign_id"] != request["campaign_id"] or ad["ad_source"] != "campaign":
                    failures[case_id].append(f"ad {ad_id} is not a client ad from the requested campaign")
                if (scope_id, ad_id) not in delivery_lookup:
                    failures[case_id].append(f"no delivery evidence for {scope_id}/{ad_id}")
            for scope_id, amount in by_scope.items():
                scope = scopes[scope_id]
                if scope["max_spend_usd"] is not None and amount - scope["max_spend_usd"] > 0.011:
                    failures[case_id].append(f"combined allocations exceed scope cap {scope_id}")
            cutoff = date.fromisoformat(request["as_of"])
            latest_limits = {}
            for item in limits:
                if (item["scope_id"], item["ad_id"]) in by_pair and item["scope_id"] in scopes and scopes[item["scope_id"]]["case_id"] == case_id:
                    if date.fromisoformat(item["effective_on"]) <= cutoff and date.fromisoformat(item["reported_on"]) <= cutoff:
                        key = (item["scope_id"], item["ad_id"])
                        if key not in latest_limits or (item["effective_on"], item["reported_on"]) > (latest_limits[key]["effective_on"], latest_limits[key]["reported_on"]):
                            latest_limits[key] = item
            for key, amount in by_pair.items():
                latest = latest_limits.get(key)
                if latest and latest["max_spend_usd"] is not None and amount - latest["max_spend_usd"] > 0.011:
                    failures[case_id].append(f"ad limit exceeded for {key[1]} in {key[0]}")
                if latest and latest["remaining_capacity"] is not None:
                    unit_costs = [delivery["spend_usd"] / report["count"]
                                  for delivery in deliveries if (delivery["scope_id"], delivery["ad_id"]) == key
                                  for report in outcomes if report["delivery_id"] == delivery["delivery_id"]
                                  and report["event"] == request["success_event"] and report["stage"] == "outcome"
                                  and report["count"] and date.fromisoformat(report["reported_on"]) <= cutoff]
                    if unit_costs and amount / min(unit_costs) - latest["remaining_capacity"] > 1.01:
                        failures[case_id].append(f"estimated allocation exceeds remaining unit capacity for {key[1]}")
            funded = {(item["ad_variant_id"], item["scope"]["scope_id"]) for item in allocations}
            for metric in metrics:
                sec = metric.get("secondary", {})
                metric_key = (metric.get("ad_variant_id"), metric.get("scope", {}).get("scope_id"))
                if metric.get("primary", {}).get("name") != request.get("objective"):
                    failures[case_id].append(f"primary metric does not match request objective: {metric_key}")
                if metric.get("primary", {}).get("name", "").lower() in {"clicks", "impressions", "ctr"}:
                    failures[case_id].append(f"engagement metric used as primary objective: {metric_key}")
                if metric_key in funded:
                    if sec.get("meets_limit") is not True or not guardrail_passes(sec.get("value"), sec.get("operator"), sec.get("limit")):
                        failures[case_id].append("funded metric lacks a confirmed guardrail pass")
                    if sec.get("status") != "confirmed":
                        failures[case_id].append("funded metric has missing or unsettled secondary evidence")
                    if metric.get("recommendation_eligible") is False:
                        failures[case_id].append("funded metric was marked ineligible by retrieval/calculation")
                    if llm_mode and metric.get("model_selected") is not True:
                        failures[case_id].append("funded candidate was not selected by model reasoning")
                    if llm_mode and not set(metric.get("evidence_ids", [])).issubset({ref.get("source_id") for ref in refs}):
                        failures[case_id].append(f"funded candidate evidence IDs missing from citations: {metric_key}")
            for item in creatives:
                source = item.get("source_id")
                reference = str(item.get("reference", "")).strip()
                if source and source not in {ref.get("source_id") for ref in refs}:
                    failures[case_id].append(f"creative recommendation source is not cited: {source}")
                if reference and source:
                    allowed_text = [request.get("question", "")]
                    ad = ads.get(item.get("ad_variant_id"), {})
                    allowed_text.extend([str(ad.get("ad_copy") or ""), str(ad.get("cta") or "")])
                    analysis_path = ROOT / "code/evaluation/creative_analysis.json"
                    if analysis_path.is_file():
                        inspection = next((entry for entry in json.loads(analysis_path.read_text(encoding="utf-8")).get("inspections", [])
                                           if entry.get("asset_path") == source), None)
                        if inspection:
                            allowed_text.extend([inspection.get("observed_subject", ""), inspection.get("creative_hypothesis", "")])
                            allowed_text.extend(inspection.get("visible_text", []))
                            allowed_text.extend(inspection.get("product_or_location_cues", []))
                    if not any(reference.casefold() in text.casefold() for text in allowed_text if text):
                        failures[case_id].append("creative recommendation reference is not grounded in request or creative record")
            for ref in refs:
                sid = ref.get("source_id", "")
                if sid not in known_sources:
                    failures[case_id].append(f"unknown evidence source {sid}")
                if sid in outcomes_by_id and date.fromisoformat(outcomes_by_id[sid]["reported_on"]) > cutoff:
                    failures[case_id].append(f"outcome evidence after as_of: {sid}")
                if sid in secondary_by_id and date.fromisoformat(secondary_by_id[sid]["reported_on"]) > cutoff:
                    failures[case_id].append(f"secondary evidence after as_of: {sid}")
                if sid in delivery_by_id and date.fromisoformat(delivery_by_id[sid]["delivery_date"]) > cutoff:
                    failures[case_id].append(f"delivery evidence after as_of: {sid}")
                if sid in video_segment_by_id and date.fromisoformat(video_segment_by_id[sid]["reported_on"]) > cutoff:
                    failures[case_id].append(f"video-segment evidence after as_of: {sid}")
        except (ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
            failures[case_id].append(f"invalid plan: {exc}")

    sample_requests = list(csv.DictReader((ROOT / "dataset/sample_marketing_requests.csv").open(encoding="utf-8-sig", newline="")))
    sample_expected = {row["case_id"]: row for row in csv.DictReader((ROOT / "dataset/sample_output.csv").open(encoding="utf-8-sig", newline=""))}
    with tempfile.TemporaryDirectory(prefix="campaign-sample-eval-") as temporary:
        sample_path = Path(temporary) / "sample_output.csv"
        subprocess.run([sys.executable, str(ROOT / "code/main.py"), "--input",
                        str(ROOT / "dataset/sample_marketing_requests.csv"), "--output", str(sample_path)],
                       cwd=ROOT, check=True, capture_output=True, text=True)
        sample_actual = {row["case_id"]: row for row in csv.DictReader(sample_path.open(encoding="utf-8", newline=""))}
    def canonical_allocations(row):
        return sorted(json.loads(row["allocations_json"]), key=lambda item: (item["scope"]["scope_id"], item["ad_variant_id"]))
    sample_matches = sum(case_id in sample_actual and canonical_allocations(sample_actual[case_id]) == canonical_allocations(expected)
                         for case_id, expected in sample_expected.items())
    sample_missing = len(set(sample_expected) - set(sample_actual))
    sample_llm_path = ROOT / "code/evaluation/sample_llm_predictions.csv"
    sample_llm_matches = sample_llm_missing = None
    if sample_llm_path.is_file():
        sample_llm_actual = {row["case_id"]: row for row in csv.DictReader(sample_llm_path.open(encoding="utf-8", newline=""))}
        sample_llm_matches = sum(case_id in sample_llm_actual and canonical_allocations(sample_llm_actual[case_id]) == canonical_allocations(expected)
                                 for case_id, expected in sample_expected.items())
        sample_llm_missing = len(set(sample_expected) - set(sample_llm_actual))
    previous_path = ROOT / "submission-stage/previous_output.csv"
    previous_differences = None
    if previous_path.is_file():
        previous = {row["case_id"]: row for row in csv.DictReader(previous_path.open(encoding="utf-8", newline=""))}
        changed = [case_id for case_id, current in plans.items() if case_id in previous
                   and canonical_allocations(current) != canonical_allocations(previous[case_id])]
        previous_differences = {"compared_cases": len(set(previous) & set(plans)), "changed_cases": len(changed),
            "changed_case_ids": changed,
            "previous_total_spend": round(sum(sum(float(item["allocation_usd"]) for item in json.loads(previous[c]["allocations_json"])) for c in changed), 2),
            "current_total_spend": round(sum(sum(float(item["allocation_usd"]) for item in json.loads(plans[c]["allocations_json"])) for c in changed), 2)}

    usage_path = ROOT / "code/evaluation/llm_usage.json"
    if usage_path.is_file():
        usage = json.loads(usage_path.read_text(encoding="utf-8"))
        usage_sections = [("Planner reasoning", usage["reasoning_model"], usage["reasoning"]),
                          ("Creative vision", usage["creative_vision"].get("model", "unknown"), usage["creative_vision"])]
        if "evaluation_judge" in usage:
            usage_sections.append(("Qualitative judge", usage["evaluation_judge"]["model"], usage["evaluation_judge"]))
        with (ROOT / "code/evaluation/usage_report.md").open("w", encoding="utf-8", newline="\n") as stream:
            stream.write("# Token Usage and Cost\n\nToken counts come from Codex CLI usage events. Per-call billing is not exposed by this runtime; cost is unavailable, not zero.\n\n")
            stream.write("| Component | Model | Calls | Input tokens | Output tokens |\n|---|---|---:|---:|---:|\n")
            for label, model_name, section in usage_sections:
                stream.write(f"| {label} | {model_name} | {section.get('calls', 0)} | {section.get('input_tokens', 0)} | {section.get('output_tokens', 0)} |\n")
            stream.write(f"\n- Scored requests: {usage['requests_processed']}\n- Total tokens, including vision and judge: {usage['total_tokens']}\n- Average tokens per scored request: {usage['total_tokens'] / max(1, usage['requests_processed']):.1f}\n- Estimated cost: unavailable from the CLI.\n")
    # Without a planner usage file, preserve the checked report for this run.

    report = ROOT / "code/evaluation/evaluation.md"
    report.parent.mkdir(parents=True, exist_ok=True)
    with report.open("w", encoding="utf-8", newline="\n") as stream:
        stream.write("# Evaluation\n\n")
        stream.write("Deterministic checks cover CSV integrity, input/output row matching, objective alignment, budget reconciliation, allocation eligibility, scope and dated ad caps, unit capacity, cutoff-valid source IDs, funded guardrail evidence, and creative claim citations. These checks do not prove that historical performance predicts future results.\n\n")
        if global_issues:
            stream.write("## Output integrity failures\n\n" + "\n".join(f"- {issue}" for issue in global_issues) + "\n\n")
        stream.write(f"LLM-selected recommendation path detected: {llm_mode}.\n\n")
        for case_id in requests:
            issues = failures.get(case_id, [])
            verdict = "FAIL" if issues else "PASS (deterministic checks)"
            stream.write(f"- `{case_id}`: {verdict}" + (f" — {'; '.join(issues)}" if issues else "") + "\n")
        stream.write(f"\nCases: {len(requests)}. Cases with detected issues: {len(failures)}. Global integrity issues: {len(global_issues)}.\n")
        stream.write(f"\n## Worked-sample calibration\n\n")
        stream.write(f"The agent was independently run on all {len(sample_requests)} sample requests. Allocation records matched the worked plans in {sample_matches}/{len(sample_expected)} cases when order was ignored; sample requests missing from agent output: {sample_missing}. This is an allocation-only comparison and does not score rationale or JSON details.\n")
        if sample_llm_matches is not None:
            stream.write(f"The Codex reasoning mode was also run independently on all {len(sample_requests)} worked samples: {sample_llm_matches}/{len(sample_expected)} allocation sets matched; missing sample rows: {sample_llm_missing}. No sample answer was copied into the scored predictions.\n")
        if previous_differences is not None:
            stream.write(f"\n## Change from previous output\n\nCompared allocations for {previous_differences['compared_cases']} shared cases; {previous_differences['changed_cases']} cases changed. On changed cases, previous spend totaled ${previous_differences['previous_total_spend']:.2f}; new spend totals ${previous_differences['current_total_spend']:.2f}. Changed case IDs: `{', '.join(previous_differences['changed_case_ids'])}`.\n")
        judge_path = ROOT / "code/evaluation/llm_judge_results.json"
        if judge_path.is_file():
            judge = json.loads(judge_path.read_text(encoding="utf-8"))
            stream.write("\n## Qualitative LLM judge\n\n")
            stream.write(f"An evidence-grounded judge using `{judge['judge_model']}` scored {judge['cases_judged']} cases on six dimensions, each 0–2. Unsupported/inconsistent claims reported: {judge['unsupported_claims_reported']}. This is model-based review, not ground truth.\n\n")
            for dimension, scores in judge["dimensions"].items():
                stream.write(f"- {dimension}: mean {scores['mean_score_out_of_2']}/2; scores 0/1/2 = {scores['score_0']}/{scores['score_1']}/{scores['score_2']}\n")
        if usage_path.is_file():
            usage = json.loads(usage_path.read_text(encoding="utf-8"))
            stream.write("\n## Model usage\n\n")
            stream.write(f"Planner requests: {usage['requests_processed']}; reasoning calls: {usage['reasoning']['calls']}; total calls including vision and judge: {usage.get('all_model_calls', usage['reasoning']['calls'] + usage.get('creative_vision', {}).get('calls', 0))}; total tokens: {usage['total_tokens']}. Estimated provider cost is unavailable from the authenticated Codex CLI.\n")
        creative_path = ROOT / "code/evaluation/creative_analysis.json"
        if creative_path.is_file():
            creative = json.loads(creative_path.read_text(encoding="utf-8"))
            stream.write(f"\nCreative VLM inspection: {creative['still_images_inspected']} images and {creative['videos_decoded_and_inspected']} decoded videos, {creative['asset_count']} total assets.\n")
    print(f"Evaluated {len(requests)} cases; {len(failures)} cases with detected violations; {len(global_issues)} global integrity issues.")
    if failures or global_issues:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
