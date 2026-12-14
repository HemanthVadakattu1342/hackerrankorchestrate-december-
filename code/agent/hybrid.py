"""LLM evidence interpretation with deterministic allocation enforcement."""

import hashlib
import json
import os
import sqlite3
from contextlib import closing
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from agent.reasoning import run_structured
from agent.constraints import allocation_amount, eligible_candidate_keys, validate_funding_order
from tools import get_campaign_brief

CODE = Path(__file__).resolve().parents[1]
ROOT = CODE.parent
DATA = ROOT / "dataset"
SCHEMA = CODE / "agent/schemas/batch_reasoning.schema.json"


def _asset_data():
    with closing(sqlite3.connect(DATA / "ads.sqlite")) as connection:
        connection.row_factory = sqlite3.Row
        return {row["ad_id"]: dict(row) for row in connection.execute("SELECT * FROM ads")}


def _related_ads(requests):
    scopes_by_case = defaultdict(set)
    with closing(sqlite3.connect(DATA / "case_scopes.sqlite")) as connection:
        connection.row_factory = sqlite3.Row
        for row in connection.execute("SELECT case_id, scope_id FROM case_scopes WHERE eligible = 1"):
            scopes_by_case[row["case_id"]].add(row["scope_id"])
    deliveries_by_scope = defaultdict(list)
    with closing(sqlite3.connect(DATA / "delivery_report.sqlite")) as connection:
        connection.row_factory = sqlite3.Row
        for row in connection.execute("SELECT scope_id, ad_id, delivery_date FROM delivery_report"):
            deliveries_by_scope[row["scope_id"]].append(dict(row))
    related = {}
    for request in requests:
        case_id, cutoff = request["case_id"], request["as_of"]
        related[case_id] = {row["ad_id"] for scope_id in scopes_by_case[case_id]
                            for row in deliveries_by_scope[scope_id] if row["delivery_date"] <= cutoff}
    return related


def _scope_evidence(requests):
    cases = {request["case_id"] for request in requests}
    result = defaultdict(list)
    with closing(sqlite3.connect(DATA / "case_scopes.sqlite")) as connection:
        connection.row_factory = sqlite3.Row
        for row in connection.execute("SELECT * FROM case_scopes WHERE eligible = 1"):
            if row["case_id"] in cases:
                result[row["case_id"]].append(dict(row))
    return result


def _video_segments(requests):
    scopes_by_case = defaultdict(set)
    with closing(sqlite3.connect(DATA / "case_scopes.sqlite")) as connection:
        connection.row_factory = sqlite3.Row
        for row in connection.execute("SELECT case_id, scope_id FROM case_scopes WHERE eligible = 1"):
            scopes_by_case[row["case_id"]].add(row["scope_id"])
    deliveries_by_scope = defaultdict(list)
    with closing(sqlite3.connect(DATA / "delivery_report.sqlite")) as connection:
        connection.row_factory = sqlite3.Row
        for row in connection.execute("SELECT delivery_id, scope_id, ad_id, delivery_date FROM delivery_report"):
            deliveries_by_scope[row["scope_id"]].append(dict(row))
    segments_by_delivery = defaultdict(list)
    with closing(sqlite3.connect(DATA / "video_segment_metrics.sqlite")) as connection:
        connection.row_factory = sqlite3.Row
        for row in connection.execute("SELECT * FROM video_segment_metrics"):
            segments_by_delivery[row["delivery_id"]].append(dict(row))
    result = {}
    for request in requests:
        case_id, cutoff = request["case_id"], request["as_of"]
        result[case_id] = [{"source_id": segment["segment_report_id"], "ad_id": delivery["ad_id"],
            "delivery_id": delivery["delivery_id"], "segment_start_ms": segment["segment_start_ms"],
            "segment_end_ms": segment["segment_end_ms"], "playbacks_at_start": segment["playbacks_at_start"],
            "playbacks_at_end": segment["playbacks_at_end"], "cta_clicks": segment["cta_clicks"],
            "reported_on": segment["reported_on"]}
            for scope_id in scopes_by_case[case_id] for delivery in deliveries_by_scope[scope_id]
            if delivery["delivery_date"] <= cutoff
            for segment in segments_by_delivery[delivery["delivery_id"]]
            if segment["reported_on"] <= cutoff]
    return result


def _comparison_creatives(requests):
    scopes_by_case = defaultdict(set)
    with closing(sqlite3.connect(DATA / "case_scopes.sqlite")) as connection:
        connection.row_factory = sqlite3.Row
        for row in connection.execute("SELECT case_id, scope_id FROM case_scopes WHERE eligible = 1"):
            scopes_by_case[row["case_id"]].add(row["scope_id"])
    deliveries = {}
    with closing(sqlite3.connect(DATA / "delivery_report.sqlite")) as connection:
        connection.row_factory = sqlite3.Row
        deliveries = {row["delivery_id"]: dict(row) for row in connection.execute(
            "SELECT delivery_id, scope_id, ad_id, delivery_date FROM delivery_report")}
    tests = []
    with closing(sqlite3.connect(DATA / "ab_tests.sqlite")) as connection:
        connection.row_factory = sqlite3.Row
        tests = [dict(row) for row in connection.execute("SELECT * FROM ab_tests")]
    result = {}
    for request in requests:
        case_id, cutoff = request["case_id"], request["as_of"]
        result[case_id] = [{"comparison_id": test["comparison_id"], "arm_id": test["arm_id"],
            "ad_id": deliveries[test["delivery_id"]]["ad_id"], "changed_element": test["changed_element"],
            "held_fixed": test["held_fixed"], "reported_on": test["reported_on"]}
            for test in tests if test["delivery_id"] in deliveries
            for delivery in (deliveries[test["delivery_id"]],)
            if delivery["scope_id"] in scopes_by_case[case_id] and delivery["delivery_date"] <= cutoff
            and test["reported_on"] <= cutoff]
    return result


def _load_creative_analysis():
    path = CODE / "evaluation/creative_analysis.json"
    if not path.is_file():
        raise RuntimeError("Run `python -m agent.media_inspection` before Codex planning; visual evidence is required.")
    report = json.loads(path.read_text(encoding="utf-8"))
    if not report.get("complete"):
        raise RuntimeError("Creative inspection report is incomplete")
    return {item["asset_path"]: item for item in report["inspections"]}, report.get("usage", {})


def _packet_for(requests, plans, ads, creative_by_path, related_ads, video_segments, scopes_by_case,
                comparison_creatives):
    campaign = requests[0]["campaign_id"]
    brief = get_campaign_brief(campaign)
    cases = []
    for request in requests:
        case_id = request["case_id"]
        plan = plans[case_id]
        metrics = json.loads(plan["decision_metrics_json"])
        ads_used = {item.get("ad_variant_id") for item in metrics}
        ads_used.update(related_ads.get(case_id, set()))
        creative_evidence = []
        for ad_id in sorted(value for value in ads_used if value in ads):
            ad = ads[ad_id]
            asset_path = (ad.get("media_path") or "").replace("\\", "/")
            visual = creative_by_path.get(asset_path)
            creative_evidence.append({
                "ad_id": ad_id,
                "ad_source": ad.get("ad_source"),
                "brand": ad.get("brand"),
                "campaign_id": ad.get("campaign_id"),
                "copy": ad.get("ad_copy"),
                "cta": ad.get("cta"),
                "asset_path": asset_path or None,
                "visual_observations": visual,
            })
        cases.append({
            "request": request,
            "evidence_options": metrics,
            "eligible_scopes": scopes_by_case.get(case_id, []),
            "completed_comparisons": json.loads(plan["comparisons_json"]),
            "currently_selected": json.loads(plan["allocations_json"]),
            "creative_evidence": creative_evidence,
            "video_segment_evidence": video_segments.get(case_id, []),
            "comparison_creative_assignments": comparison_creatives.get(case_id, []),
            "evidence_refs": json.loads(plan["evidence_refs_json"]),
        })
    return {
        "campaign_brief": brief["text"],
        "cases": cases,
    }


def _validate_plan_response(response, expected_ids, eligible_keys):
    plans = response.get("plans")
    if not isinstance(plans, list):
        raise RuntimeError("Codex response omitted plans")
    by_id = {}
    for plan in plans:
        case_id = plan.get("case_id")
        if case_id not in expected_ids or case_id in by_id:
            raise RuntimeError("Codex response contains an unknown or duplicate case_id")
        ranked = plan.get("funding_order")
        try:
            validate_funding_order(ranked, eligible_keys[case_id])
        except ValueError as exc:
            raise RuntimeError(f"Invalid funding_order for {case_id}: {exc}") from exc
        by_id[case_id] = plan
    if set(by_id) != set(expected_ids):
        raise RuntimeError("Codex response did not cover every request in its batch")
    return by_id


def _bounded_allocations(ranking, metrics, budget):
    candidates = {item["candidate_key"]: item for item in metrics
                  if item.get("candidate_key") in eligible_candidate_keys(metrics)}
    allocations, spent_by_scope, used_groups = [], defaultdict(float), set()
    remaining = round(float(budget), 2)
    for key in ranking:
        item = candidates[key]
        group = item.get("allocation_group")
        if group and group in used_groups:
            continue
        scope_id = item["scope"]["scope_id"]
        scope_room = max(0, float(item.get("scope_cap_usd", budget)) - spent_by_scope[scope_id])
        amount = allocation_amount(remaining, max(0, float(item.get("allocation_cap_usd", 0))), scope_room)
        if amount <= 0:
            continue
        allocations.append({"ad_variant_id": item["ad_variant_id"],
                            "scope": {"scope_id": scope_id}, "allocation_usd": amount})
        if group:
            used_groups.add(group)
        remaining = round(remaining - amount, 2)
        spent_by_scope[scope_id] = round(spent_by_scope[scope_id] + amount, 2)
    return allocations, max(0, remaining)


def load_checkpoint_cache(checkpoint_path):
    """Load only structurally valid checkpoint records, ignoring corrupted lines."""
    checkpoint_path = Path(checkpoint_path)
    cached = {}
    if not checkpoint_path.is_file():
        return cached
    with checkpoint_path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
                if not isinstance(record, dict):
                    raise ValueError("checkpoint record is not an object")
                if not all(
                    key in record
                    for key in ("campaign_id", "prompt_hash", "model", "usage", "output")
                ):
                    raise ValueError("checkpoint record is missing required fields")
                if not isinstance(record["usage"], dict):
                    raise ValueError("checkpoint usage is not an object")
                campaign_id = record["campaign_id"]
                if not isinstance(campaign_id, str) or not campaign_id:
                    raise ValueError("checkpoint campaign_id is invalid")
                cached[campaign_id] = record
            except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
                print(
                    f"Ignoring invalid checkpoint line {line_number}: {exc}",
                    flush=True,
                )
    return cached


def apply_codex_reasoning(requests, output, model=None, trace_filename="llm_decision_traces.jsonl"):
    """Use campaign-batched Codex reasoning to select candidates, then cap amounts in Python."""
    creative_by_path, vision_usage = _load_creative_analysis()
    ads = _asset_data()
    related_ads = _related_ads(requests)
    video_segments = _video_segments(requests)
    scopes_by_case = _scope_evidence(requests)
    comparison_creatives = _comparison_creatives(requests)
    request_by_id = {row["case_id"]: row for row in requests}
    plans = {row["case_id"]: row for row in output}
    groups = defaultdict(list)
    for request in requests:
        groups[request["campaign_id"]].append(request)

    prompt_header = (
        "You are the evidence interpreter in a marketing budget planning agent. Read the campaign brief, request, "
        "retrieved performance options, comparison results, and observed creative evidence. Interpret the actual "
        "primary objective and secondary guardrail for every case. The request's budget_usd is the cap for that case, even if the brief states a larger campaign budget. Compare only commensurate metrics; distinguish "
        "confirmed, projected, pending, and unavailable evidence; account for sample size and incomplete outcomes. "
        "Use the supplied eligible-scope metadata when comparing markets and platforms. Do not invent metrics, explain correlation as causation, or override budget, eligibility, capacity, dated caps, "
        "or guardrails. Python will enforce all amounts and constraints. `funding_order` is the ordered subset of "
        "candidate keys you actually recommend funding; omit options you do not support and return an empty list if "
        "evidence is insufficient. Choose based on the stated objective, not raw click volume. Explain the choice and "
        "uncertainty with supplied evidence. Creative recommendations may cite only supplied ad ids, asset paths, or "
        "case ids, and `reference` must quote a supplied question, copy, CTA, or visual observation. Video-segment CTA clicks are engagement diagnostics; do not substitute them for the qualifying business outcome. A proposed test "
        "must say what changes, what stays fixed, and what result on the primary metric and guardrail would change the plan. "
        "Return one plan for every case_id in the input."
    )

    decisions, traces = {}, []
    totals = {"calls": 0, "input_tokens": 0, "output_tokens": 0}
    model_name = model or os.environ.get("CODEX_REASONING_MODEL", "gpt-6.3-astra")
    try:
        workers = max(1, min(4, int(os.environ.get("CODEX_REASONING_WORKERS", "3"))))
    except ValueError as exc:
        raise ValueError("CODEX_REASONING_WORKERS must be an integer from 1 to 4") from exc

    checkpoint_path = CODE / "evaluation" / f"{trace_filename}.partial"
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    cached = load_checkpoint_cache(checkpoint_path)

    jobs = {}
    results = {}
    schema_text = SCHEMA.read_text(encoding="utf-8")
    for campaign, campaign_requests in groups.items():
        packet = _packet_for(campaign_requests, plans, ads, creative_by_path, related_ads, video_segments,
                             scopes_by_case, comparison_creatives)
        expected_ids = [request["case_id"] for request in campaign_requests]
        eligible_keys = {case["request"]["case_id"]: eligible_candidate_keys(case["evidence_options"])
                         for case in packet["cases"]}
        prompt = prompt_header + "\n\nRetrieved evidence (JSON):\n" + json.dumps(packet, ensure_ascii=False, separators=(",", ":"))
        prompt_hash = hashlib.sha256((model_name + "\n" + schema_text + "\n" + prompt).encode("utf-8")).hexdigest()
        job = {"campaign_id": campaign, "packet": packet, "expected_ids": expected_ids,
               "eligible_keys": eligible_keys, "prompt": prompt, "prompt_hash": prompt_hash}
        jobs[campaign] = job
        prior = cached.get(campaign, {})
        if (prior.get("prompt_hash") == prompt_hash and prior.get("model") == model_name
                and isinstance(prior.get("usage"), dict)):
            try:
                response = prior["output"]
                response_by_id = _validate_plan_response(response, expected_ids, eligible_keys)
                results[campaign] = {"job": job, "response": response, "response_by_id": response_by_id,
                                     "usage": prior["usage"]}
                print(f"Resumed LLM reasoning: {campaign} ({len(expected_ids)} requests)", flush=True)
            except (AttributeError, KeyError, RuntimeError, TypeError, ValueError):
                pass

    pending_jobs = [job for campaign, job in jobs.items() if campaign not in results]
    errors = []
    if pending_jobs:
        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="campaign-reasoning") as executor:
            future_to_job = {executor.submit(run_structured, job["prompt"], SCHEMA,
                                             model=model_name, timeout=360): job
                             for job in pending_jobs}
            for future in as_completed(future_to_job):
                job = future_to_job[future]
                campaign = job["campaign_id"]
                try:
                    response, usage = future.result()
                    response_by_id = _validate_plan_response(response, job["expected_ids"], job["eligible_keys"])
                except Exception as exc:
                    errors.append(f"{campaign}: {type(exc).__name__}: {exc}")
                    print(f"LLM reasoning failed: {campaign}: {type(exc).__name__}", flush=True)
                    continue
                results[campaign] = {"job": job, "response": response,
                                     "response_by_id": response_by_id, "usage": usage}
                record = {"campaign_id": campaign, "prompt_hash": job["prompt_hash"], "model": model_name,
                          "case_ids": job["expected_ids"], "input": job["packet"],
                          "output": response, "usage": usage}
                with checkpoint_path.open("a", encoding="utf-8", newline="\n") as stream:
                    stream.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
                    stream.flush()
                print(f"LLM reasoning complete: {campaign} ({len(job['expected_ids'])} requests)", flush=True)

    if errors:
        raise RuntimeError("LLM reasoning failed for campaign batch(es): " + "; ".join(errors))

    for campaign, campaign_requests in groups.items():
        job = jobs[campaign]
        packet = job["packet"]
        expected_ids = job["expected_ids"]
        batch = results[campaign]
        response = batch["response"]
        response_by_id = batch["response_by_id"]
        usage = batch["usage"]
        totals["calls"] += usage["calls"]
        totals["input_tokens"] += usage["input_tokens"]
        totals["output_tokens"] += usage["output_tokens"]
        case_trace = {"campaign_id": campaign, "model": usage.get("model", model_name), "case_ids": expected_ids,
                      "input": packet, "output": response, "usage": usage}
        traces.append(case_trace)

        for case_id in expected_ids:
            request = request_by_id[case_id]
            plan = plans[case_id]
            model_plan = response_by_id[case_id]
            metrics = json.loads(plan["decision_metrics_json"])
            allocations, unallocated = _bounded_allocations(
                model_plan["funding_order"], metrics, float(request.get("budget_usd") or 0))
            funded_keys = {f"{item['ad_variant_id']}|{item['scope']['scope_id']}" for item in allocations}
            plan["allocations_json"] = json.dumps(allocations, ensure_ascii=False, separators=(",", ":"))
            plan["unallocated_budget_usd"] = f"{unallocated:.2f}"
            for metric in metrics:
                metric["model_selected"] = metric.get("candidate_key") in funded_keys
            plan["decision_metrics_json"] = json.dumps(metrics, ensure_ascii=False, separators=(",", ":"))

            evidence_sources = {str(ref.get("source_id")): str(ref.get("detail", ""))
                                for ref in json.loads(plan["evidence_refs_json"])}
            for case in packet["cases"]:
                if case["request"]["case_id"] != case_id:
                    continue
                creative_text = {request["question"]}
                for creative in case["creative_evidence"]:
                    creative_text.update(str(creative.get(field) or "") for field in ("copy", "cta"))
                    visual = creative.get("visual_observations") or {}
                    creative_text.update((visual.get("observed_subject", ""), visual.get("creative_hypothesis", "")))
                    creative_text.update(visual.get("visible_text", []))
                    creative_text.update(visual.get("product_or_location_cues", []))
                for creative in case["creative_evidence"]:
                    source = creative.get("asset_path") or creative["ad_id"]
                    evidence_sources.setdefault(source, f"Retrieved creative record for {creative['ad_id']}; visual details are observations, not causal evidence.")
                for segment in case["video_segment_evidence"]:
                    evidence_sources.setdefault(segment["source_id"],
                        f"Video segment {segment['segment_start_ms']}-{segment['segment_end_ms']} ms for {segment['ad_id']}; reported {segment['reported_on']}.")
                for assignment in case["comparison_creative_assignments"]:
                    evidence_sources.setdefault(assignment["comparison_id"],
                        f"A/B creative comparison {assignment['comparison_id']} arm {assignment['arm_id']} uses {assignment['ad_id']}; changed {assignment['changed_element']}.")
                accepted_creatives = []
                selected_ads = {item["ad_variant_id"] for item in allocations}
                for recommendation in model_plan["creative_recommendations"]:
                    candidate = recommendation["candidate_key"]
                    if candidate not in {item.get("candidate_key") for item in metrics}:
                        continue
                    candidate_ad = candidate.split("|", 1)[0]
                    source = recommendation["source_id"]
                    reference = recommendation["reference"].strip()
                    if candidate_ad not in selected_ads or source not in evidence_sources or not reference:
                        continue
                    if not any(reference.casefold() in item.casefold() for item in creative_text if item):
                        continue
                    accepted_creatives.append({"ad_variant_id": candidate_ad,
                        "element": recommendation["element"], "proposed_change": recommendation["proposed_change"],
                        "reference": reference, "source_id": source})
                existing_creatives = [item for item in json.loads(plan["creative_recommendations_json"])
                                       if item.get("ad_variant_id") in selected_ads]
                existing_creatives.extend(accepted_creatives)
                plan["creative_recommendations_json"] = json.dumps(existing_creatives, ensure_ascii=False, separators=(",", ":"))
                plan["evidence_refs_json"] = json.dumps([{"source_id": key, "detail": detail}
                    for key, detail in evidence_sources.items()], ensure_ascii=False, separators=(",", ":"))

            for comparison in json.loads(plan["comparisons_json"]):
                if comparison.get("status") == "proposed" and "estimated_cost_usd" in comparison:
                    comparison["available_for_test_usd"] = unallocated
                    comparison["fits_budget"] = comparison["estimated_cost_usd"] <= unallocated
            plan["comparisons_json"] = json.dumps(json.loads(plan["comparisons_json"]), ensure_ascii=False, separators=(",", ":"))

            for proposal in model_plan["proposed_tests"]:
                available_keys = {item.get("candidate_key") for item in metrics}
                if proposal["candidate_key"] not in available_keys:
                    continue
                comparisons = json.loads(plan["comparisons_json"])
                comparisons.append({"status": "proposed", "comparison_id": None,
                    "arms": ["current approved creative", "proposed variation"],
                    "varied": [proposal["varied"]], "held_fixed": proposal["held_fixed"],
                    "decision_rule": proposal["decision_rule"], "candidate_key": proposal["candidate_key"]})
                plan["comparisons_json"] = json.dumps(comparisons, ensure_ascii=False, separators=(",", ":"))

            rationale = model_plan["rationale"].strip()
            uncertainty = model_plan["uncertainty"].strip()
            if rationale:
                plan["rationale"] = rationale + (f" Uncertainty: {uncertainty}" if uncertainty else "")
            decisions[case_id] = {"funding_order": model_plan["funding_order"],
                                  "rationale": rationale, "uncertainty": uncertainty,
                                  "creative_recommendations": accepted_creatives,
                                  "proposed_tests": model_plan["proposed_tests"]}

    trace_path = CODE / "evaluation" / trace_filename
    temporary_trace = trace_path.with_suffix(trace_path.suffix + ".tmp")
    with temporary_trace.open("w", encoding="utf-8", newline="\n") as stream:
        for trace in traces:
            stream.write(json.dumps(trace, ensure_ascii=False, separators=(",", ":")) + "\n")
    temporary_trace.replace(trace_path)
    checkpoint_path.unlink(missing_ok=True)
    usage = {
        "reasoning_provider": "authenticated Codex CLI",
        "reasoning_model": traces[0]["model"] if traces else model,
        "reasoning": totals,
        "creative_vision": vision_usage,
        "requests_processed": len(requests),
        "total_tokens": totals["input_tokens"] + totals["output_tokens"] +
                        vision_usage.get("input_tokens", 0) + vision_usage.get("output_tokens", 0),
        "estimated_cost": None,
        "cost_note": "The authenticated Codex CLI does not expose per-call billing for this run.",
    }
    return output, decisions, usage
