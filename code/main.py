"""Deterministic campaign planner for the December Orchestrate dataset."""

import csv
import argparse
import json
import re
import sqlite3
import os
import tempfile
from collections import defaultdict
from contextlib import closing
from datetime import date
from pathlib import Path
from tools import get_campaign_brief
from agent.constraints import supported_allocation_cap, uncertainty_label

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "dataset"
HEADER = ["case_id", "allocations_json", "unallocated_budget_usd", "decision_metrics_json",
          "creative_recommendations_json", "comparisons_json", "evidence_refs_json", "rationale"]
REQUIRED_REQUEST_HEADERS = {
    "case_id", "campaign_id", "question", "as_of", "decision_deadline",
    "budget_usd", "objective", "success_event", "secondary_metric",
    "secondary_operator", "secondary_limit_pct",
}
REQUIRED_REQUEST_VALUES = {
    "case_id", "campaign_id", "question", "as_of", "decision_deadline",
    "budget_usd", "objective", "success_event", "secondary_metric",
    "secondary_operator", "secondary_limit_pct",
}


class InputValidationError(ValueError):
    """Raised when a request CSV cannot be processed safely."""


def validate_requests(input_path):
    """Load and validate a request CSV without processing campaign evidence."""
    input_path = Path(input_path)
    if not input_path.is_file():
        raise InputValidationError(f"Input CSV file not found: {input_path}")

    try:
        stream = input_path.open("r", encoding="utf-8-sig", newline="")
    except OSError as exc:
        raise InputValidationError(f"Unable to read input CSV {input_path}: {exc}") from exc

    with stream:
        try:
            reader = csv.DictReader(stream, strict=True)
            fieldnames = reader.fieldnames
            if fieldnames is None:
                raise InputValidationError("Input CSV is missing a header row")
            duplicates = sorted({name for name in fieldnames if fieldnames.count(name) > 1})
            if duplicates:
                raise InputValidationError(
                    f"Input CSV contains duplicate headers: {', '.join(duplicates)}"
                )
            missing_headers = sorted(REQUIRED_REQUEST_HEADERS - set(fieldnames))
            if missing_headers:
                raise InputValidationError(
                    f"Input CSV is missing required headers: {', '.join(missing_headers)}"
                )

            requests = []
            seen_case_ids = set()
            for row_number, row in enumerate(reader, start=2):
                if None in row:
                    raise InputValidationError(
                        f"Malformed CSV record at row {row_number}: too many columns"
                    )

                for column in sorted(REQUIRED_REQUEST_VALUES):
                    value = row.get(column)
                    if value is None or not str(value).strip():
                        raise InputValidationError(
                            f"Missing required value '{column}' at row {row_number}"
                        )

                case_id = row["case_id"].strip()
                if case_id in seen_case_ids:
                    raise InputValidationError(
                        f"Duplicate case ID '{case_id}' at row {row_number}"
                    )
                seen_case_ids.add(case_id)

                for column in ("budget_usd", "secondary_limit_pct",
                               "outcome_value_usd", "incentive_cost_usd"):
                    value = row.get(column)
                    if value is not None and str(value).strip():
                        try:
                            number = float(value)
                        except (TypeError, ValueError) as exc:
                            raise InputValidationError(
                                f"Invalid numeric value '{value}' for '{column}' "
                                f"at row {row_number}"
                            ) from exc
                        if not number >= 0:
                            raise InputValidationError(
                                f"Invalid negative numeric value '{value}' for '{column}' "
                                f"at row {row_number}"
                            )

                for column in ("as_of", "decision_deadline"):
                    try:
                        date.fromisoformat(row[column].strip())
                    except (TypeError, ValueError) as exc:
                        raise InputValidationError(
                            f"Invalid ISO date '{row.get(column)}' for '{column}' "
                            f"at row {row_number}"
                        ) from exc

                operator = row["secondary_operator"].strip()
                if operator not in {"<=", ">="}:
                    raise InputValidationError(
                        f"Invalid secondary operator '{operator}' at row {row_number}"
                    )
                requests.append(row)
            if not requests:
                raise InputValidationError("Input CSV contains no request records")
            return requests
        except csv.Error as exc:
            raise InputValidationError(
                f"Malformed CSV in {input_path}: {exc}"
            ) from exc


def rows(path, query, args=()):
    with closing(sqlite3.connect(path)) as db:
        db.row_factory = sqlite3.Row
        return [dict(row) for row in db.execute(query, args)]


def json_cell(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def write_csv_atomically(output_path, fieldnames, rows):
    """Write and validate a temporary CSV, then replace the destination."""
    output_path = Path(output_path)
    temporary_path = None
    try:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="",
            dir=str(output_path.parent),
            prefix=f".{output_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as stream:
            temporary_path = Path(stream.name)
            writer = csv.DictWriter(stream, fieldnames=fieldnames, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
            stream.flush()
            os.fsync(stream.fileno())

        with temporary_path.open("r", encoding="utf-8", newline="") as stream:
            reader = csv.DictReader(stream)
            validated_rows = list(reader)
            if reader.fieldnames != fieldnames:
                raise RuntimeError("Temporary CSV header validation failed")
            if len(validated_rows) != len(rows):
                raise RuntimeError(
                    f"Temporary CSV row validation failed: "
                    f"{len(validated_rows)} != {len(rows)}"
                )

        os.replace(str(temporary_path), str(output_path))
        temporary_path = None
    except (OSError, csv.Error, RuntimeError, TypeError, ValueError, KeyError) as exc:
        raise RuntimeError(
            f"Failed to write output CSV safely to {output_path}: {exc}"
        ) from exc
    finally:
        if temporary_path is not None:
            try:
                temporary_path.unlink(missing_ok=True)
            except OSError:
                pass


def signed_contribution_values(question):
    values = {ad_id: float(amount) for amount, ad_id in
              re.findall(r"\$([0-9]+(?:\.[0-9]+)?)\s+per qualifying unit for (ad_\d+)", question, re.I)}
    terms = re.search(r"signed contribution terms?[^.]*?\bare\s+([^.]*)", question, re.I)
    if terms:
        values.update({ad_id: float(amount) for amount, ad_id in
                       re.findall(r"\$([0-9]+(?:\.[0-9]+)?)(?:\s+per qualifying unit)?\s+for\s+(ad_\d+)",
                                  terms.group(1), re.I)})
    return values


def completed_comparisons(case_scopes, cutoff, success_event, secondary_metric, limit, operator,
                          test_rows, delivery_by_id, outcome_by_delivery, secondary_by_delivery):
    allowed_scopes = {scope["scope_id"] for scope in case_scopes if scope["eligible"] == 1}
    grouped = defaultdict(list)
    for test in test_rows:
        delivery = delivery_by_id.get(test["delivery_id"])
        if (delivery and delivery["scope_id"] in allowed_scopes
                and date.fromisoformat(test["reported_on"]) <= cutoff
                and date.fromisoformat(delivery["delivery_date"]) <= cutoff):
            grouped[test["comparison_id"]].append((test, delivery))
    comparisons, evidence = [], []
    for comparison_id, assigned in sorted(grouped.items()):
        arm_data = defaultdict(lambda: {"spend": 0.0, "outcomes": 0, "numerator": 0, "denominator": 0,
                                        "outcome_sources": [], "secondary_sources": []})
        changed, held_fixed = set(), set()
        for test, delivery in assigned:
            changed.add(test["changed_element"])
            held_fixed.add(test["held_fixed"])
            arm = arm_data[test["arm_id"]]
            arm["spend"] += delivery["spend_usd"]
            reports = [row for row in outcome_by_delivery[delivery["delivery_id"]]
                       if row["event"] == success_event and row["stage"] == "outcome"
                       and row["count"] is not None and date.fromisoformat(row["reported_on"]) <= cutoff]
            if reports:
                report = max(reports, key=lambda row: row["reported_on"])
                arm["outcomes"] += report["count"]
                arm["outcome_sources"].append(report)
            reports = [row for row in secondary_by_delivery[delivery["delivery_id"]]
                       if row["metric"] == secondary_metric and row["numerator"] is not None
                       and row["denominator"] and date.fromisoformat(row["reported_on"]) <= cutoff]
            if reports:
                report = max(reports, key=lambda row: row["reported_on"])
                arm["numerator"] += report["numerator"]
                arm["denominator"] += report["denominator"]
                arm["secondary_sources"].append(report)
        arm_summaries, findings = [], []
        for arm_id, arm in sorted(arm_data.items()):
            rate = 100 * arm["numerator"] / arm["denominator"] if arm["denominator"] else None
            meets = None if rate is None else (rate <= limit if operator == "<=" else rate >= limit)
            cpo = arm["spend"] / arm["outcomes"] if arm["outcomes"] else None
            arm_summaries.append({"arm_id": arm_id, "spend_usd": round(arm["spend"], 2),
                                  "qualifying_outcomes": arm["outcomes"],
                                  "cost_per_outcome_usd": round(cpo, 4) if cpo is not None else None,
                                  "secondary_metric": secondary_metric,
                                  "secondary_numerator": arm["numerator"], "secondary_denominator": arm["denominator"],
                                  "secondary_rate_pct": round(rate, 4) if rate is not None else None,
                                  "secondary_meets_limit": meets})
            findings.append(f"{arm_id}: ${arm['spend']:.2f} spend, {arm['outcomes']} qualifying outcomes, "
                            f"cost/outcome {'$'+format(cpo,'.2f') if cpo is not None else 'unavailable'}, "
                            f"{secondary_metric} {'unavailable' if rate is None else f'{rate:.2f}% ('+('passes' if meets else 'fails')+')'}")
            evidence.extend({"source_id": report["report_id"], "detail": f"{comparison_id} {arm_id} qualifying outcome count."}
                            for report in arm["outcome_sources"])
            evidence.extend({"source_id": report["report_id"], "detail": f"{comparison_id} {arm_id} secondary counts."}
                            for report in arm["secondary_sources"])
        comparisons.append({"status": "analyzed", "comparison_id": comparison_id,
                            "arms": sorted(arm_data), "varied": sorted(changed), "held_fixed": sorted(held_fixed),
                            "arm_results": arm_summaries, "finding": "; ".join(findings)})
    return comparisons, evidence


def run(input_path=None, output_path=None, reasoning_mode="deterministic"):
    input_path = Path(input_path) if input_path else DATA / "marketing_requests.csv"
    output_path = Path(output_path) if output_path else ROOT / "output.csv"
    if not input_path.is_absolute():
        input_path = ROOT / input_path
    if not output_path.is_absolute():
        output_path = ROOT / output_path
    requests = validate_requests(input_path)
    scopes = rows(DATA / "case_scopes.sqlite", "SELECT * FROM case_scopes")
    deliveries = rows(DATA / "delivery_report.sqlite", "SELECT * FROM delivery_report")
    outcomes = rows(DATA / "outcome_reports.sqlite", "SELECT * FROM outcome_reports")
    secondary = rows(DATA / "secondary_reports.sqlite", "SELECT * FROM secondary_reports")
    limits = rows(DATA / "ad_limits.sqlite", "SELECT * FROM ad_limits")
    ads = {ad["ad_id"]: ad for ad in rows(DATA / "ads.sqlite", "SELECT * FROM ads")}
    test_rows = rows(DATA / "ab_tests.sqlite", "SELECT * FROM ab_tests")
    scope_by_case = defaultdict(list)
    for scope in scopes:
        if scope["case_id"]:
            scope_by_case[scope["case_id"]].append(scope)
    delivery_by_scope = defaultdict(list)
    delivery_by_id = {}
    for delivery in deliveries:
        delivery_by_scope[delivery["scope_id"]].append(delivery)
        delivery_by_id[delivery["delivery_id"]] = delivery
    outcome_by_delivery = defaultdict(list)
    for report in outcomes:
        outcome_by_delivery[report["delivery_id"]].append(report)
    secondary_by_delivery = defaultdict(list)
    for report in secondary:
        secondary_by_delivery[report["delivery_id"]].append(report)
    limit_by_pair = defaultdict(list)
    for limit in limits:
        limit_by_pair[(limit["scope_id"], limit["ad_id"])].append(limit)

    output = []
    for request in requests:
        case_id = request["case_id"]
        brief = get_campaign_brief(request["campaign_id"])

        cutoff = date.fromisoformat(request["as_of"])
        budget = float(request["budget_usd"] or 0)
        objective = request.get("objective", "")
        question = request.get("question", "")
        success_event = request.get("success_event", "")
        metric_name = request.get("secondary_metric", "")
        operator = request.get("secondary_operator", "<=")
        try:
            secondary_limit = float(request.get("secondary_limit_pct") or 0)
        except ValueError:
            secondary_limit = 0.0
        completed, comparison_evidence = completed_comparisons(
            scope_by_case[case_id], cutoff, success_event, metric_name, secondary_limit, operator,
            test_rows, delivery_by_id, outcome_by_delivery, secondary_by_delivery)
        draft_match = re.search(r"draft creative question is [‘'\"]([^’'\"]+)[’'\"]", question, re.I)
        if draft_match:
            variable = draft_match.group(1).strip().rstrip("?")
            proposed = {"status": "proposed", "comparison_id": None,
                        "arms": ["current approved creative", "creative with proposed change"],
                        "varied": [variable],
                        "held_fixed": ["eligible audience", "market", "placement", "offer", "destination", "CTA"],
                        "decision_rule": f"Adopt the change only if it improves {success_event} and the settled {metric_name} remains within the {operator} {secondary_limit:g}% limit."}
            required_match = re.search(r"at least \$(\d+(?:\.\d+)?) of media per arm", question, re.I)
            fee_match = re.search(r"plus a one-time \$(\d+(?:\.\d+)?) setup fee", question, re.I)
            if required_match:
                arm_cost = float(required_match.group(1))
                test_cost = 2 * arm_cost + (float(fee_match.group(1)) if fee_match else 0)
                proposed.update({"estimated_cost_usd": round(test_cost, 2), "available_for_test_usd": budget,
                                 "fits_budget": test_cost <= budget})
            completed.append(proposed)

        if request.get("objective") == "net_value" and "reservations are full-budget alternatives" in request.get("question", "").lower():
            import math
            reservation_options = []
            special_evidence = [{"source_id": case_id, "detail": f"Budget ${budget:g}; cutoff {cutoff.isoformat()}."},
                                {"source_id": request["campaign_id"], "detail": f"Loaded campaign brief {brief['source_id']}."}]
            incentive = float(request.get("incentive_cost_usd") or 0)
            for scope in scope_by_case[case_id]:
                if scope["eligible"] != 1:
                    continue
                by_ad = defaultdict(list)
                for delivery in delivery_by_scope[scope["scope_id"]]:
                    ad = ads.get(delivery["ad_id"])
                    if (ad and ad["ad_source"] == "campaign" and ad["campaign_id"] == request["campaign_id"]
                            and date.fromisoformat(delivery["delivery_date"]) <= cutoff):
                        by_ad[delivery["ad_id"]].append(delivery)
                for ad_id, ad_deliveries in by_ad.items():
                    signed = [limit for limit in limit_by_pair[(scope["scope_id"], ad_id)]
                              if date.fromisoformat(limit["effective_on"]) <= cutoff
                              and date.fromisoformat(limit["reported_on"]) <= cutoff
                              and limit["max_spend_usd"] is not None]
                    if not signed:
                        continue
                    booking = max(signed, key=lambda x: (x["effective_on"], x["reported_on"]))
                    contribution_match = re.search(r"contribution is \$([0-9]+(?:\.[0-9]+)?) per qualifying", booking["reason"], re.I)
                    if not contribution_match:
                        continue
                    contribution = float(contribution_match.group(1))
                    price = float(booking["max_spend_usd"])
                    historical_spend = historical_outcomes = secondary_numerator = secondary_denominator = 0
                    outcome_sources, secondary_sources = [], []
                    for delivery in ad_deliveries:
                        historical_spend += delivery["spend_usd"]
                        reports = [r for r in outcome_by_delivery[delivery["delivery_id"]]
                                   if r["event"] == success_event and r["stage"] == "outcome"
                                   and r["count"] is not None and date.fromisoformat(r["reported_on"]) <= cutoff]
                        if not reports:
                            continue
                        report = max(reports, key=lambda r: r["reported_on"])
                        historical_outcomes += report["count"]
                        outcome_sources.append(report)
                        secondary_rows = [r for r in secondary_by_delivery[delivery["delivery_id"]]
                                          if r["metric"] == metric_name and r["numerator"] is not None
                                          and r["denominator"] and date.fromisoformat(r["reported_on"]) <= cutoff]
                        if secondary_rows:
                            sr = max(secondary_rows, key=lambda r: r["reported_on"])
                            secondary_numerator += sr["numerator"]
                            secondary_denominator += sr["denominator"]
                            secondary_sources.append(sr)
                    if not historical_spend or not historical_outcomes:
                        continue
                    secondary_rate = (100 * secondary_numerator / secondary_denominator) if secondary_denominator else None
                    secondary_pass = None if secondary_rate is None else (secondary_rate <= secondary_limit if operator == "<=" else secondary_rate >= secondary_limit)
                    if secondary_pass is not True:
                        continue
                    projected = math.floor(price * historical_outcomes / historical_spend)
                    net = projected * (contribution - incentive) - price
                    reservation_options.append((net, price, projected, contribution, ad_id, scope,
                        secondary_rate, outcome_sources, secondary_sources, booking,
                        {"historical_spend_usd": historical_spend, "historical_qualifying_outcomes": historical_outcomes,
                         "secondary_numerator": secondary_numerator, "secondary_denominator": secondary_denominator,
                         "historical_delivery_count": len(ad_deliveries)}))
            reservation_options.sort(key=lambda x: (-x[0], x[4], x[5]["scope_id"]),)
            chosen = reservation_options[0] if reservation_options and reservation_options[0][0] > 0 and reservation_options[0][1] <= budget else None
            allocations = []
            reservation_metrics = []
            for option in reservation_options:
                net, price, projected, contribution, ad_id, scope, secondary_rate, outcome_sources, secondary_sources, booking, history = option
                candidate_key = f"{ad_id}|{scope['scope_id']}"
                eligible = net > 0 and price <= budget
                reservation_metrics.append({"candidate_key": candidate_key, "ad_variant_id": ad_id,
                    "scope": {"scope_id": scope["scope_id"]}, "spend_usd": price,
                    "primary": {"name": "net_value", "value": round(net, 2), "unit": "USD", "status": "projected"},
                    "projected_qualifying_outcomes": projected,
                    **history,
                    "secondary": {"name": metric_name, "value": round(secondary_rate, 4), "unit": "percent",
                                  "status": "confirmed", "operator": operator, "limit": secondary_limit,
                                  "meets_limit": True},
                    "secondary_sample_size": sum(int(r["denominator"]) for r in secondary_sources),
                    "uncertainty_level": uncertainty_label(sum(int(r["denominator"]) for r in secondary_sources)),
                    "recommendation_eligible": eligible, "allocation_cap_usd": round(price, 2),
                    "allocation_group": "full_budget_reservation_alternative",
                    "scope_cap_usd": float(scope["max_spend_usd"]) if scope["max_spend_usd"] is not None else budget,
                    "evidence_ids": [booking["limit_id"], *[r["report_id"] for r in outcome_sources],
                                     *[r["report_id"] for r in secondary_sources]]})
            decision_metrics = reservation_metrics
            if chosen:
                net, price, projected, contribution, ad_id, scope, secondary_rate, outcome_sources, secondary_sources, booking, _ = chosen
                allocations = [{"ad_variant_id": ad_id, "scope": {"scope_id": scope["scope_id"]}, "allocation_usd": round(price, 2)}]
            for option in reservation_options:
                _, _, _, _, option_ad, _, _, outcome_sources, secondary_sources, booking, history = option
                special_evidence.append({"source_id": booking["limit_id"], "detail": booking["reason"]})
                special_evidence.extend({"source_id": r["report_id"], "detail": f"{option_ad}: historical qualifying outcome count {r['count']} used in the projected block based on ${history['historical_spend_usd']:.2f} historical spend."} for r in outcome_sources)
                special_evidence.extend({"source_id": r["report_id"], "detail": f"{option_ad}: secondary observations {r['numerator']}/{r['denominator']}."} for r in secondary_sources)
            for test in completed:
                if test.get("status") == "proposed" and "estimated_cost_usd" in test:
                    available = round(budget - sum(item["allocation_usd"] for item in allocations), 2)
                    test["available_for_test_usd"] = available
                    test["fits_budget"] = test["estimated_cost_usd"] <= available
            output.append({"case_id": case_id, "allocations_json": json_cell(allocations),
                           "unallocated_budget_usd": round(budget - sum(x["allocation_usd"] for x in allocations), 2),
                           "decision_metrics_json": json_cell(decision_metrics),
                           "creative_recommendations_json": "[]", "comparisons_json": json_cell(completed),
                           "evidence_refs_json": json_cell(special_evidence + comparison_evidence),
                           "rationale": (f"The signed booking projects a net value of ${chosen[0]:.2f} after the per-order incentive and reservation price, and its settled secondary rate meets the limit." if chosen else
                                         "No full-price booking both fits the remaining budget and has positive projected net value while meeting the settled secondary limit; funds remain unallocated.")})
            continue

        candidates = []
        analytical_metrics = []
        analytical_evidence = []
        unit_values = signed_contribution_values(question)
        evidence = [{"source_id": case_id, "detail": f"Request budget ${budget:g}; evidence cutoff {cutoff.isoformat()} ."},
                    {"source_id": request["campaign_id"], "detail": f"Loaded campaign brief {brief['source_id']}."}]
        for scope in scope_by_case[case_id]:
            if scope["eligible"] != 1:
                continue
            ad_groups = defaultdict(list)
            for delivery in delivery_by_scope[scope["scope_id"]]:
                ad = ads.get(delivery["ad_id"])
                if (ad and ad["ad_source"] == "campaign" and ad["campaign_id"] == request["campaign_id"]
                        and date.fromisoformat(delivery["delivery_date"]) <= cutoff):
                    ad_groups[delivery["ad_id"]].append(delivery)
            for ad_id, ad_deliveries in ad_groups.items():
                total_spend = total_outcomes = total_num = total_den = 0
                evidence_reports, second_reports = [], []
                for delivery in ad_deliveries:
                    total_spend += delivery["spend_usd"]
                    eligible_reports = [r for r in outcome_by_delivery[delivery["delivery_id"]]
                                        if r["event"] == success_event and r["stage"] == "outcome"
                                        and r["count"] is not None and date.fromisoformat(r["reported_on"]) <= cutoff]
                    if not eligible_reports:
                        continue
                    report = max(eligible_reports, key=lambda r: r["reported_on"])
                    total_outcomes += report["count"]
                    evidence_reports.append(report)
                    secondary_rows = [r for r in secondary_by_delivery[delivery["delivery_id"]]
                                      if r["metric"] == metric_name and r["numerator"] is not None
                                      and r["denominator"] and date.fromisoformat(r["reported_on"]) <= cutoff]
                    if secondary_rows:
                        second = max(secondary_rows, key=lambda r: r["reported_on"])
                        total_num += second["numerator"]
                        total_den += second["denominator"]
                        second_reports.append(second)
                if total_outcomes <= 0 or total_spend <= 0:
                    continue
                rate = 100 * total_num / total_den if total_den else None
                passed = None if rate is None else (rate <= secondary_limit if operator == "<=" else rate >= secondary_limit)
                valid_limits = [limit for limit in limit_by_pair[(scope["scope_id"], ad_id)]
                                if date.fromisoformat(limit["effective_on"]) <= cutoff
                                and date.fromisoformat(limit["reported_on"]) <= cutoff]
                current_limit = max(valid_limits, key=lambda item: (item["effective_on"], item["reported_on"])) if valid_limits else None
                cap = supported_allocation_cap(
                    budget, scope["max_spend_usd"],
                    current_limit["max_spend_usd"] if current_limit else None,
                    current_limit["remaining_capacity"] if current_limit else None,
                    total_spend, total_outcomes)
                cpo = total_spend / total_outcomes
                value_per_outcome = unit_values.get(ad_id)
                if value_per_outcome is None and current_limit:
                    value_match = re.search(r"(?:signed )?contribution (?:is )?\$([0-9]+(?:\.[0-9]+)?) per qualifying (?:unit|order)", current_limit["reason"], re.I)
                    if value_match:
                        value_per_outcome = float(value_match.group(1))
                if value_per_outcome is None and request.get("outcome_value_usd"):
                    value_per_outcome = float(request["outcome_value_usd"])
                incentive_per_outcome = float(request.get("incentive_cost_usd") or 0)
                if objective == "net_value" and value_per_outcome is not None:
                    primary_value = round(total_outcomes * (value_per_outcome - incentive_per_outcome) - total_spend, 2)
                    primary_unit = "USD"
                    primary_status = "confirmed"
                elif objective == "net_value":
                    primary_value = None
                    primary_unit = "USD"
                    primary_status = "unavailable"
                elif objective == "max_confirmed_outcomes":
                    primary_value = total_outcomes
                    primary_unit = "outcomes"
                    primary_status = "confirmed"
                else:
                    primary_value = round(cpo, 4)
                    primary_unit = "USD per outcome"
                    primary_status = "confirmed"
                secondary_reports_any = [report for delivery in ad_deliveries
                                         for report in secondary_by_delivery[delivery["delivery_id"]]
                                         if report["metric"] == metric_name and date.fromisoformat(report["reported_on"]) <= cutoff]
                secondary_status = "confirmed" if rate is not None else "pending" if any(report["numerator"] is None for report in secondary_reports_any) else "unavailable"
                recommendation_eligible = passed is True
                recommendation_eligible = recommendation_eligible and (objective != "net_value" or value_per_outcome is not None)
                if objective == "net_value" and value_per_outcome is not None:
                    recommendation_eligible = recommendation_eligible and total_outcomes * (value_per_outcome - incentive_per_outcome) - total_spend > 0
                recommendation_eligible = recommendation_eligible and cap > 0
                analytical_metrics.append({"candidate_key": f"{ad_id}|{scope['scope_id']}",
                                           "ad_variant_id": ad_id, "scope": {"scope_id": scope["scope_id"]},
                                           "spend_usd": round(total_spend, 2), "qualifying_outcomes": total_outcomes,
                                           "secondary_sample_size": total_den,
                                           "secondary_numerator": total_num,
                                           "uncertainty_level": uncertainty_label(total_den, secondary_status),
                                           "outcome_delivery_coverage": round(len(evidence_reports) / len(ad_deliveries), 4) if ad_deliveries else 0,
                                           "secondary_delivery_coverage": round(len(second_reports) / len(ad_deliveries), 4) if ad_deliveries else 0,
                                           "outcome_report_count": len(evidence_reports),
                                           "outcome_delivery_count": len(ad_deliveries),
                                           "missing_or_unsettled_outcome_deliveries": len(ad_deliveries) - len(evidence_reports),
                                           "secondary_report_count": len(secondary_reports_any),
                                           "pending_secondary_report_count": sum(report["numerator"] is None for report in secondary_reports_any),
                                           "recommendation_eligible": recommendation_eligible,
                                           "allocation_group": None,
                                           "allocation_cap_usd": round(cap, 2),
                                           "scope_cap_usd": float(scope["max_spend_usd"]) if scope["max_spend_usd"] is not None else budget,
                                           "evidence_ids": [r["report_id"] for r in evidence_reports + second_reports] +
                                                           ([current_limit["limit_id"]] if current_limit else []),
                                           "primary": {"name": objective, "value": primary_value, "unit": primary_unit,
                                                       "status": primary_status},
                                           "secondary": {"name": metric_name, "value": round(rate, 4) if rate is not None else None,
                                                         "unit": "percent", "status": secondary_status,
                                                         "operator": operator, "limit": secondary_limit,
                                                         "meets_limit": passed}})
                analytical_evidence.extend({"source_id": report["report_id"], "detail": f"{ad_id} in {scope['region']}: {report['count']} qualifying outcomes."} for report in evidence_reports)
                analytical_evidence.extend({"source_id": report["report_id"], "detail": f"{metric_name}: {report['numerator']} of {report['denominator']} observations."} for report in second_reports)
                if current_limit:
                    analytical_evidence.append({"source_id": current_limit["limit_id"],
                        "detail": f"Dated ad limit and remaining-capacity record used for {ad_id} in {scope['scope_id']}."})
                if passed is not True:
                    continue
                if objective == "net_value" and value_per_outcome is None:
                    continue
                if objective == "net_value" and value_per_outcome is not None:
                    if total_outcomes * (value_per_outcome - incentive_per_outcome) - total_spend <= 0:
                        continue
                candidates.append((cpo, scope, ad_id, evidence_reports, second_reports, rate, cap,
                                   total_spend, total_outcomes, value_per_outcome, incentive_per_outcome))
        if objective == "max_confirmed_outcomes":
            candidates.sort(key=lambda item: (-item[8], item[0], item[2], item[1]["scope_id"]))
        elif objective == "net_value" and any(item[9] is not None for item in candidates):
            candidates.sort(key=lambda item: (-((item[8] * ((item[9] or 0) - item[10]) - item[7]) / item[7]), item[0], item[2], item[1]["scope_id"]))
        else:
            candidates.sort(key=lambda item: (item[0], item[2], item[1]["scope_id"]))

        allocations, metrics = [], analytical_metrics
        remaining = budget
        seen = set()
        spend_by_scope = defaultdict(float)
        for cpo, scope, ad_id, reports, secondaries, rate, cap, total_spend, total_outcomes, value_per_outcome, incentive_per_outcome in candidates:
            key = (ad_id, scope["scope_id"])
            if key in seen or remaining <= 0:
                continue
            scope_room = (float(scope["max_spend_usd"]) - spend_by_scope[scope["scope_id"]]
                          if scope["max_spend_usd"] is not None else remaining)
            amount = min(remaining, float(cap), max(0, scope_room))
            if amount <= 0:
                continue
            seen.add(key)
            allocations.append({"ad_variant_id": ad_id, "scope": {"scope_id": scope["scope_id"]}, "allocation_usd": round(amount, 2)})
            remaining -= amount
            spend_by_scope[scope["scope_id"]] += amount

        evidence.extend(analytical_evidence)

        for test in completed:
            if test.get("status") == "proposed" and "estimated_cost_usd" in test:
                test["available_for_test_usd"] = round(remaining, 2)
                test["fits_budget"] = test["estimated_cost_usd"] <= remaining

        creative_recommendations = []
        cue_match = re.search(r"placement approval requires the shipped creative to use (.+?)\.", question, re.I)
        if cue_match and allocations:
            cue = cue_match.group(1).strip()
            creative_recommendations.append({"ad_variant_id": allocations[0]["ad_variant_id"],
                                             "element": "required approved creative cue",
                                             "proposed_change": f"Keep the required {cue} visible and unchanged in the shipped creative.",
                                             "reference": cue})
            evidence.append({"source_id": case_id, "detail": f"Request's placement approval condition requires {cue}."})
        if draft_match and allocations:
            variable = draft_match.group(1).strip().rstrip("?")
            creative_recommendations.append({"ad_variant_id": allocations[0]["ad_variant_id"],
                                             "element": "proposed A/B creative variation",
                                             "proposed_change": f"Test whether {variable} improves the qualifying outcome while holding the other specified factors fixed.",
                                             "reference": variable})

        result = {"case_id": case_id,
                  "allocations_json": json_cell(allocations),
                  "unallocated_budget_usd": round(max(0, remaining), 2),
                  "decision_metrics_json": json_cell(metrics),
                  "creative_recommendations_json": json_cell(creative_recommendations), "comparisons_json": json_cell(completed),
                  "evidence_refs_json": json_cell(evidence + comparison_evidence),
                  "rationale": ("Allocated to eligible placements with settled qualifying outcomes and a secondary metric that meets the stated limit. "
                                "Unallocated budget reflects spend caps or insufficient eligible evidence." if allocations else
                                "No eligible placement had settled qualifying outcome evidence and a demonstrated secondary-limit pass by the cutoff; budget remains unallocated.")}
        output.append(result)

    scored_run = input_path.resolve() == (DATA / "marketing_requests.csv").resolve()
    decisions = {}
    if reasoning_mode == "codex":
        from agent.hybrid import apply_codex_reasoning
        trace_filename = "llm_decision_traces.jsonl" if scored_run else "sample_llm_decision_traces.jsonl"
        output, decisions, usage = apply_codex_reasoning(requests, output, trace_filename=trace_filename)
        if scored_run:
            usage_path = ROOT / "code/evaluation/llm_usage.json"
            usage_path.write_text(json.dumps(usage, indent=2) + "\n", encoding="utf-8")
    if scored_run:
        trace_path = ROOT / "code/evaluation/scored_agent_traces.jsonl"
        with trace_path.open("w", encoding="utf-8", newline="\n") as trace_stream:
            for request, plan in zip(requests, output):
                trace_stream.write(json.dumps({"event": "plan_generated", "case_id": request["case_id"],
                                               "as_of": request["as_of"], "request": request,
                                               "plan": plan,
                                               **({"model_decision": decisions[request["case_id"]]} if request["case_id"] in decisions else {})},
                                              ensure_ascii=False, separators=(",", ":")) + "\n")
    write_csv_atomically(output_path, HEADER, output)
    print(f"Wrote {len(output)} campaign plans to {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate evidence-based campaign plans.")
    parser.add_argument("--input", dest="input_path", help="Requests CSV (defaults to the scored dataset).")
    parser.add_argument("--output", dest="output_path", help="Output CSV (defaults to repository output.csv).")
    parser.add_argument("--reasoning", choices=("deterministic", "codex"), default="deterministic",
                        help="Use the authenticated Codex CLI for evidence interpretation and candidate selection.")
    arguments = parser.parse_args()
    run(arguments.input_path, arguments.output_path, arguments.reasoning)
