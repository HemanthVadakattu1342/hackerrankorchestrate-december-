"""Read-only campaign evidence tools used to inspect challenge records."""

import json
import sqlite3
from contextlib import closing
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "dataset"


def _query(database, sql, parameters=()):
    with closing(sqlite3.connect(DATA / database)) as connection:
        connection.row_factory = sqlite3.Row
        return [dict(row) for row in connection.execute(sql, parameters)]


def get_campaign_brief(campaign_id):
    """Return the exact supplied campaign brief, or raise FileNotFoundError."""
    for path in (DATA / "campaign_briefs").glob("*.md"):
        content = path.read_text(encoding="utf-8")
        if f"`{campaign_id}`" in content:
            return {"campaign_id": campaign_id, "source_id": path.stem, "text": content}
    raise FileNotFoundError(f"No campaign brief for {campaign_id}")


def get_case_scopes(case_id):
    """Return all client scopes for a request, including eligibility and caps."""
    return _query("case_scopes.sqlite", "SELECT * FROM case_scopes WHERE case_id = ? ORDER BY scope_id", (case_id,))


def get_performance(delivery_id, as_of):
    """Join delivery, creative, outcomes and secondary evidence as of a date."""
    delivery_rows = _query(
        "delivery_report.sqlite",
        "SELECT d.*, s.case_id, s.country, s.region, s.audience, s.platform, s.channel, s.device, s.os, s.language, s.age_band, s.eligible "
        "FROM delivery_report d JOIN case_scopes s USING(scope_id) WHERE d.delivery_id = ?", (delivery_id,))
    if not delivery_rows:
        return None
    delivery = delivery_rows[0]
    ad = _query("ads.sqlite", "SELECT * FROM ads WHERE ad_id = ?", (delivery["ad_id"],))
    outcomes = [row for row in _query("outcome_reports.sqlite", "SELECT * FROM outcome_reports WHERE delivery_id = ?", (delivery_id,))
                if row["reported_on"] <= as_of]
    secondary = [row for row in _query("secondary_reports.sqlite", "SELECT * FROM secondary_reports WHERE delivery_id = ?", (delivery_id,))
                 if row["reported_on"] <= as_of]
    limits = [row for row in _query("ad_limits.sqlite", "SELECT * FROM ad_limits WHERE scope_id = ? AND ad_id = ?",
                                    (delivery["scope_id"], delivery["ad_id"]))
              if row["reported_on"] <= as_of and row["effective_on"] <= as_of]
    return {"delivery": delivery, "creative": ad[0] if ad else None, "outcomes": outcomes,
            "secondary_reports": secondary, "ad_limits": limits}


def get_creative(ad_id):
    """Return copy, CTA and verified local asset metadata; never infer image content."""
    ads = _query("ads.sqlite", "SELECT * FROM ads WHERE ad_id = ?", (ad_id,))
    if not ads:
        return None
    ad = ads[0]
    media = (DATA / ad["media_path"]).resolve() if ad["media_path"] else None
    result = {**ad, "media_exists": bool(media and media.is_file()),
              "media_bytes": media.stat().st_size if media and media.is_file() else None}
    return result


def get_video_segments(delivery_id, as_of):
    """Return timestamped video engagement segments available by the cutoff."""
    return [row for row in _query("video_segment_metrics.sqlite",
                                  "SELECT * FROM video_segment_metrics WHERE delivery_id = ? ORDER BY segment_start_ms",
                                  (delivery_id,)) if row["reported_on"] <= as_of]


def get_completed_test_assignments(case_id, as_of):
    """Return test designs tied to this case's deliveries and reported by cutoff."""
    assignments = [row for row in _query("ab_tests.sqlite", "SELECT * FROM ab_tests ORDER BY comparison_id, arm_id, delivery_id")
                   if row["reported_on"] <= as_of]
    delivery_ids = {row["delivery_id"] for row in assignments}
    deliveries = {row["delivery_id"]: row for row in _query("delivery_report.sqlite", "SELECT * FROM delivery_report")
                  if row["delivery_id"] in delivery_ids and row["delivery_date"] <= as_of}
    scope_ids = {row["scope_id"] for row in _query("case_scopes.sqlite", "SELECT * FROM case_scopes WHERE case_id = ? AND eligible = 1", (case_id,))}
    result = []
    for assignment in assignments:
        delivery = deliveries.get(assignment["delivery_id"])
        if delivery and delivery["scope_id"] in scope_ids:
            result.append({**assignment, **{key: delivery[key] for key in ("scope_id", "ad_id", "spend_usd", "delivery_date")}})
    return result


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Inspect supplied campaign evidence.")
    parser.add_argument("case_id")
    parser.add_argument("as_of")
    args = parser.parse_args()
    scopes = get_case_scopes(args.case_id)
    print(json.dumps({"scopes": scopes, "tests": get_completed_test_assignments(args.case_id, args.as_of)}, indent=2))
