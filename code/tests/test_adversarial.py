import csv
import sys
import tempfile
import unittest
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))

from agent.constraints import (allocation_amount, eligible_candidate_keys, guardrail_passes,
                               supported_allocation_cap, uncertainty_label, validate_funding_order)
from agent.hybrid import _bounded_allocations
from agent.media_inspection import DATA, sample_video
from main import signed_contribution_values


def metric(key, *, eligible=True, value=2.0, operator="<=", limit=5.0, sample=500):
    return {"candidate_key": key, "ad_variant_id": key.split("|")[0],
            "scope": {"scope_id": key.split("|")[1]}, "recommendation_eligible": eligible,
            "allocation_cap_usd": 80, "scope_cap_usd": 100,
            "secondary": {"value": value, "operator": operator, "limit": limit,
                          "status": "confirmed" if sample else "unavailable"},
            "secondary_sample_size": sample}


class AdversarialDecisionChecks(unittest.TestCase):
    def test_highest_click_ad_loses_when_objective_evidence_rejects_it(self):
        click_winner = metric("ad_clicks|scope_a", eligible=False, value=9.0)
        business_winner = metric("ad_orders|scope_a", eligible=True, value=4.0)
        click_winner["clicks"] = 100000
        business_winner["clicks"] = 20
        self.assertEqual(eligible_candidate_keys([click_winner, business_winner]), {"ad_orders|scope_a"})

    def test_high_conversion_volume_does_not_override_failed_guardrail(self):
        item = metric("ad_volume|scope_a", eligible=True, value=8.01, limit=8.0)
        item["qualifying_outcomes"] = 5000
        self.assertEqual(eligible_candidate_keys([item]), set())

    def test_guardrail_boundary_and_both_operators(self):
        self.assertTrue(guardrail_passes(8, "<=", 8))
        self.assertFalse(guardrail_passes(8.01, "<=", 8))
        self.assertTrue(guardrail_passes(8, ">=", 8))
        self.assertFalse(guardrail_passes(7.99, ">=", 8))

    def test_incomplete_or_missing_secondary_evidence_is_ineligible(self):
        missing = metric("ad_missing|scope_a", value=None)
        pending = metric("ad_pending|scope_a", value=None, sample=0)
        self.assertEqual(eligible_candidate_keys([missing, pending]), set())

    def test_tiny_sample_is_explicitly_flagged_for_reasoning(self):
        self.assertEqual(uncertainty_label(4), "small_sample")
        self.assertEqual(uncertainty_label(500), "larger_sample")
        self.assertEqual(uncertainty_label(0), "no_sample_size")
        self.assertEqual(uncertainty_label(100, "pending"), "incomplete_or_unsettled")

    def test_no_eligible_ad_leaves_full_budget_unallocated(self):
        allocations, unallocated = _bounded_allocations([], [metric("ad_x|scope_a", eligible=False)], 120)
        self.assertEqual(allocations, [])
        self.assertEqual(unallocated, 120)

    def test_insufficient_evidence_does_not_consume_budget(self):
        allocations, unallocated = _bounded_allocations([], [metric("ad_x|scope_a")], 200)
        self.assertEqual(allocations, [])
        self.assertEqual(unallocated, 200)

    def test_candidate_cap_and_remaining_budget_reconcile(self):
        options = [metric("ad_a|scope_a"), metric("ad_b|scope_b")]
        allocations, unallocated = _bounded_allocations(["ad_a|scope_a", "ad_b|scope_b"], options, 100)
        self.assertEqual(sum(row["allocation_usd"] for row in allocations) + unallocated, 100)
        self.assertEqual(allocations[0]["allocation_usd"], 80)
        self.assertEqual(allocations[1]["allocation_usd"], 20)

    def test_scope_cap_is_enforced_across_candidate_allocations(self):
        first = metric("ad_a|scope_a")
        second = metric("ad_b|scope_a")
        first["allocation_cap_usd"] = second["allocation_cap_usd"] = 90
        first["scope_cap_usd"] = second["scope_cap_usd"] = 65
        allocations, unallocated = _bounded_allocations([first["candidate_key"], second["candidate_key"]], [first, second], 120)
        self.assertEqual(sum(row["allocation_usd"] for row in allocations), 65)
        self.assertEqual(unallocated, 55)

    def test_full_budget_reservation_options_are_mutually_exclusive(self):
        first = metric("ad_a|scope_a")
        second = metric("ad_b|scope_b")
        first["allocation_cap_usd"] = second["allocation_cap_usd"] = 50
        first["allocation_group"] = second["allocation_group"] = "reservation"
        allocations, unallocated = _bounded_allocations([first["candidate_key"], second["candidate_key"]], [first, second], 120)
        self.assertEqual(len(allocations), 1)
        self.assertEqual(unallocated, 70)

    def test_invalid_or_conflicting_model_candidate_is_rejected(self):
        with self.assertRaises(ValueError):
            validate_funding_order(["ad_bad|scope_x"], {"ad_good|scope_a"})
        with self.assertRaises(ValueError):
            validate_funding_order(["ad_good|scope_a", "ad_good|scope_a"], {"ad_good|scope_a"})

    def test_cent_rounding_never_exceeds_any_constraint(self):
        self.assertEqual(allocation_amount(10.005, 9.99, 12), 9.99)
        self.assertEqual(allocation_amount(-3, 10, 10), 0)

    def test_dated_ad_cap_bounds_the_candidate(self):
        self.assertEqual(supported_allocation_cap(100, scope_cap=90, ad_cap=25), 25)

    def test_unit_capacity_is_converted_to_supported_media_spend(self):
        # At $12 historical spend per qualifying outcome, four remaining units support $48.
        self.assertEqual(supported_allocation_cap(100, remaining_units=4,
                                                  historical_spend=120, qualifying_outcomes=10), 48)

    def test_video_decoder_extracts_timestamped_frames(self):
        videos = sorted(DATA.joinpath("media").rglob("*.mp4"))
        self.assertTrue(videos)
        with tempfile.TemporaryDirectory() as temporary:
            storyboard = Path(temporary) / "video.jpg"
            metadata = sample_video(videos[0], storyboard)
            self.assertTrue(storyboard.is_file())
            self.assertEqual(len(metadata["frame_timestamps_seconds"]), 3)
            self.assertEqual(metadata["frame_timestamps_seconds"], sorted(metadata["frame_timestamps_seconds"]))

    def test_signed_contribution_terms_reuse_units_for_following_ads(self):
        with (DATA / "marketing_requests.csv").open(encoding="utf-8-sig", newline="") as stream:
            request = next(row for row in csv.DictReader(stream) if row["case_id"] == "case_36")
        self.assertEqual(signed_contribution_values(request["question"]), {"ad_09": 22.0, "ad_11": 25.0})


if __name__ == "__main__":
    unittest.main()
