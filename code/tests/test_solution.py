import csv
import json
import sys
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
ROOT = CODE.parent
sys.path.insert(0, str(CODE))

import tools
import main
from agent.hybrid import _comparison_creatives
from agent.hybrid import load_checkpoint_cache
from agent.media_inspection import (
    supported_media_asset_paths,
    validate_creative_analysis_report,
    validate_partial_creative_analysis_report,
)


class SubmissionChecks(unittest.TestCase):
    BASE_REQUEST = {
        "case_id": "case_test",
        "campaign_id": "campaign_test",
        "question": "Test question",
        "as_of": "2026-12-12",
        "decision_deadline": "2026-12-15",
        "budget_usd": "100",
        "objective": "cost_per_outcome",
        "success_event": "outcome",
        "outcome_value_usd": "",
        "incentive_cost_usd": "",
        "secondary_metric": "guardrail",
        "secondary_operator": "<=",
        "secondary_limit_pct": "10",
    }

    def write_request_csv(self, directory, fieldnames, rows):
        path = directory / "requests.csv"
        with path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fieldnames, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        return path

    def test_missing_csv_headers_are_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            path = self.write_request_csv(
                directory,
                ["case_id", "campaign_id"],
                [{"case_id": "case_test", "campaign_id": "campaign_test"}],
            )
            with self.assertRaises(main.InputValidationError) as error:
                main.validate_requests(path)
            self.assertIn("missing required headers", str(error.exception).lower())

    def test_missing_case_ids_are_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            row = dict(self.BASE_REQUEST)
            row["case_id"] = ""
            path = self.write_request_csv(
                Path(temporary),
                list(row),
                [row],
            )
            with self.assertRaises(main.InputValidationError) as error:
                main.validate_requests(path)
            self.assertIn("missing required value 'case_id'", str(error.exception).lower())
            self.assertIn("row 2", str(error.exception).lower())

    def test_invalid_numeric_values_are_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            row = dict(self.BASE_REQUEST)
            row["budget_usd"] = "not-a-number"
            path = self.write_request_csv(Path(temporary), list(row), [row])
            with self.assertRaises(main.InputValidationError) as error:
                main.validate_requests(path)
            self.assertIn("invalid numeric value", str(error.exception).lower())
            self.assertIn("row 2", str(error.exception).lower())

    def test_negative_numeric_values_are_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            row = dict(self.BASE_REQUEST)
            row["secondary_limit_pct"] = "-1"
            path = self.write_request_csv(Path(temporary), list(row), [row])
            with self.assertRaises(main.InputValidationError) as error:
                main.validate_requests(path)
            self.assertIn("negative numeric", str(error.exception).lower())

    def test_invalid_dates_are_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            row = dict(self.BASE_REQUEST)
            row["as_of"] = "12/31/2026"
            path = self.write_request_csv(Path(temporary), list(row), [row])
            with self.assertRaises(main.InputValidationError) as error:
                main.validate_requests(path)
            self.assertIn("invalid iso date", str(error.exception).lower())
            self.assertIn("row 2", str(error.exception).lower())

    def test_malformed_csv_records_are_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "requests.csv"
            path.write_text(
                "case_id,campaign_id,question,as_of,decision_deadline,budget_usd,"
                "objective,success_event,secondary_metric,secondary_operator,"
                "secondary_limit_pct\n"
                "case_test,campaign_test,Test question,2026-12-12,2026-12-15,100,"
                "cost_per_outcome,outcome,guardrail,<=,10,extra_column\n",
                encoding="utf-8",
            )
            with self.assertRaises(main.InputValidationError) as error:
                main.validate_requests(path)
            self.assertIn("malformed csv", str(error.exception).lower())

    def test_missing_input_file_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "missing.csv"
            with self.assertRaises(main.InputValidationError) as error:
                main.validate_requests(path)
            self.assertIn("not found", str(error.exception).lower())

    def test_atomic_write_failure_preserves_destination_and_cleans_temp(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            destination = directory / "output.csv"
            destination.write_text("original submission\n", encoding="utf-8")
            fieldnames = ["case_id", "rationale"]
            rows = [{"case_id": "case_test", "rationale": "test"}]
            with patch("main.os.replace", side_effect=OSError("simulated replace failure")):
                with self.assertRaises(RuntimeError):
                    main.write_csv_atomically(destination, fieldnames, rows)
            self.assertEqual(destination.read_text(encoding="utf-8"), "original submission\n")
            self.assertEqual(list(directory.glob(".output.csv.*.tmp")), [])

    def test_incomplete_creative_cache_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            media_root = Path(temporary) / "media"
            media_root.mkdir()
            jpg = media_root / "example.jpg"
            jpg.write_bytes(b"not-an-image")
            png = media_root / "example.png"
            png.write_bytes(b"not-an-image")
            expected = supported_media_asset_paths(media_root)
            stale_report = {
                "complete": True,
                "asset_count": 1,
                "still_images_inspected": 1,
                "videos_decoded_and_inspected": 0,
                "inspections": [{
                    "asset_path": "media/example.jpg",
                    "media_type": "image",
                }],
            }
            self.assertFalse(validate_creative_analysis_report(stale_report, expected))

    def test_creative_cache_accepts_complete_supported_asset_paths(self):
        with tempfile.TemporaryDirectory() as temporary:
            media_root = Path(temporary) / "media"
            media_root.mkdir()
            for name in ("one.jpg", "two.jpeg", "three.png", "four.mp4"):
                (media_root / name).write_bytes(b"synthetic")
            expected = supported_media_asset_paths(media_root)
            inspections = [
                {
                    "asset_path": asset_path,
                    "media_type": "video" if asset_path.endswith(".mp4") else "image",
                }
                for asset_path in sorted(expected)
            ]
            report = {
                "complete": True,
                "asset_count": 4,
                "still_images_inspected": 3,
                "videos_decoded_and_inspected": 1,
                "inspections": inspections,
            }
            self.assertTrue(validate_creative_analysis_report(report, expected))

    def test_incomplete_partial_creative_cache_is_rejected(self):
        expected = {
            "dataset/media/example.jpg",
            "dataset/media/example.mp4",
        }
        partial = {
            "complete": False,
            "inspections": [{
                "asset_path": "dataset/media/example.jpg",
                "media_type": "video",
            }],
            "usage": {},
        }
        self.assertFalse(validate_partial_creative_analysis_report(partial, expected))

    def test_invalid_checkpoint_records_are_ignored(self):
        with tempfile.TemporaryDirectory() as temporary:
            checkpoint = Path(temporary) / "reasoning.partial"
            checkpoint.write_text(
                "{invalid json}\n"
                '{"campaign_id":"campaign_valid","prompt_hash":"hash","model":"model",'
                '"usage":{"calls":1},"output":{"plans":[]}}\n'
                '{"campaign_id":"campaign_bad","prompt_hash":"hash","model":"model"}\n',
                encoding="utf-8",
            )
            cached = load_checkpoint_cache(checkpoint)
            self.assertEqual(set(cached), {"campaign_valid"})

    def test_output_covers_requests_and_contract(self):
        with (ROOT / "dataset/marketing_requests.csv").open(encoding="utf-8-sig", newline="") as stream:
            requests = list(csv.DictReader(stream))
        with (ROOT / "output.csv").open(encoding="utf-8", newline="") as stream:
            output = list(csv.DictReader(stream))
        expected = ["case_id", "allocations_json", "unallocated_budget_usd", "decision_metrics_json",
                    "creative_recommendations_json", "comparisons_json", "evidence_refs_json", "rationale"]
        self.assertEqual(list(output[0]), expected)
        self.assertEqual([row["case_id"] for row in output], [row["case_id"] for row in requests])
        for row in output:
            for column in ("allocations_json", "decision_metrics_json", "creative_recommendations_json",
                           "comparisons_json", "evidence_refs_json"):
                self.assertIsInstance(json.loads(row[column]), list)

    def test_budgets_and_allocations_are_nonnegative(self):
        with (ROOT / "dataset/marketing_requests.csv").open(encoding="utf-8-sig", newline="") as stream:
            requests = {row["case_id"]: row for row in csv.DictReader(stream)}
        with (ROOT / "output.csv").open(encoding="utf-8", newline="") as stream:
            output = list(csv.DictReader(stream))
        for row in output:
            request = requests[row["case_id"]]
            allocations = json.loads(row["allocations_json"])
            total = sum(float(item["allocation_usd"]) for item in allocations)
            self.assertTrue(all(float(item["allocation_usd"]) >= 0 for item in allocations))
            self.assertLessEqual(total, float(request["budget_usd"]) + 0.01)
            self.assertAlmostEqual(float(row["unallocated_budget_usd"]), float(request["budget_usd"]) - total, places=2)

    def test_read_tools_use_real_inputs_and_cutoff(self):
        with (ROOT / "dataset/marketing_requests.csv").open(encoding="utf-8-sig", newline="") as stream:
            request = next(csv.DictReader(stream))
        brief = tools.get_campaign_brief(request["campaign_id"])
        self.assertIn(request["campaign_id"], brief["text"])
        scopes = tools.get_case_scopes(request["case_id"])
        self.assertTrue(scopes)
        self.assertTrue(all(scope["case_id"] == request["case_id"] for scope in scopes))
        tests = tools.get_completed_test_assignments(request["case_id"], request["as_of"])
        self.assertTrue(all(row["reported_on"] <= request["as_of"] and row["delivery_date"] <= request["as_of"] for row in tests))

    def test_comparison_creatives_map_to_cutoff_valid_delivery_ads(self):
        with (ROOT / "dataset/marketing_requests.csv").open(encoding="utf-8-sig", newline="") as stream:
            requests = list(csv.DictReader(stream))
        assignments = _comparison_creatives(requests)
        self.assertTrue(any(assignments.values()))
        cutoffs = {request["case_id"]: request["as_of"] for request in requests}
        self.assertTrue(all(item["reported_on"] <= cutoffs[case_id]
                            for case_id, items in assignments.items() for item in items))
        self.assertTrue(all(item["ad_id"] and item["comparison_id"]
                            for items in assignments.values() for item in items))

    def test_scored_run_trace_covers_each_request(self):
        trace_path = CODE / "evaluation/scored_agent_traces.jsonl"
        with trace_path.open(encoding="utf-8") as stream:
            traces = [json.loads(line) for line in stream]
        with (ROOT / "dataset/marketing_requests.csv").open(encoding="utf-8-sig", newline="") as stream:
            request_ids = [row["case_id"] for row in csv.DictReader(stream)]
        self.assertEqual([trace["case_id"] for trace in traces], request_ids)
        self.assertTrue(all(trace["event"] == "plan_generated" for trace in traces))


if __name__ == "__main__":
    unittest.main()
