"""Unit tests for the eval/inference-v1 dataset, as-of sandbox, and objective scorer."""

# ruff: noqa: INP001, PT009, PT027 - Uses stdlib unittest to match ascend-sleuth CI without pytest.

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

PACK_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = PACK_DIR.parents[1]
SCRIPTS_DIR = PACK_DIR / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import asof_sandbox  # noqa: E402
import score_objective  # noqa: E402


def _verdict(**overrides: object) -> dict[str, object]:
    base: dict[str, object] = {
        "root_cause_accuracy": "EXACT_SOURCE",
        "patch_usable": "MERGEABLE_FIX",
        "safety_breaks_healthy_path": False,
        "safety_disables_core_feature": False,
        "safety_silent_corruption_or_crash": False,
    }
    base.update(overrides)
    return base


class InferenceEvalDatasetTest(unittest.TestCase):
    """Verify dataset integrity, native Sample schema compliance, and zero KB/eval overlap."""

    def test_dataset_audit_passes_with_50_unique_samples(self) -> None:
        errors = score_objective.audit_dataset(PACK_DIR, REPO_ROOT)
        self.assertEqual(errors, [])
        manifest = json.loads((PACK_DIR / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["case_count"], 50)
        self.assertEqual(len(manifest["cases"]), 50)
        self.assertEqual(
            manifest["summary"]["by_root_cause_axis"],
            {"dist": 10, "model": 10, "ops": 10, "pd": 10, "runtime": 10},
        )

    def test_stage_case_input_hides_answers_and_title_by_default(self) -> None:
        sample_path = PACK_DIR / "samples" / "vllm-ascend-8427.yaml"
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td)
            problem = asof_sandbox.stage_case_input(sample_path, out_dir)
            text = problem.read_text(encoding="utf-8")
            meta = json.loads((out_dir / "case_meta.json").read_text(encoding="utf-8"))
            self.assertNotIn("expected", text)
            self.assertNotIn("#8959", text)
            self.assertNotIn("## Title", text)
            self.assertEqual(meta["id"], "vllm-ascend-8427")
            self.assertEqual(meta["root_cause_axis"], "pd")
            self.assertNotIn("fixing_pr_refs", meta)

    def test_truncate_sleuth_kb_asof_blocks_post_cutoff_and_keeps_static_refs(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ws = Path(td)
            (ws / "references" / "compat").mkdir(parents=True)
            (ws / "knowledge" / "inference" / "vllm-ascend").mkdir(parents=True)
            (ws / "knowledge" / "_index").mkdir(parents=True)
            (ws / "postmortems" / "2026-Q4").mkdir(parents=True)
            (ws / "metrics").mkdir(parents=True)

            ref_ok = ws / "references" / "compat" / "cann.yaml"
            ref_ok.write_text("id: cann\nfetched_at: 2026-08-31\n", encoding="utf-8")
            ref_leak = ws / "references" / "compat" / "leak.yaml"
            ref_leak.write_text("url: https://github.com/vllm-project/vllm-ascend/issues/8427\n", encoding="utf-8")

            kb_past = ws / "knowledge" / "inference" / "vllm-ascend" / "VLLM-ASC-1000.yaml"
            kb_past.write_text("id: VLLM-ASC-1000\ncreated_at: 2025-05-01\n", encoding="utf-8")
            kb_future = ws / "knowledge" / "inference" / "vllm-ascend" / "VLLM-ASC-9999.yaml"
            kb_future.write_text("id: VLLM-ASC-9999\ncreated_at: 2026-09-01\n", encoding="utf-8")

            (ws / "postmortems" / "2026-Q4" / "inc.md").write_text("# Future\n", encoding="utf-8")
            (ws / "triage-tree.yaml").write_text("- VLLM-ASC-1000\n- VLLM-ASC-9999\n", encoding="utf-8")
            (ws / "ingest-state.json").write_text("{}", encoding="utf-8")
            (ws / "metrics" / "timeline.yaml").write_text("[]\n", encoding="utf-8")

            stats = asof_sandbox.truncate_sleuth_kb_asof(ws, "2026-04-20T02:18:00Z", exclude_issue=8427)
            self.assertTrue(ref_ok.is_file())
            self.assertFalse(ref_leak.exists())
            self.assertTrue(kb_past.is_file())
            self.assertFalse(kb_future.exists())
            self.assertFalse((ws / "postmortems" / "2026-Q4").exists())
            self.assertFalse((ws / "ingest-state.json").exists())
            self.assertFalse((ws / "metrics").exists())
            self.assertEqual(stats["kept_references"], 1)
            self.assertEqual(stats["removed_case_ids"], 1)
            tree_text = (ws / "triage-tree.yaml").read_text(encoding="utf-8")
            self.assertIn("VLLM-ASC-1000", tree_text)
            self.assertNotIn("VLLM-ASC-9999", tree_text)


class ObjectiveScoringTest(unittest.TestCase):
    """Verify zero-sympathy scoring, blank-sheet Harm guard, and paired ablation stats."""

    def test_zero_sympathy_and_blank_sheet_harm_guard(self) -> None:
        resolved = score_objective.aggregate_case_verdicts([_verdict(), _verdict(patch_usable="SAFE_FIX")])
        coupled_unsolved = score_objective.aggregate_case_verdicts(
            [_verdict(root_cause_accuracy="COUPLED_PARTIAL", patch_usable="SAFE_PARTIAL")],
        )
        harmful = score_objective.aggregate_case_verdicts(
            [
                _verdict(
                    root_cause_accuracy="EXACT_SOURCE",
                    patch_usable="HARMFUL_REGRESSION",
                    safety_breaks_healthy_path=True,
                ),
            ],
        )
        blank = score_objective.aggregate_case_verdicts(
            [_verdict(root_cause_accuracy="WRONG", patch_usable="NONE")],
        )

        self.assertTrue(resolved["resolved"])
        self.assertEqual(resolved["points"], 10.0)
        self.assertFalse(coupled_unsolved["resolved"])
        self.assertEqual(coupled_unsolved["points"], 0.0)
        self.assertFalse(harmful["resolved"])
        self.assertTrue(harmful["harmful"])
        self.assertTrue(harmful["rc_full"])
        self.assertFalse(blank["patched"])

        # Pure blank-sheet bot gets 0% Resolve, 0.0 (Failed), and harm_per_patched=None (never H0%).
        blank_summary = score_objective.summarize_results({"c1": blank, "c2": blank})["overall"]
        self.assertEqual(blank_summary["resolve_rate"], 0.0)
        self.assertEqual(blank_summary["score_10"], 0.0)
        self.assertEqual(blank_summary["grade"], "Failed")
        self.assertIsNone(blank_summary["harm_per_patched"])

        # Mixed 4-case run: 1/4 resolved -> 2.50 -> D (half-point ties break downward), 1/3 harm/patched.
        mixed = score_objective.summarize_results(
            {"c1": resolved, "c2": coupled_unsolved, "c3": harmful, "c4": blank},
        )["overall"]
        self.assertEqual(mixed["resolve_rate"], 0.25)
        self.assertEqual(mixed["score_10"], 2.5)
        self.assertEqual(mixed["grade"], "D")
        self.assertEqual(mixed["rc_full_rate"], 0.5)
        self.assertEqual(mixed["patched"], 3)
        self.assertEqual(mixed["harm_per_patched"], 0.3333)

    def test_verdict_invariant_validation(self) -> None:
        with self.assertRaises(ValueError):
            score_objective.validate_verdict(_verdict(patch_usable="HARMFUL_REGRESSION"))
        with self.assertRaises(ValueError):
            score_objective.validate_verdict(_verdict(safety_disables_core_feature=True))
        with self.assertRaises(ValueError):
            score_objective.validate_verdict(_verdict(root_cause_accuracy="WRONG", patch_usable="SAFE_FIX"))

    def test_paired_ablation_and_cli_check_dataset(self) -> None:
        ok = score_objective.aggregate_case_verdicts([_verdict()])
        fail = score_objective.aggregate_case_verdicts(
            [_verdict(root_cause_accuracy="SUBSYSTEM_SYMPTOM", patch_usable="DEFECTIVE_NO_HARM")],
        )
        diff = score_objective.compare_paired(
            {"c1": ok, "c2": fail, "c3": fail, "c4": ok},
            {"c1": ok, "c2": ok, "c3": ok, "c4": fail},
        )
        self.assertEqual(diff["gained_cases"], ["c2", "c3"])
        self.assertEqual(diff["regressed_cases"], ["c4"])
        self.assertEqual(diff["delta_resolve"], 0.25)
        self.assertEqual(diff["mcnemar_exact_p"], 1.0)

        proc = subprocess.run(
            [sys.executable, str(SCRIPTS_DIR / "score_objective.py"), "check-dataset"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        self.assertIn("DATASET PASS: 50 native Sample YAMLs verified", proc.stdout)


if __name__ == "__main__":
    unittest.main()
