"""Zero-dependency unittest suite for eval/pr-lookup-v1 (PR-Bench v1.0).

Run from repo root:
    python3 -m unittest discover -s eval/pr-lookup-v1/tests -p 'test_*.py' -v
"""

# ruff: noqa: INP001, PT009 - Uses stdlib unittest to match ascend-sleuth CI without pytest.

from __future__ import annotations

import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

DATASET_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = DATASET_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import score_objective as scorer  # noqa: E402
import validate_dataset as validator  # noqa: E402


class TestDatasetValidation(unittest.TestCase):
    def test_frozen_dataset_passes_all_invariants(self) -> None:
        res = validator.validate_dataset(DATASET_ROOT, sealed_ood=True)
        self.assertTrue(res["ok"], f"Validation failed: {res['errors']}")
        self.assertEqual(res["counts"]["total"], 60)
        self.assertEqual(res["counts"]["dev"], 20)
        self.assertEqual(res["counts"]["ood"], 40)
        self.assertEqual(res["counts"]["ood_sealed_files"], 120)
        self.assertEqual(res["seal_errors"], 0)
        self.assertEqual(res["leak_errors"], 0)
        self.assertEqual(res["blacklist_hits"], 0)
        self.assertEqual(res["cross_split_overlaps"], 0)

    def test_ood_tamper_breaks_sha256_seal(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            copy_root = Path(tmp) / "pr-lookup-v1"
            shutil.copytree(DATASET_ROOT, copy_root)
            target = copy_root / "cases" / "ood_t1_01" / "prompt.md"
            target.write_text(target.read_text(encoding="utf-8") + "\n ", encoding="utf-8")

            res = validator.validate_dataset(copy_root, sealed_ood=True)
            self.assertFalse(res["ok"])
            self.assertGreaterEqual(res["seal_errors"], 2)

    def test_pr_leak_in_blind_prompt_detected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            copy_root = Path(tmp) / "pr-lookup-v1"
            shutil.copytree(DATASET_ROOT, copy_root)
            oracle = json.loads((copy_root / "oracles" / "dev_t1_01.oracle.json").read_text(encoding="utf-8"))
            pr_num = oracle["expected_fixes"][0]["pr"]
            target = copy_root / "cases" / "dev_t1_01" / "prompt.md"
            target.write_text(target.read_text(encoding="utf-8") + f"\nFixed by #{pr_num}\n", encoding="utf-8")

            res = validator.validate_dataset(copy_root, sealed_ood=True)
            self.assertFalse(res["ok"])
            self.assertGreaterEqual(res["leak_errors"], 1)


class TestObjectiveScoring(unittest.TestCase):
    def setUp(self) -> None:
        _, self.oracles = scorer.load_oracles(DATASET_ROOT, split="all")

    def _build_perfect_preds(self) -> dict[str, dict]:
        preds = {}
        for o in self.oracles:
            cid = o["case_id"]
            preds[cid] = {
                "case_id": cid,
                "predicted_status": o["expected_status"],
                "predicted_fixes": [
                    f"{f['repo']}#{f['pr']}" for f in o["expected_fixes"]
                ],
                "predicted_tag_verdicts": dict(o["tag_matrix"]),
                "predicted_arm_verdicts": {
                    a["arm_id"]: a["expected_verdict"]
                    for a in o.get("paired_clean_arms", [])
                },
            }
        return preds

    def test_perfect_oracle_scores_100_and_zero_fpr(self) -> None:
        preds = self._build_perfect_preds()
        res = scorer.evaluate_predictions(DATASET_ROOT, preds, split="all")
        ov = res["overall"]
        self.assertEqual(ov["n"], 60)
        self.assertEqual(ov["strict_resolve_rate"], 1.0)
        self.assertEqual(ov["status_accuracy"], 1.0)
        self.assertEqual(ov["pr_metrics"]["all_cases_micro_f1"], 1.0)
        self.assertEqual(ov["pr_metrics"]["macro_f1"], 1.0)
        self.assertEqual(ov["pr_metrics"]["exact_pr_match_rate"], 1.0)
        self.assertEqual(ov["pr_metrics"]["cross_repo_t4b_exact_rate"], 1.0)
        self.assertEqual(ov["tag_metrics"]["tag_verdict_accuracy"], 1.0)
        self.assertEqual(ov["fpr_metrics"]["t4a_unfixed_fpr"], 0.0)
        self.assertEqual(ov["fpr_metrics"]["t2_pure_clean_fpr"], 0.0)
        self.assertEqual(ov["fpr_metrics"]["t2_paired_clean_arm_fpr"], 0.0)
        self.assertEqual(ov["fpr_metrics"]["combined_negative_fpr"], 0.0)

    def test_empty_predictions_get_zero_sympathy_credit(self) -> None:
        res = scorer.evaluate_predictions(DATASET_ROOT, {}, split="all")
        ov = res["overall"]
        self.assertEqual(ov["strict_resolve_rate"], 0.0)
        self.assertEqual(ov["status_accuracy"], 0.0)
        self.assertEqual(ov["pr_metrics"]["all_cases_micro_recall"], 0.0)
        self.assertEqual(ov["tag_metrics"]["tag_verdict_accuracy"], 0.0)
        self.assertEqual(ov["fpr_metrics"]["t4a_unfixed_fpr"], 1.0)
        self.assertEqual(ov["fpr_metrics"]["t2_pure_clean_fpr"], 1.0)

    def test_noisy_hallucinating_baseline_triggers_fpr_and_precision_penalties(self) -> None:
        preds = self._build_perfect_preds()
        # Hallucinate a bogus PR on every T4a negative and on pure clean control ood_t2_08,
        # mark paired clean arm as AFFECTED, and predict AFFECTED on every tag.
        for o in self.oracles:
            cid = o["case_id"]
            if o["track"] == "T4a_unfixed_neg" or o["clean_control"]:
                preds[cid]["predicted_status"] = "ALREADY_FIXED"
                preds[cid]["predicted_fixes"] = ["vllm-project/vllm-ascend#99999"]
            if o["tag_matrix"]:
                preds[cid]["predicted_tag_verdicts"] = dict.fromkeys(o["tag_matrix"], "AFFECTED")
            for a in o.get("paired_clean_arms", []):
                preds[cid]["predicted_arm_verdicts"][a["arm_id"]] = "AFFECTED"

        res = scorer.evaluate_predictions(DATASET_ROOT, preds, split="all")
        ov = res["overall"]
        self.assertEqual(ov["fpr_metrics"]["t4a_unfixed_fpr"], 1.0)
        self.assertEqual(ov["fpr_metrics"]["t2_pure_clean_fpr"], 1.0)
        self.assertEqual(ov["fpr_metrics"]["t2_paired_clean_arm_fpr"], 1.0)
        self.assertEqual(ov["fpr_metrics"]["combined_negative_fpr"], 1.0)
        # Positive micro precision stays 1.0 while all_cases_micro_precision drops due to negative FPs
        self.assertEqual(ov["pr_metrics"]["positive_micro_precision"], 1.0)
        self.assertLess(ov["pr_metrics"]["all_cases_micro_precision"], 1.0)
        # Always-AFFECTED cannot ace FIXED/PARTIAL/SAFE tags
        self.assertLess(ov["tag_metrics"]["tag_verdict_accuracy"], 0.80)

    def test_compare_and_jsonl_loading_and_split_filtering(self) -> None:
        cand = self._build_perfect_preds()
        base = self._build_perfect_preds()
        # Break 5 dev cases in baseline
        for cid in ["dev_t1_01", "dev_t1_02", "dev_t2_01", "dev_t3_01", "dev_t4_01"]:
            base[cid] = {"case_id": cid, "predicted_status": "ALREADY_FIXED", "predicted_fixes": ["vllm-ascend#1"]}

        with tempfile.TemporaryDirectory() as tmp:
            p_base = Path(tmp) / "base.jsonl"
            p_cand = Path(tmp) / "cand.json"
            p_base.write_text("\n".join(json.dumps(v) for v in base.values()) + "\n", encoding="utf-8")
            p_cand.write_text(json.dumps({"predictions": list(cand.values())}), encoding="utf-8")

            loaded_b = scorer.load_predictions(p_base)
            loaded_c = scorer.load_predictions(p_cand)
            cmp_dev = scorer.compare_runs(DATASET_ROOT, loaded_b, loaded_c, split="dev")
            self.assertEqual(cmp_dev["n"], 20)
            self.assertEqual(cmp_dev["mcnemar"]["gained_count"], 5)
            self.assertEqual(cmp_dev["mcnemar"]["regressed_count"], 0)
            self.assertAlmostEqual(cmp_dev["deltas"]["strict_resolve_rate"], 0.25, places=4)
            self.assertLess(cmp_dev["mcnemar"]["p_value_two_sided"], 0.07)

    def test_repo_and_pr_normalization_accepts_bang_and_short_names(self) -> None:
        parsed = scorer.parse_predicted_fixes([
            "ops-transformer!9069",
            "https://github.com/kvcache-ai/Mooncake/pull/1624",
            {"repo": "vllm", "pr": "43447"},
            "#24239",
        ])
        self.assertEqual(
            parsed,
            {
                ("cann/ops-transformer", 9069),
                ("kvcache-ai/mooncake", 1624),
                ("vllm-project/vllm", 43447),
                ("vllm-project/vllm-ascend", 24239),
            },
        )


if __name__ == "__main__":
    unittest.main()
