from __future__ import annotations

import csv
import sys
from collections import defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
for p in (REPO_ROOT, REPO_ROOT / "strategies" / "05_hybrid_cascade"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from shared.scanner import scan_directory
from cascade_classifier import HybridCascadeClassifier, predict_taxonomy_subcategory


def main() -> None:
    test_root = REPO_ROOT / "datasets" / "test_set_v1"
    gt_path = test_root / "ground_truth.csv"
    pred_csv = REPO_ROOT / "experiments" / "results" / "strategy05_vision_test_set_v1_predictions.csv"

    gt_rows = {}
    with open(gt_path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if not r.get("duplicate_of"):
                gt_rows[r["relative_path"]] = r

    pred_rows = {}
    with open(pred_csv, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            pred_rows[r["relative_path"]] = r

    # Scan each persona subdirectory inside datasets/test_set_v1/files
    files_root = test_root / "files"
    by_resolved_path = {}
    for pdir in sorted(files_root.iterdir()):
        if pdir.is_dir():
            for rec in scan_directory(pdir):
                by_resolved_path[Path(rec.path).resolve()] = rec

    # 1. Score taxonomy subcategories
    sub_total = 0
    sub_strict_hits = 0
    sub_cond_total = 0
    sub_cond_hits = 0
    records_by_rel = {}

    for rel, gt in gt_rows.items():
        fp = (test_root / rel).resolve()
        rec = by_resolved_path[fp]
        records_by_rel[rel] = rec

        pred_cat = pred_rows[rel]["predicted_category"]
        raw_tags = pred_rows[rel].get("tags", "")
        pred_sub = ""
        for sep in ("|", ";", ","):
            for tok in raw_tags.split(sep):
                tok = tok.strip()
                if tok.startswith("subcategory:"):
                    pred_sub = tok.split(":", 1)[1]
                    break
            if pred_sub:
                break
        if not pred_sub:
            pred_sub = predict_taxonomy_subcategory(pred_cat, rec)

        sub_total += 1
        if pred_sub == gt["subcategory"]:
            sub_strict_hits += 1
        if pred_cat == gt["category"]:
            sub_cond_total += 1
            if pred_sub == gt["subcategory"]:
                sub_cond_hits += 1

    print("\n=== Taxonomy Subcategory Evaluation (Strategy 05-Vision, n=590) ===")
    print(f"End-to-End Subcategory Strict Accuracy (Category + Subcategory exact): {sub_strict_hits}/{sub_total} ({100.0 * sub_strict_hits / max(1, sub_total):.1f}%)")
    print(f"Conditional Subcategory Accuracy (given top-level Category correct):    {sub_cond_hits}/{sub_cond_total} ({100.0 * sub_cond_hits / max(1, sub_cond_total):.1f}%)")

    # 2. Per-persona online correction learning benchmark (correct up to 4 errors per persona, measure lift on rest, reset between personas)
    tmp_store = REPO_ROOT / "strategies" / "05_hybrid_cascade" / "artifacts" / "_tmp_persona_corr.joblib"
    clf = HybridCascadeClassifier(
        escalate_conf_threshold=0.62,
        escalate_semantic_cats=True,
        use_vision_for_sparse_images=True,
        correction_store_path=tmp_store,
    )

    by_persona = defaultdict(list)
    for rel, gt in gt_rows.items():
        by_persona[gt["persona_id"]].append((records_by_rel[rel], gt))

    base_correct_all = 0
    after_correct_all = 0
    eval_total_all = 0
    total_corrections_applied = 0

    print("\n=== Per-Persona Online Correction Learning (Reset Between Personas) ===")
    for pid in sorted(by_persona.keys()):
        clf.correction_mem.reset()
        items = by_persona[pid]
        recs = [x[0] for x in items]
        gts = [x[1] for x in items]

        baseline_preds = clf.classify_batch(recs)
        wrong_indices = [i for i, (p, g) in enumerate(zip(baseline_preds, gts)) if p.category != g["category"]]
        corr_indices = set(wrong_indices[:4])

        for idx in corr_indices:
            vec = clf.fast_clf._embed_record(recs[idx])
            clf.correction_mem.record_correction(
                recs[idx],
                vec,
                corrected_category=gts[idx]["category"],
                corrected_subcategory=gts[idx]["subcategory"],
            )

        held_out = [i for i in range(len(recs)) if i not in corr_indices]
        held_out_recs = [recs[i] for i in held_out]
        held_out_gts = [gts[i] for i in held_out]
        adapted_preds = clf.classify_batch(held_out_recs)

        b_hits = sum(1 for i in held_out if baseline_preds[i].category == gts[i]["category"])
        a_hits = sum(1 for p, g in zip(adapted_preds, held_out_gts) if p.category == g["category"])

        base_correct_all += b_hits
        after_correct_all += a_hits
        eval_total_all += len(held_out)
        total_corrections_applied += len(corr_indices)

        print(
            f"  {pid}: corrected {len(corr_indices)} files -> held-out ({len(held_out)} files) "
            f"before {b_hits}/{len(held_out)} ({100.0 * b_hits / len(held_out):.1f}%) | "
            f"after {a_hits}/{len(held_out)} ({100.0 * a_hits / len(held_out):.1f}%) "
            f"[delta: {a_hits - b_hits:+d}]"
        )

    clf.correction_mem.reset()
    print(
        f"\nOVERALL Held-Out Across 12 Personas (n={eval_total_all}, total corrections={total_corrections_applied}): "
        f"Before={100.0 * base_correct_all / eval_total_all:.2f}% -> "
        f"After={100.0 * after_correct_all / eval_total_all:.2f}% "
        f"(+{100.0 * (after_correct_all - base_correct_all) / eval_total_all:.2f}% lift, zero retraining)"
    )


if __name__ == "__main__":
    main()
