import argparse
import csv
import inspect
import pathlib
import sys
import time

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
for p in (
    REPO_ROOT,
    REPO_ROOT / "strategies" / "01_rule_based",
    REPO_ROOT / "strategies" / "02_ml_classification",
    REPO_ROOT / "strategies" / "03_dense_embeddings",
    REPO_ROOT / "strategies" / "04_local_llm",
    REPO_ROOT / "strategies" / "05_hybrid_cascade",
):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from shared.scanner import scan_directory


def scan_persona(persona_dir: pathlib.Path):
    params = inspect.signature(scan_directory).parameters
    kwargs = {}
    for key in ("ocr_enabled", "use_ocr", "enable_ocr"):
        if key in params:
            kwargs[key] = True
            break
    for key in ("deduplicate", "dedup"):
        if key in params:
            kwargs[key] = False
            break
    return scan_directory(persona_dir, **kwargs)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--strategy", choices=["01", "02", "02c", "03", "03b", "03c", "03d", "04a", "04a_v2", "04b", "04c", "04d", "05", "05_vision"], required=True)
    ap.add_argument("--test-root", default="datasets/test_set_v1")
    ap.add_argument("--out-csv", default=None)
    args = ap.parse_args()

    test_root = REPO_ROOT / args.test_root
    files_dir = test_root / "files"
    out_csv = REPO_ROOT / (args.out_csv or f"experiments/results/strategy{args.strategy}_test_set_v1_predictions.csv")
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    if args.strategy == "05":
        from cascade_classifier import HybridCascadeClassifier
        clf = HybridCascadeClassifier(escalate_conf_threshold=0.62, escalate_semantic_cats=True, use_vision_for_sparse_images=False)
    elif args.strategy == "05_vision":
        from cascade_classifier import HybridCascadeClassifier
        clf = HybridCascadeClassifier(escalate_conf_threshold=0.62, escalate_semantic_cats=True, use_vision_for_sparse_images=True)
    elif args.strategy == "04a_v2":
        from improved_llm_classifier import ImprovedLocalLLMClassifier
        clf = ImprovedLocalLLMClassifier(reuse_04a_conf=0.88)
    elif args.strategy == "04a":
        from llm_classifier import LocalLLMClassifier
        clf = LocalLLMClassifier(backend="ollama", model_name="qwen3.5:4b-8k", tag="04a_ollama_qwen35_4b")
    elif args.strategy == "04b":
        from llm_classifier import LocalLLMClassifier
        clf = LocalLLMClassifier(backend="ollama", model_name="llama3.2:latest", tag="04b_ollama_llama32_3b")
    elif args.strategy == "04c":
        from llm_classifier import LocalLLMClassifier
        clf = LocalLLMClassifier(backend="lmstudio", model_name="local-model", tag="04c_lmstudio")
    elif args.strategy == "04d":
        from llm_classifier import LocalLLMClassifier
        clf = LocalLLMClassifier(backend="groq", model_name="openai/gpt-oss-120b", tag="04d_groq_openai_gpt_oss_120b")
    elif args.strategy == "03d":
        from hybrid_dense_sparse_v3 import SubProtoKNNHybridClassifier
        model_path = REPO_ROOT / "strategies/03_dense_embeddings/artifacts/hybrid_dense_sparse_v3_14cat.joblib"
        clf = SubProtoKNNHybridClassifier(artifact_path=model_path)
    elif args.strategy == "03c":
        from hybrid_dense_sparse_v2 import DenseSparseHybridV2Classifier
        model_path = REPO_ROOT / "strategies/03_dense_embeddings/artifacts/hybrid_dense_sparse_v2_14cat.joblib"
        clf = DenseSparseHybridV2Classifier(artifact_path=model_path)
    elif args.strategy == "03b":
        from hybrid_dense_sparse import DenseSparseHybridClassifier
        model_path = REPO_ROOT / "strategies/03_dense_embeddings/artifacts/hybrid_dense_sparse_14cat.joblib"
        clf = DenseSparseHybridClassifier(artifact_path=model_path)
    elif args.strategy == "03":
        from embedding_classifier import DenseEmbeddingClassifier
        model_path = REPO_ROOT / "strategies/03_dense_embeddings/artifacts/dense_embedding_14cat.joblib"
        clf = DenseEmbeddingClassifier(artifact_path=model_path)
    elif args.strategy == "02c":
        import __main__
        from ml_classifier_v2 import PurposeFieldExtractor, PurposeFirstMLClassifier
        __main__.PurposeFieldExtractor = PurposeFieldExtractor
        model_path = REPO_ROOT / "strategies/02_ml_classification/artifacts/ml_classifier_14cat_v2.joblib"
        clf = PurposeFirstMLClassifier.load(model_path)
    elif args.strategy == "02":
        from ml_classifier import TraditionalMLClassifier
        model_path = REPO_ROOT / "strategies/02_ml_classification/artifacts/best_ml_classifier.joblib"
        clf = TraditionalMLClassifier.load(model_path)
    else:
        from dynamic_classifier import DynamicRuleClassifier
        seed_path = REPO_ROOT / "strategies/01_rule_based/seed_rules.yaml"
        runtime_path = REPO_ROOT / "strategies/01_rule_based/runtime_rules.yaml"
        clf = DynamicRuleClassifier(seed_rules_path=seed_path, runtime_rules_path=runtime_path)

    rows = []
    t0 = time.perf_counter()
    for persona_dir in sorted(files_dir.iterdir()):
        if not persona_dir.is_dir():
            continue
        records = scan_persona(persona_dir)
        results = clf.classify_batch(records)
        for rec, res in zip(records, results):
            rel = pathlib.Path(rec.path).relative_to(test_root).as_posix()
            rows.append({
                "relative_path": rel,
                "predicted_category": res.category,
                "needs_review": str(res.needs_review).lower(),
            })

    elapsed = time.perf_counter() - t0
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["relative_path", "predicted_category", "needs_review"])
        writer.writeheader()
        writer.writerows(rows)

    print(f"[Strategy {args.strategy}] Predicted {len(rows)} files across 12 personas in {elapsed:.2f}s -> {out_csv}")


if __name__ == "__main__":
    main()
