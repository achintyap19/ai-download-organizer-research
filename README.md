# AI-Driven Downloads Folder Organizer — Comparative Strategy Benchmark

An empirical systems and machine learning research project evaluating **five architectural paradigms** for automated, safe, and content-aware organization of unstructured local `Downloads` directories.

---

## Quick Start: Run the Offline Web App (Windows)

The production organizer implements **Strategy 05-Vision** (`03D` `multilingual-e5-small` + `04A` local Ollama `qwen3.5:4b` + Vision VLM + 70-subcategory taxonomy + online `UserCorrectionMemory`).

1. **Prerequisites:** Install Python 3.11+ and [Ollama](https://ollama.com/), then pull the local model once:
   ```powershell
   ollama pull qwen3.5:4b
   ```
2. **First-Time Environment & Offline Model Cache (One-Time):**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\pip.exe install -r requirements.txt
   .\.venv\Scripts\python.exe -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('intfloat/multilingual-e5-small')"
   ```
3. **One-Click Launch (100% Offline):** Double-click **`launch_organizer.bat`** (or run `.\.venv\Scripts\python.exe -m app.web_ui`) to enforce `HF_HUB_OFFLINE=1` and open **`http://127.0.0.1:8501`**.
4. **Preview, Review & Move:**
   - Enter any local folder path and click **Scan & Preview** (supports live MB/GB progress tracking and a `<1s` **Fast Mode** that skips LLM escalation).
   - Low-confidence files are held in the **Uncertain / Review Queue**; reassigning any category updates `UserCorrectionMemory` immediately.
   - Click **Confirm & Move Ready Files** to organize into `Organized/<Category>/<Subcategory>/`, or **Undo Last Move** to revert the last batch cleanly.
5. **CLI Usage:**
   ```powershell
   .\.venv\Scripts\python.exe -m app.cli scan "C:\Users\<username>\Downloads"
   ```
---

## Research Objective
Compare deterministic, statistical, semantic, and generative classification pipelines on a **locked, non-templated real-world ground-truth corpus** (`N = 96` unique files deduplicated by SHA-256: `n = 85` blind test files across 7 core domains + `n = 11` disjoint files for $k=2$ few-shot adaptation) across **Overall Accuracy**, **Auto-Move Accuracy**, **Manual Review Queue %**, **Unflagged Wrong Moves**, **Macro F1**, and **Latency**.

| Strategy | Paradigm | Status | Local Real (`n=85`, 7-Cat) | External `test_set_v1` (`n=590`) | Auto-Move Acc (`test_set_v1`) | Unflagged Wrong (`test_set_v1`) | Macro F1 (`test_set_v1`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **01. Rule-Based Engine** (`96366b3`) | Two-Tier YAML Rules + Native Parsers + `RapidOCR` | **Completed** | `76.47%` *(Cfg B)* / `75.29%` *(Cfg C)* | **`60.0%`** *(`--legacy` 7-cat)* | `50.8%` (`321` moved) | `158` (`26.8%`) | `50.1%` *(8 buckets)* |
| **02A. Traditional ML (Baseline)** | Multi-Modal TF-IDF + LSA + Stats *(Synthetic Train)* | **Completed** | `60.00%` *(Cfg C)* | - | ? | - | ? |
| **02B. Traditional ML (7-Cat)** | Multi-Modal TF-IDF + LSA + Stats *(Real Train, Rigor-Audited)* | **Completed** | **`90.59%`** *(CV-Locked)* | **`58.1%`** *(`--legacy` 7-cat)* | `44.0%` (`291` moved) | `163` (`27.6%`) | `46.3%` *(8 buckets)* |
| **02C. Purpose-First ML (14-Cat)** (`586dcc7`) | 7-Branch Multi-Modal TF-IDF + Purpose-Gated Ext + Soft-Voting | **Completed** | - *(14-cat native)* | **`66.3%` Strict / `81.2%` Lenient** | **`86.7%`** (`496` moved) | **`66` (`11.2%`)** | **`67.5%`** *(14 cats)* |
| **03. Dense Embeddings** (`a208217`) | `multilingual-e5-small` (384-D) + Taxonomy Prototypes | **Completed** | - *(14-cat native)* | `60.3%` Strict / `74.9%` Lenient | **`91.2%`** (`330` moved) | **`29` (`4.9%`)** | `61.7%` *(14 cats)* |
| **03B. Hybrid Dense-Sparse** (`b88d6ae`) | Head-Tail `multilingual-e5-small` + Purpose-Gated TF-IDF | **Completed** | - *(14-cat native)* | `63.1%` Strict / `77.8%` Lenient | `82.8%` (`513` moved) | `88` (`14.9%`) | `65.0%` *(14 cats)* |
| **03C. Multi-View BGE-M3 Hybrid** (`486b86c`) | Multi-Window `BAAI/bge-m3` + Purpose-Gated TF-IDF + Guardrails | **Completed** | - *(14-cat native)* | `63.2%` Strict / `78.3%` Lenient | `86.2%` (`506` moved) | `70` (`11.9%`) | `64.7%` *(14 cats)* |
| **03D. SubProto + Cosine k-NN Hybrid** (`05d8c5f`) | `multilingual-e5-small` Embeddings + Cosine $k$-NN + Subcategory NL Prototypes + Purpose-Gated TF-IDF | **Completed** | - *(14-cat native)* | **`66.6%` Strict** / `80.2%` Lenient | **`89.3%`** (`469` moved) | **`50` (`8.5%`)** | **`68.1%`** *(14 cats)* |
| **04B. Local SLM (3B)** (`78032e1`) | `Ollama llama3.2:latest` (3B, Zero-Shot JSON Schema) | **Completed** | - *(14-cat native)* | `66.9%` Strict / `80.7%` Lenient | `83.3%` (`556` moved) | `93` (`15.8%`) | `65.4%` *(14 cats)* |
| **04A-v2. Local SLM (Few-Shot)** (`b59d120`) | `Ollama qwen3.5:4b-8k` (Long Few-Shot + Img Guardrail) | **Completed** | - *(14-cat native)* | `80.2%` Strict / `90.3%` Lenient | **`93.7%`** (`555` moved) | **`35` (`5.9%`)** | `81.2%` *(14 cats)* |
| **04A. Local SLM (4B)** (`78032e1`) | `Ollama qwen3.5:4b-8k` (Zero-Shot Constrained JSON) | **Completed** | - *(14-cat native)* | **`83.7%` Strict / `90.8%` Lenient** | **`93.3%`** (`536` moved) | **`36` (`6.1%`)** | **`84.6%`** *(14 cats)* |
| **05. Hybrid Cascade (Text)** | Batched `03D` (`e5-small`) -> `04A` (`qwen3.5:4b`) Escalation | **Completed** | - *(14-cat native)* | `83.4%` Strict / `92.4%` Lenient | `94.2%` (`552` moved) | `32` (`5.4%`) | `84.4%` *(14 cats)* |
| **05-Vision. Multi-Modal Cascade** | `03D` + `04A` + `qwen3.5:4b` Vision VLM + Subfolders + Correction Mem | **Completed** | - *(14-cat native)* | **`83.7%` Strict / `92.7%` Lenient** | **`94.6%`** (`552` moved) | **`30` (`5.1%`)** | **`84.5%`** *(14 cats)* |

---

## Strategy 01 & 02 Highlights (`real_wild_ground_truth.csv`, `N = 96` Unique Real-World Files)

### 1. Stage 1 Real-World Blind Ablation & Operational Safety (`n = 85` Unique Files, 7 Categories)
- **Strategy 01 (Rule-Based Engine, `seed_rules.yaml`):**
  - **Config A (Metadata & Filename Regex Only):** `75.29%` Overall (`64/85`) | `100.00%` Auto-Move (`35/35`) | `58.82%` Review | `0` Unflagged Wrong | `79.64%` Macro F1
  - **Config B (+ Native Parsing):** **`76.47%`** Overall (`65/85`) | **`92.73%`** Auto-Move (`51/55`) | `35.29%` Review | `4` Unflagged Wrong | **`80.79%`** Macro F1
  - **Config C (+ Conditional `RapidOCR`):** `75.29%` Overall (`64/85`) | `91.23%` Auto-Move (`52/57`) | **`32.94%`** Review | `5` Unflagged Wrong | `79.64%` Macro F1
- **Strategy 02B (Multi-Modal TF-IDF + LSA + Structural Stats, `CalibratedLinearSVC` trained on `n = 149` SHA-256-disjoint real files):**
  - **Config A (Metadata-Only):** `62.35%` Overall (`53/85`) | `88.89%` Auto-Move (`40/45`) | `47.06%` Review | `5` Unflagged Wrong | `72.21%` Macro F1
  - **Config B (+ Native Parsing):** `83.53%` Overall (`71/85`) | **`96.72%`** Auto-Move (`59/61`) | `28.24%` Review | **`2` (`2.35%`)** Unflagged Wrong | `84.93%` Macro F1
  - **Config C (+ Conditional `RapidOCR`, Raw Stems):** `87.06%` Overall (`74/85`) | **`95.31%`** Auto-Move (`61/64`) | `24.71%` Review | **`3` (`3.53%`)** Unflagged Wrong | `86.90%` Macro F1
  - **Config C (+ Artifact-Scrubbed Stems & Zero-Peeking 5-Fold CV Cutoffs):** **`90.59%`** Overall (`77/85`) | **`93.75%`** Auto-Move (`75/80`) | **`5.88%`** Review | `5` Unflagged Wrong | **`89.35%`** Macro F1
- **Methodological Rigor & Generalization Audit (`experiments/audit_strategy02_rigor.py`):**
  - **Filename vs. Body Ablation:** Scrubbing repository artifact tokens (`sample`, `altacv`, `template`) eliminated spurious filename shortcuts (fixing both `"sample"` utility bills misclassified as CVs) and raised blind accuracy from `87.06%` -> **`90.59%`**. Removing filename features entirely still yielded **`88.24%`** (`95.24%` Auto-Move), confirming strong reliance on extracted document text.
  - **Leave-One-Source-Out (LOSO) Generalization:** Holding out entire source domains (`downloads_untouched` -> `65.38%`, `github.com` -> `32.43%`, `irs.gov` / `arxiv.org` / `pypi.org` -> `0.00%`) demonstrated that bag-of-words TF-IDF struggles when unseen domains introduce novel vocabulary—directly motivating **Strategy 03 (Pretrained Dense Sentence Embeddings)**.

### 2. Stage 2 Disjoint Few-Shot Adaptation (`k = 2` Support -> `m = 7` Unseen Queries) & Non-Regression Audit
- **Strategy 01 (Runtime Regex Induction):** Improved unseen domain accuracy (`Travel_Bookings`, `Medical_Health`) from `0.00%` -> **`42.86%`**, but caused **5 regressions** on the 85-file blind test (`75.29%` -> `74.12%`, `-1.17%` delta; unflagged wrong moves `5` -> `10`) due to over-generalized token matching on IRS tax forms.
- **Strategy 02B (Calibrated Linear Retraining):** Improved unseen domain accuracy from `0.00%` -> **`28.57%`** with **`100.00%` routed safely to manual review** (`0` silent misroutes), and preserved baseline accuracy with **zero regressions** on the 85-file blind test (`0` unflagged wrong moves).

---

## 12-Persona External Blind Benchmark (`datasets/test_set_v1`, `n = 590` Unique Files, 14-Category Taxonomy)
Evaluated strictly as a black-box benchmark (zero test-set inspection; all training sets verified SHA-256-disjoint):

| Model | Scoring Mode | Strict Acc | Lenient Acc (95% CI) | Auto-Move Acc | Review Queue | Unflagged Wrong | Macro F1 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Strategy 01** (`DynamicRuleClassifier`, `96366b3`) | `--legacy` (7-cat) | `60.0%` | `60.0%` (`56.0-63.9%`) | `50.8%` (`321`) | `45.6%` | `158` (`26.8%`) | `50.1%` *(8 buckets)* |
| **Strategy 02B** (`best_ml_classifier.joblib`) | `--legacy` (7-cat) | `58.1%` | `58.1%` (`54.1-62.1%`) | `44.0%` (`291`) | `50.7%` | `163` (`27.6%`) | `46.3%` *(8 buckets)* |
| **Strategy 02C** (`ml_classifier_14cat_v2.joblib`, `586dcc7`) | **Native 14-cat** | **`66.3%`** | **`81.2%`** (`77.8-84.1%`) | `86.7%` (`496`) | `15.9%` | `66` (`11.2%`) | **`67.5%`** *(14 cats)* |
| **Strategy 03** (`dense_embedding_14cat.joblib`, `a208217`) | **Native 14-cat** | `60.3%` | `74.9%` (`71.3-78.2%`) | **`91.2%`** (`330`) | `44.1%` | **`29` (`4.9%`)** | `61.7%` *(14 cats)* |
| **Strategy 03B** (`hybrid_dense_sparse_14cat.joblib`, `b88d6ae`) | **Native 14-cat** | `63.1%` | `77.8%` (`74.3-81.0%`) | `82.8%` (`513`) | `13.1%` | `88` (`14.9%`) | `65.0%` *(14 cats)* |
| **Strategy 03C** (`bge_m3_multiview_14cat.joblib`, `486b86c`) | **Native 14-cat** | `63.2%` | `78.3%` (`74.8-81.4%`) | `86.2%` (`506`) | `14.2%` | `70` (`11.9%`) | `64.7%` *(14 cats)* |
| **Strategy 03D** (`e5_subproto_knn_14cat.joblib`, `05d8c5f`) | **Native 14-cat** | `66.6%` | `80.2%` (`76.8-83.2%`) | `89.3%` (`469`) | `20.5%` | `50` (`8.5%`) | `68.1%` *(14 cats)* |
| **Strategy 04B** (`Ollama llama3.2:latest`, 3B Zero-Shot) | **Native 14-cat** | `66.9%` | `80.7%` (`77.3-83.7%`) | `83.3%` (`556`) | **`5.8%`** | `93` (`15.8%`) | `65.4%` *(14 cats)* |
| **Strategy 04A-v2** (`Ollama qwen3.5:4b-8k`, Few-Shot + Img Guard) | **Native 14-cat** | `80.2%` | `90.3%` (`87.7-92.5%`) | **`93.7%`** (`555`) | `5.9%` | **`35` (`5.9%`)** | `81.2%` *(14 cats)* |
| **Strategy 04A** (`Ollama qwen3.5:4b-8k`, Zero-Shot) | **Native 14-cat** | **`83.7%`** | `90.8%` (`88.2-92.9%`) | `93.3%` (`536`) | `9.2%` | `36` (`6.1%`) | **`84.6%`** *(14 cats)* |
| **Strategy 05** (`03D -> 04A` Batched Cascade, `t=0.62`) | **Native 14-cat** | `83.4%` | `92.4%` (`89.9-94.3%`) | `94.2%` (`552`) | **`6.4%`** | `32` (`5.4%`) | `84.4%` *(14 cats)* |
| **Strategy 05-Vision** (`03D -> 04A + Vision VLM + Subfolders`) | **Native 14-cat** | **`83.7%`** | **`92.7%`** (`90.3-94.5%`) | **`94.6%`** (`552`) | **`6.4%`** | **`30` (`5.1%`)** | `84.5%` *(14 cats)* |

See [`docs/01_rule_based_analysis.md`](docs/01_rule_based_analysis.md), [`docs/02c_purpose_first_ml_analysis.md`](docs/02c_purpose_first_ml_analysis.md), [`docs/03_dense_embeddings_analysis.md`](docs/03_dense_embeddings_analysis.md), [`docs/04_local_llm_analysis.md`](docs/04_local_llm_analysis.md), and [`docs/05_hybrid_cascade_analysis.md`](docs/05_hybrid_cascade_analysis.md) for the full group, source, flag, and error breakdowns across Strategies 01–05.

---

## Key Architectural Highlights
- **3-Tier Lazy Extraction Cascade (`shared/scanner.py`):** Skips pure binaries/media (`0 ms`), parses native digital documents via `PyMuPDF`, `python-docx`, `openpyxl`, and `python-pptx`, and triggers `RapidOCR` *only* on scanned PDFs (`< 30` selectable chars) or document-hinted images.
- **3-Stage Exact Deduplication:** Groups by byte size -> partial edge SHA-256 -> full SHA-256 (`100.00%` Precision/Recall on non-circular seeded duplicate audit) while preserving canonical filenames.
- **Transactional Rollback with Post-Move Edit Protection (`shared/executor.py`):** Logs `sha256_at_move` in SQLite (`operation_journal`) and verifies destination file integrity before reverting batches so post-move user edits are never overwritten.
- **Privacy-Preserving Evaluation:** Personal raw files (`datasets/sandbox_raw/`, `datasets/real_wild_downloads/`, `datasets/ml_train_real/`) and local SQLite journals are excluded via `.gitignore`; sanitized ground-truth labels and reproducible benchmark metrics are versioned in `datasets/` and `experiments/results/`.

---

## Repository Structure
```text
├── launch_organizer.bat                   # One-click Windows offline launcher (sets HF_HUB_OFFLINE=1 & opens UI)
├── cascade_classifier.py                  # Root export of Strategy 05-Vision hybrid cascade & 70 subcategories
├── app/
│   ├── organizer_engine.py                # Per-file scanner wrapper, mini-batch planner, move & undo engine
│   ├── web_ui.py                          # Offline dark-mode HTTP UI with live AJAX MB/GB progress bar
│   └── cli.py                             # Command-line scan/organize/undo entrypoint
├── docs/
│   ├── 01_rule_based_analysis.md          # Strategy 01 architectural review, operational safety & audit report
│   └── 02_ml_analysis.md                  # Strategy 02A vs 02B multi-modal ML & rigor audit analysis
├── shared/
│   ├── models.py                          # FileRecord, ClassificationResult & ActionItem contracts
│   ├── scanner.py                         # 3-tier extraction cascade, conditional RapidOCR & SHA-256 deduplicator
│   ├── base_classifier.py                 # Shared classifier interface across Strategies 01-05
│   ├── planner.py                         # Confidence-tiered dry-run preview & conflict triage
│   └── executor.py                        # Atomic filesystem executor & SHA-256-verified SQLite rollback
├── strategies/
│   ├── 01_rule_based/
│   │   ├── seed_rules.yaml                # Frozen priority-weighted domain rules & generic-extension guards
│   │   ├── runtime_rules.yaml             # Dynamically induced workspace rules
│   │   └── dynamic_classifier.py          # Two-tier scorer, tie-conflict detector & regex rule inducer
│   └── 02_ml_classification/
│       ├── ml_classifier.py               # 6-branch artifact-scrubbed TF-IDF + LSA + structural ML classifier
│       └── artifacts/
│           └── best_ml_classifier.joblib  # Serialized CalibratedLinearSVC pipeline
├── experiments/
│   ├── evaluate_real_wild_blind.py        # Locked 96-file Strategy 01 blind, safety & non-regression harness
│   ├── evaluate_strategy02_ml.py          # Strategy 02A vs 02B real-world benchmark harness
│   ├── audit_strategy02_rigor.py          # Filename ablation, Leave-One-Source-Out & CV cutoff audit
│   └── results/
│       ├── strategy01_real_wild_blind_results.json
│       ├── strategy02_ml_benchmark_results.json
│       └── strategy02_rigor_audit.json
└── tests/
    ├── test_fault_tolerance.py            # Corrupt PDF, encrypted PDF & out-of-taxonomy fallback tests
    └── test_executor_rollback.py          # Post-move edit & rename rollback safety tests
```

---

### Key Strategy 04 Findings
1. **Multilingual 4B SLM vs. English-Centric 3B SLM (`04A` vs. `04B`):** `qwen3.5:4b-8k` outperforms `llama3.2:3b` by **+16.8% strict accuracy** (`83.7%` vs. `66.9%`) and **+19.2 Macro-F1** (`84.6` vs. `65.4`), driven by stronger code-switched `hi/hinglish` (`70.0%` vs. `42.5%`) and `Home_Household` (`73.8` vs. `10.5` F1) understanding.
2. **Concise Zero-Shot Beats Long Few-Shot Prompts at 4B (`04A` vs. `04A-v2`):** Expanding the system prompt from ~320 to ~780 tokens diluted 4B attention on document body text (`83.7%` -> `80.2%` strict), whereas isolating the non-document screenshot OCR guardrail directly improved image lenient accuracy (`90.5%` -> `96.2%`) and `Data_Code` precision (`64.0%` -> `80.0%`).
3. **Top Real-World & Bilingual Performance (`04A`):** Reaches **96.1% strict / 98.7% lenient** on `real_download` (`98.6%` auto-move precision), **100.0%** on `real_photo`, and **82.8% strict / 89.7% lenient** on `mixed_language` files.
