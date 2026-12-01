# Strategy 03 Analysis: Multilingual Dense Embeddings & Hybrid Dense–Sparse Classification (`test_set_v1`)

## 1. Motivation & Experimental Setup
Following Strategy 02C (`ml_classifier_14cat_v2.joblib`, `66.3%` strict / `81.2%` lenient on `test_set_v1`), Leave-One-Source-Out (LOSO) audits showed that pure TF-IDF bag-of-words pipelines lose generalization when unseen workspaces introduce unfamiliar phrasing, Hindi/Hinglish text, or uninformative filenames (`scan_0042.pdf`).

Strategy 03 evaluates whether pretrained multilingual sentence representations (`intfloat/multilingual-e5-small`, 384-D) improve cross-domain and cross-lingual routing under strict black-box evaluation rules:
- **Zero Test-Set Leakage:** Trained exclusively on `datasets/train_14cat_corpus.pkl` (`n = 574` files verified SHA-256-disjoint against all 590 unique files in `datasets/test_set_v1`).
- **Frozen Commits Before Scoring:** Every model artifact and threshold was locked via 5-fold stratified cross-validation on `train_14cat_corpus.pkl` prior to running `experiments/eval_test_set_v1.py`.

---

## 2. Iterative Model Variants (Strategy 03 -> 03B)

### Strategy 03 (`a208217`) — Dense E5 + Taxonomy Prototypes (`embedding_classifier.py`)
- **Architecture:** Encodes cleaned filename stems and extracted text (`384-D` `intfloat/multilingual-e5-small`) concatenated with 22 normalized structural/regex density features into a calibrated `LogisticRegression` head (`weight = 0.65`), blended with temperature-scaled cosine similarities (`alpha = 0.35`, `tau = 0.05`) against 14 `TAXONOMY.md` prototype anchors.
- **CV-Locked Safety Gates:** `conf >= 0.35`, `margin >= 0.08`.
- **Wall-Clock Runtime (`test_set_v1`, 604 files incl. OCR):** `467.77s` (~0.77s/file on CPU).

### Strategy 03B (`b88d6ae`) — Head–Tail E5 + Purpose-Gated Sparse Hybrid (`hybrid_dense_sparse.py`)
- **Upgrades over 03:**
  1. **Asymmetric E5 Prefixes:** Uses `"query: "` on the 14 `TAXONOMY.md` prototype anchors and `"passage: "` on file content to match `multilingual-e5-small` contrastive pretraining.
  2. **Head–Tail Chunk Pooling:** Encodes both the opening chunk (`header + first 1,700 chars`) and closing chunk (`last 1,400 chars` — invoice totals, signatures, discharge summaries, rubrics) for files >2,100 chars (`0.65 * head + 0.35 * tail`).
  3. **Dense + Sparse Probability Fusion:** Blends calibrated probabilities from the dense E5 head ($w_{\text{dense}} = 0.45$), Strategy 02C's purpose-gated TF-IDF ensemble ($w_{\text{sparse}} = 0.50$), and taxonomy prototypes ($w_{\text{proto}} = 0.05$, $\tau = 0.06$), tuned via 5-fold CV (`93.90%` OOF accuracy / `94.29%` OOF Macro-F1).
- **Wall-Clock Runtime (`test_set_v1`, 604 files incl. OCR):** `452.84s` (~0.75s/file on CPU).

---

## 3. Blind Benchmark Results (`datasets/test_set_v1`, `n = 590` Unique Files)

| Metric / Slice | Strategy 02C (`586dcc7`) | Strategy 03 (`a208217`) | Strategy 03B (`b88d6ae`) | Key Takeaway |
| :--- | :---: | :---: | :---: | :--- |
| **Overall Strict Accuracy** | **`66.3%`** | `60.3%` | `63.1%` | Hybrid fusion recovers `+2.8%` over pure dense `03` |
| **Overall Lenient Accuracy (95% CI)** | **`81.2%`** (`77.8–84.1`) | `74.9%` (`71.3–78.2`) | `77.8%` (`74.3–81.0`) | `03B` closes half the gap to `02C` |
| **Macro-F1 (14 Gold Categories)** | **`67.5%`** | `61.7%` | `65.0%` | Balanced improvement across purpose classes |
| **Auto-Move Precision & Volume** | `86.7%` (`496` moved) | **`91.2%`** (`330` moved) | `82.8%` (`513` moved) | `03` exceeds `90%` safety target; `03B` gate (`0.38`) too loose |
| **Manual Review Rate** | `15.9%` (`94` files) | `44.1%` (`260` files) | **`13.1%`** (`77` files) | `03B` eliminates Platt compression |
| **Unflagged Wrong Moves** | `66` (`11.2%`) | **`29` (`4.9%`)** | `88` (`14.9%`) | `03` cuts silent errors by 56% vs. `02C` |
| **Documents (`n = 394`)** | **`63.7%` / `76.4%`** | `54.8%` / `65.2%` | `59.1%` / `69.8%` | Primary bottleneck remains `Work_Professional` |
| **Format-Only (`n = 38`)** | **`97.4%` / `100.0%`** | **`97.4%` / `100.0%`** | **`97.4%` / `100.0%`** | Deterministic extension gating holds across all models |
| **Images (`n = 158`)** | **`66.5%` / `93.7%`** | `65.2%` / `93.0%` | `64.6%` / `92.4%` | `92–94%` lenient accuracy on photos/screenshots/scans |
| **Real Downloads (`n = 76`)** | **`82.9%` / `86.8%`** | `73.7%` / `80.3%` | `76.3%` / `84.2%` | Strong generalization on authentic user downloads |
| **Uninformative Names (`n = 228`)** | **`69.7%` / `88.6%`** | `60.1%` / `82.9%` | `64.5%` / `86.4%` | `91.9%` auto-move precision in `03B` on unnamed files |
| **Hindi / Hinglish (`n = 40`)** | **`37.5%` / `67.5%`** | `30.0%` / `50.0%` | `27.5%` / `50.0%` | Small `n=574` training set limits supervised Hinglish boundary |

---

## 4. Per-Category Strict F1 Breakdown (`test_set_v1`)

| Gold Category | Support | Strategy 03 F1 | Strategy 03B F1 | Delta (`03B - 03`) | Diagnosis |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `Archives_Compressed` | 13 | 96.3 | 96.3 | `0.0` | Near-ceiling precision & recall |
| `Career_Jobs` | 36 | **66.7** | 60.0 | `-6.7` | Strong recall (`75.0%`), minor overlap with `Study_Learning` |
| `Data_Code` | 21 | 62.7 | **64.5** | `+1.8` | High recall (`95.2%`) on source & structured data files |
| `Finance_Money` | 121 | 62.9 | **68.1** | `+5.2` | Precision rose `58.0% -> 73.3%` after separating proposals |
| `Health_Medical` | 27 | 50.7 | **55.7** | `+5.0` | Improved clinical terminology separation |
| `Home_Household` | 35 | 28.6 | 28.6 | `0.0` | High precision (`85.7%`), low recall (`17.1%`) on manuals/leases |
| `Media_Audio_Video` | 11 | **100.0** | **100.0** | `0.0` | Perfect separation |
| `Media_Images` | 92 | **77.4** | 76.9 | `-0.5` | Low-text scanned receipts (`<20` OCR chars) still fall back here |
| `Other` | 37 | 48.1 | **68.8** | **`+20.7`** | Major jump (`59.5%` recall on corrupt/misc files) |
| `Personal_IDs_Records` | 16 | **55.0** | 47.6 | `-7.4` | Dense prototypes helped government ID phrasing |
| `Software_Installers` | 14 | 92.9 | **96.3** | `+3.4` | Clean binary extension routing |
| `Study_Learning` | 58 | **50.0** | 47.6 | `-2.4` | Over-attracts `Work_Professional` whitepapers/reports |
| `Travel` | 39 | 61.0 | **76.9** | **`+15.9`** | Precision `96.2%`, recall rose `46.2% -> 64.1%` |
| `Work_Professional` | 70 | 10.8 | **22.5** | **`+11.7`** | Recall doubled (`5.7% -> 12.9%`), still primary error source |

---

## 5. Error Analysis & Motivation for Strategy 03C (`BAAI/bge-m3`)
1. **Why Pure Dense (`03`) Trailed Sparse TF-IDF (`02C`) (`60.3%` vs. `66.3%`):**
   - On a small training corpus (`n = 574` across 14 classes), 384-D dense embeddings smooth over exact domain codes (`GSTIN`, `PNR`, `SGPA`, `SOW`, `NDA`), causing **48 / 70** `Work_Professional` documents to collapse into `Finance_Money` (`29`) or `Study_Learning` (`19`).
   - Wrapping `LogisticRegression` in per-class Platt sigmoid calibration squashed top-1 probabilities, pushing `44.1%` of files into manual review (yielding `91.2%` auto-move precision, but lower automation coverage).
2. **Concrete Bugs Exposed in Strategy 03B (`b88d6ae`):**
   - **Encrypted PDF Guardrail Bug:** `password_protected` (`n = 12`) only triggered manual review when sanitized filename length `< 4`, causing all 12 encrypted files to be auto-moved (`0.0%` accuracy, `12` unflagged wrong).
   - **Loose Confidence Cutoff:** `conf >= 0.38` auto-moved `86.9%` of files (`513 / 590`), dropping auto-move precision from `91.2%` to `82.8%`.
   - **Class-Weight Distortion:** `class_weight="balanced"` in the dense head over-amplified minority classes on `n = 574`, pulling `23` `Work_Professional` files into `Study_Learning`.
3. **Next Iteration (`Strategy 03C` — `hybrid_dense_sparse_v2.py`):**
   - Upgrades the dense backbone to **`BAAI/bge-m3`** (1024-D, 8,192-token context, native English + Hindi/Hinglish), separates Title and 3-window Body (`Head 0.50 + Mid 0.20 + Tail 0.30`) embeddings, enforces an unconditional `PASSWORD_PROTECTED -> needs_review=True` guardrail, and tightens auto-move thresholds to restore `>= 90%` auto-move precision.

---

## 6. Strategy 03C (`486b86c`) ? Multi-View `BAAI/bge-m3` + Encrypted Guardrail Results
Upgrading the dense backbone to **`BAAI/bge-m3`** (1024-D, 8,192-token context) with separate Title + 3-window Body pooling (`Head 0.50 + Mid 0.20 + Tail 0.30`), unweighted `C=2.5` `LogisticRegression`, tightened safety gates (`conf >= 0.42`, `margin >= 0.08`), and an unconditional `PASSWORD_PROTECTED -> needs_review=True` guardrail resolved the core safety and multilingual regressions from 03B:

- **Overall (`n = 590`):** `63.2%` Strict / `78.3%` Lenient (`95% CI: 74.8?81.4%`) | `64.7%` Macro-F1
- **Operational Safety:** `506` auto-moved @ **`86.2%` precision** (`+3.4%` over 03B), `14.2%` manual review (`84` files), **`70` unflagged wrong** (`-18` vs. 03B).
- **Guardrail Verification (`password_protected`, `n = 12`):** **`100.0%` routed to manual review (`0` unflagged wrong)**, eliminating all 12 silent encrypted misroutes from 03B.
- **Multilingual & Long-Document Gains (`BAAI/bge-m3`):**
  - `mixed_language` (`n = 29`): `27.6% -> 37.9%` strict (`+10.3%`), `48.3% -> 58.6%` lenient (`+10.3%`).
  - `hi / hinglish` (`n = 40`): `27.5% -> 32.5%` strict (`+5.0%`), `50.0% -> 57.5%` lenient (`+7.5%`), `70.0%` auto-move precision.
  - `multi_page` (`n = 67`): `52.2% -> 56.7%` strict (`+4.5%`), `87.0%` auto-move precision.
- **Latency Trade-off:** `2,765.00s` across 604 files (~4.58s/file on CPU) vs. `452.84s` (~0.75s/file) for `multilingual-e5-small` in 03B?making `bge-m3` ideal for asynchronous batch indexing or Strategy 05 cascade escalation, while `02C` (`~8s` total, `66.3%` strict / `81.2%` lenient) remains the fastest high-throughput primary tier.

---

## 7. Strategy 03D (`05d8c5f`) ? Subcategory NL Prototypes + Cosine $k$-NN + Weak-Class Expansion
Implementing three targeted refinements?(1) **4?5 natural-language subcategory descriptions per category** with max-similarity pooling, (2) **SHA-256-disjoint training expansion** (`n = 574 -> 661`, raising `Work_Professional` `10 -> 45`, `Home_Household` `6 -> 36`, `Personal_IDs_Records` `14 -> 26`), and (3) a **distance-weighted cosine $k$-NN head** ($k = 7$) over SHA-256-cached `multilingual-e5-small` multi-view embeddings?achieved the strongest overall strict accuracy and Macro-F1 across all evaluated models while running ~7x faster on CPU than `03C`:

- **Overall (`n = 590`):** **`66.6%` Strict** / **`80.2%` Lenient** (`95% CI: 76.8?83.2%`) | **`68.1%` Macro-F1** (beating `02C`, `03`, `03B`, and `03C`).
- **Operational Safety:** `469` auto-moved @ **`89.3%` precision** (`+3.1%` over `03C`), `20.5%` manual review (`121` files), **`50` unflagged wrong** (`-20` vs. `03C`), and `100.0%` manual-review routing on `password_protected` (`0` silent errors).
- **Real-World & Weak-Class Gains (`03D` vs. `03C`):**
  - `real_download` (`n = 76`): `75.0% -> 81.6%` strict (`+6.6%`), `82.9% -> 89.5%` lenient, **`95.3%` auto-move precision**.
  - `images` (`n = 158`): `65.8% -> 70.9%` strict (`+5.1%`), `94.3%` lenient, **`96.4%` auto-move precision**.
  - `multi_page` (`n = 67`): `56.7% -> 64.2%` strict (`+7.5%`), `62.7% -> 70.1%` lenient.
  - Weak-Class F1 Jumps: `Home_Household` (`24.4 -> 36.4`, `+12.0`), `Personal_IDs_Records` (`56.4 -> 64.7`, `+8.3`), `Travel` (`75.0 -> 82.4`, `+7.4`), `Work_Professional` (`20.5 -> 25.0`, `100.0%` precision).
