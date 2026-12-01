# Strategy 04 Analysis: Local Small Language Models (SLMs) with Constrained JSON Schema

## 1. Objective & Architectural Motivation
Strategies `01` through `03D` demonstrated a clear ceiling on the 14-category blind benchmark (`datasets/test_set_v1`, `n = 590` unique files):
- **Strategy 01 (Rule-Based):** `60.0%` (`--legacy` 7-cat) — brittle regex matching and high unflagged error rate (`26.8%`).
- **Strategy 02C (Purpose-First Multi-Modal TF-IDF):** `66.3%` strict / `81.2%` lenient (`67.5%` Macro-F1) — strong lexical precision, but relies on bag-of-words n-grams.
- **Strategy 03D (`multilingual-e5-small` + Cosine $k$-NN + Subcategory Prototypes):** `66.6%` strict / `80.2%` lenient (`68.1%` Macro-F1, `89.3%` auto-move precision) — struggles on fine-grained pragmatic boundaries (`Work_Professional` `14.3%` recall, `Home_Household` `22.9%` recall) and code-switched Hindi/Hinglish text (`32.5%` strict).

**Strategy 04** evaluates whether locally hosted, quantized Small Language Models (3B–4B parameters) running offline via **Ollama** with a constrained 4-key JSON schema (`category`, `confidence`, `secondary_category`, `needs_review`) and SHA-256 disk caching can bridge this semantic reasoning gap without external cloud APIs.

---

## 2. Pipeline Design (`strategies/04_local_llm/`)
1. **Deterministic Fast-Path (`_short_circuit`):** Bypasses LLM inference (`0 ms`) for pure binary installers (`Software_Installers`), compressed bundles (`Archives_Compressed`), audio/video streams (`Media_Audio_Video`), image files without OCR text (`Media_Images`), and empty/corrupted/encrypted guardrails (`needs_review=True`).
2. **Constrained 4-Key JSON Schema (`llm_classifier.py`):** Instructs the local SLM to emit compact structured JSON (`category`, `confidence`, `secondary_category`, `needs_review`) with `temperature=0.0`, `think=False`, and a resilient regex/brace fallback parser.
3. **SHA-256 Content-Addressed Caching (`*.joblib`):** Persists every inference response keyed by `SHA-256(backend | model_name | file_sha256 | filename | text[:2500])` for crash-safe checkpointing and deterministic evaluation.
4. **Variants Benchmarked:**
   - **Strategy 04A (`Ollama qwen3.5:4b-8k`, Zero-Shot):** Concise ~320-token 14-category taxonomy prompt.
   - **Strategy 04B (`Ollama llama3.2:latest`, 3B Zero-Shot):** Lighter 2.0 GB 3B baseline fitting 100% in GPU VRAM.
   - **Strategy 04A-v2 (`Ollama qwen3.5:4b-8k`, Long Few-Shot + Image-OCR Guardrail):** Expanded ~780-token prompt with explicit boundary rules, 4 few-shot examples, and a pre-LLM non-document screenshot OCR filter (`improved_llm_classifier.py`).
   - **Cloud API Feasibility Note (`04D`, Groq `openai/gpt-oss-120b`):** Evaluated and excluded due to free-tier `200,000` tokens/day (`TPD`) quota exhaustion (~120 files/day cap) and privacy constraints against transmitting personal documents off-device.

---

## 3. External Blind Benchmark Results (`datasets/test_set_v1`, `n = 590`)

| Variant | Model & Prompting | Runtime (604 files) | Strict Acc. | Lenient Acc. (95% CI) | Auto-Move Acc. (Vol) | Review Queue | Unflagged Wrong | Macro-F1 (14 Cats) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **03D (Ref)** | `e5-small` + Cosine $k$-NN Hybrid | `~240s` (`0.40s/f`) | `66.6%` | `80.2%` (`76.8–83.2%`) | `89.3%` (`469`) | `20.5%` | `50` (`8.5%`) | `68.1%` |
| **04B** | `Ollama llama3.2:latest` (3B, Zero-Shot) | `1616.5s` (`2.68s/f`) | `66.9%` | `80.7%` (`77.3–83.7%`) | `83.3%` (`556`) | `5.8%` | `93` (`15.8%`) | `65.4%` |
| **04A-v2** | `Ollama qwen3.5:4b-8k` (Few-Shot + Img Guard) | `943.0s*` (`1.56s/f`) | `80.2%` | `90.3%` (`87.7–92.5%`) | **`93.7%`** (`555`) | `5.9%` | **`35` (`5.9%`)** | `81.2%` |
| **04A** | **`Ollama qwen3.5:4b-8k` (Zero-Shot)** | `3025.0s` (`5.01s/f`) | **`83.7%`** | **`90.8%` (`88.2–92.9%`)** | **`93.3%`** (`536`) | **`9.2%`** | **`36` (`6.1%`)** | **`84.6%`** |

*\*`04A-v2` reused cached `04A` predictions where `confidence >= 0.88` on non-ambiguous categories.*

---

## 4. Slice & Per-Category Breakdown (`03D` vs. `04B` vs. `04A-v2` vs. `04A`)

### Critical Data Slices
| Slice | Support (`n`) | `03D` Strict / Lenient | `04B` (`llama3.2`) | `04A-v2` (`qwen3.5` Few-Shot) | **`04A` (`qwen3.5` Zero-Shot)** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`documents`** | `394` | `64.0%` / `78.4%` | `63.2%` / `74.6%` | `77.4%` / `87.1%` | **`82.0%` / `90.1%`** |
| **`format_only`** | `38` | `97.4%` / `100.0%` | `97.4%` / `100.0%` | `97.4%` / `100.0%` | **`97.4%` / `100.0%`** |
| **`images`** | `158` | `65.8%` / `79.7%` | `69.0%` / `91.1%` | `82.9%` / **`96.2%`** | **`84.8%`** / `90.5%` |
| **`real_download`** | `76` | `81.6%` / `89.5%` | `82.9%` / `86.8%` | `94.7%` / `97.4%` | **`96.1%` / `98.7%`** |
| **`real_photo`** | `41` | `97.6%` / `97.6%` | `100.0%` / `100.0%` | `100.0%` / `100.0%` | **`100.0%` / `100.0%`** |
| **`uninformative_name`** | `228` | `62.7%` / `78.9%` | `64.0%` / `84.2%` | `80.7%` / **`95.2%`** | **`86.8%`** / `93.4%` |
| **`misleading_name`** | `25` | `52.0%` / `68.0%` | `48.0%` / `64.0%` | `72.0%` / `84.0%` | **`76.0%` / `84.0%`** |
| **`mixed_language`** | `29` | `37.9%` / `62.1%` | `48.3%` / `75.9%` | `58.6%` / `79.3%` | **`82.8%` / `89.7%`** |
| **`language: hi / hinglish`** | `40` | `32.5%` / `60.0%` | `42.5%` / `72.5%` | `52.5%` / **`82.5%`** | **`70.0%`** / `80.0%` |

### Per-Category Strict F1 (`03D` vs. `04B` vs. `04A`)
| Category | Support | `03D` F1 | `04B` F1 | **`04A` F1 (`P` / `R`)** | Delta (`04A - 03D`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Archives_Compressed` | `13` | `96.3` | `96.3` | **`96.3`** (`92.9` / `100.0`) | `0.0` |
| `Career_Jobs` | `36` | `67.4` | `79.4` | **`95.9`** (`94.6` / `97.2`) | **`+28.5`** |
| `Data_Code` | `21` | `78.0` | `69.4` | **`69.6`** (`64.0` / `76.2`) | `-8.4` |
| `Finance_Money` | `121` | `68.8` | `72.1` | **`87.2`** (`86.9` / `87.6`) | **`+18.4`** |
| `Health_Medical` | `27` | `58.6` | `59.1` | **`88.1`** (`81.2` / `96.3`) | **`+29.5`** |
| `Home_Household` | `35` | `36.4` | `10.5` | **`73.8`** (`80.0` / `68.6`) | **`+37.4`** |
| `Media_Audio_Video` | `11` | `100.0` | `68.8` | **`100.0`** (`100.0` / `100.0`) | `0.0` |
| `Media_Images` | `92` | `84.8` | `80.4` | **`88.5`** (`100.0` / `79.3`) | **`+3.7`** |
| `Other` | `37` | `47.1` | `36.4` | **`60.7`** (`51.9` / `73.0`) | **`+13.6`** |
| `Personal_IDs_Records` | `16` | `71.4` | `64.5` | **`76.9`** (`100.0` / `62.5`) | **`+5.5`** |
| `Software_Installers` | `14` | `96.3` | `92.9` | **`96.3`** (`100.0` / `92.9`) | `0.0` |
| `Study_Learning` | `58` | `59.7` | `62.7` | **`85.2`** (`81.2` / `89.7`) | **`+25.5`** |
| `Travel` | `39` | `67.5` | `69.1` | **`89.2`** (`84.1` / `94.9`) | **`+21.7`** |
| `Work_Professional` | `70` | `25.0` | `53.8` | **`76.7`** (`81.0` / `72.9`) | **`+51.7`** |

---

## 5. Key Engineering & Scientific Conclusions
1. **Model Family & Multilingual Pretraining Dominate Parameter Count (`04A` vs. `04B`):** Despite only a 1B parameter difference (`4B` vs. `3B`), `qwen3.5:4b-8k` outperforms `llama3.2:latest` by **+16.8% strict accuracy** (`83.7%` vs. `66.9%`) and **+19.2% Macro-F1** (`84.6%` vs. `65.4%`). `llama3.2:3b` suffered severe overconfidence (`93` unflagged wrong moves vs. `36` in `04A`) and collapsed `Home_Household` into `Study_Learning` (`5.7%` recall).
2. **Concise Zero-Shot Outperforms Long Few-Shot Prompts at 4B (`04A` vs. `04A-v2`):** Expanding the system prompt from ~320 tokens (`04A`) to ~780 tokens (`04A-v2`) diluted `qwen3.5:4b`'s attention on document body text (`83.7%` -> `80.2%` strict; `Work_Professional` recall dropped `72.9%` -> `44.3%`). However, `04A-v2`'s pre-LLM non-document screenshot OCR guardrail independently proved effective, lifting `images` lenient accuracy from `90.5%` -> **`96.2%`** and `Data_Code` precision from `64.0%` -> **`80.0%`**.
3. **Remaining Error Modes & Motivation for Strategy 05:**
   - Top confusions in `04A` are narrow semantic overlaps: `Finance_Money -> Other` (`9`), `Work_Professional -> Finance_Money` (`7`), `Media_Images -> Data_Code` (`5`), and `Media_Images -> Work_Professional` (`5`).
   - Running `qwen3.5:4b-8k` (`3.9 GB` footprint) across every file splits `52% CPU / 48% GPU` on local hardware (`~5.01s/file`). Routing the ~75–80% high-confidence files through **Strategy 03D (`0.40s/file`)** and escalating only uncertain or boundary-ambiguous files to **Strategy 04A** in **Strategy 05** directly resolves this latency bottleneck.
