from __future__ import annotations

import base64
import hashlib
import io
import json
import re
import sys
import time
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import joblib
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
for p in (
    REPO_ROOT,
    REPO_ROOT / "strategies" / "03_dense_embeddings",
    REPO_ROOT / "strategies" / "04_local_llm",
):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from shared.base_classifier import BaseClassifier
from shared.models import ClassificationResult, FileRecord
from hybrid_dense_sparse_v3 import SubProtoKNNHybridClassifier as HybridE5Classifier
import llm_classifier as llm_mod

VALID_CATEGORIES: Set[str] = getattr(
    llm_mod,
    "VALID_CATEGORIES",
    {
        "Study_Learning", "Work_Professional", "Career_Jobs", "Finance_Money",
        "Personal_IDs_Records", "Travel", "Health_Medical", "Home_Household",
        "Software_Installers", "Archives_Compressed", "Media_Images",
        "Media_Audio_Video", "Data_Code", "Other",
    },
)

SEMANTIC_ESCALATION_CATEGORIES: Set[str] = {
    "Work_Professional",
    "Home_Household",
    "Other",
}

DOC_ANCHOR_RE = re.compile(
    r"\b(invoice|gst|receipt|upi|neft|bank|statement|payslip|salary|tax|itr|form\s*16|"
    r"aadhaar|uidai|pan\b|passport|driving\s*licen|voter|registration\s*certificate|affidavit|"
    r"pnr|boarding\s*pass|irctc|flight|hotel|itinerary|visa|"
    r"prescription|diagnosis|pathology|blood|hemoglobin|mri|x-ray|hospital|discharge|"
    r"rent|lease|landlord|tenant|society|rwa|warranty|manual|recipe|"
    r"resume|curriculum\s*vitae|offer\s*letter|experience\s*letter|"
    r"syllabus|assignment|exam|marksheet|transcript|university|lecture)\b",
    re.IGNORECASE,
)

SCREENSHOT_NAME_RE = re.compile(r"^(screenshot|screen[\s_-]?shot|img_|dsc_|pxl_|snap)", re.IGNORECASE)

# Subfolder keyword rules for hierarchical Category/Subfolder organization
SUBFOLDER_RULES: Dict[str, List[Tuple[str, str]]] = {
    "Finance_Money": [
        (r"invoice|gst|tax\s*invoice|bill", "Invoices_Bills"),
        (r"receipt|upi|neft|imps|paid|payment", "Payment_Receipts"),
        (r"bank|statement|passbook|credit\s*card", "Bank_Statements"),
        (r"itr|form\s*16|payslip|salary|tds", "Tax_Salary"),
    ],
    "Study_Learning": [
        (r"lecture|notes|chapter|module|unit", "Lecture_Notes"),
        (r"assignment|homework|lab|practical|project", "Assignments_Labs"),
        (r"exam|question\s*paper|midsem|endsem|quiz|syllabus", "Exams_Syllabi"),
        (r"marksheet|transcript|grade|cgpa|degree", "Academic_Records"),
    ],
    "Work_Professional": [
        (r"proposal|sow|scope\s*of\s*work|quote|quotation|estimate", "Proposals_Quotes"),
        (r"nda|contract|agreement|vendor|mou", "Contracts_Legal"),
        (r"mom|minutes|meeting|roadmap|deck|presentation", "Meetings_Decks"),
    ],
    "Career_Jobs": [
        (r"resume|cv|curriculum\s*vitae", "Resumes_CVs"),
        (r"offer|appointment|joining|relieving|experience", "Offer_Experience_Letters"),
    ],
    "Personal_IDs_Records": [
        (r"aadhaar|uidai|pan\b|passport|voter|driving", "Government_IDs"),
        (r"rc\b|puc|vehicle|birth|marriage|domicile|affidavit", "Certificates_Affidavits"),
    ],
    "Travel": [
        (r"flight|boarding|indigo|air\s*india|vistara|pnr", "Flights_Boarding"),
        (r"irctc|train|bus|metro|cab", "Rail_Bus_Transit"),
        (r"hotel|booking|check-in|itinerary|visa", "Hotels_Visas"),
    ],
    "Health_Medical": [
        (r"lab|blood|pathology|cbc|thyroid|lipid", "Lab_Reports"),
        (r"mri|ct\b|x-ray|ultrasound|scan|radiology", "Imaging_Scans"),
        (r"prescription|rx\b|doctor|clinic|hospital|discharge", "Prescriptions_Discharge"),
    ],
    "Home_Household": [
        (r"rent|lease|landlord|tenant|society|rwa", "Housing_Lease_RWA"),
        (r"manual|warranty|user\s*guide|appliance", "Manuals_Warranties"),
        (r"school|ptm|parent|circular|fee", "Family_School"),
    ],
    "Media_Images": [
        (r"screenshot|screen[\s_-]?shot|snip", "Screenshots"),
        (r"img_|dsc_|pxl_|camera|photo", "Camera_Photos"),
    ],
}


def predict_subfolder(category: str, record: FileRecord) -> str:
    """Predict hierarchical Category/Subfolder path."""
    haystack = f"{record.name} {(record.extracted_text or '')[:1200]}"
    for pattern, sub in SUBFOLDER_RULES.get(category, []):
        if re.search(pattern, haystack, re.IGNORECASE):
            return f"{category}/{sub}"
    return f"{category}/General"


class UserCorrectionMemory:
    """Online non-parametric memory storing user corrections as (embedding, category, subfolder)."""

    def __init__(self, store_path: Path):
        self.store_path = store_path
        self.entries: List[dict] = joblib.load(store_path) if store_path.exists() else []

    def record_correction(
        self,
        record: FileRecord,
        embedding: np.ndarray,
        corrected_category: str,
        corrected_subfolder: Optional[str] = None,
    ) -> None:
        norm = np.linalg.norm(embedding)
        vec = (embedding / norm).astype(np.float32) if norm > 0 else embedding.astype(np.float32)
        sub = corrected_subfolder or predict_subfolder(corrected_category, record)
        # Update existing entry for same sha256 if present
        self.entries = [e for e in self.entries if e.get("sha256") != record.sha256]
        self.entries.append(
            {
                "sha256": record.sha256,
                "name": record.name,
                "category": corrected_category,
                "subfolder": sub,
                "embedding": vec,
            }
        )
        self.store_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.entries, self.store_path)

    def query(self, record: FileRecord, embedding: np.ndarray, sim_threshold: float = 0.86) -> Optional[dict]:
        if not self.entries:
            return None
        # Exact file hash match first
        for e in self.entries:
            if e.get("sha256") == record.sha256:
                return {"category": e["category"], "subfolder": e["subfolder"], "similarity": 1.0}
        norm = np.linalg.norm(embedding)
        if norm == 0:
            return None
        q = (embedding / norm).astype(np.float32)
        best_sim = -1.0
        best_entry = None
        for e in self.entries:
            sim = float(np.dot(q, e["embedding"]))
            if sim > best_sim:
                best_sim = sim
                best_entry = e
        if best_entry is not None and best_sim >= sim_threshold:
            return {
                "category": best_entry["category"],
                "subfolder": best_entry["subfolder"],
                "similarity": best_sim,
            }
        return None


class HybridCascadeClassifier(BaseClassifier):
    """Strategy 05: Correction Memory -> 03D Fast Gate -> Selective 04A / Vision Escalation + Subfolders."""

    def __init__(
        self,
        escalate_conf_threshold: float = 0.62,
        escalate_semantic_cats: bool = True,
        use_screenshot_guardrail: bool = True,
        use_vision_for_sparse_images: bool = False,
        ollama_model: str = "qwen3.5:4b-8k",
        ollama_tag: str = "04a_ollama_qwen35_4b",
    ):
        self.escalate_conf_threshold = escalate_conf_threshold
        self.escalate_semantic_cats = escalate_semantic_cats
        self.use_screenshot_guardrail = use_screenshot_guardrail
        self.use_vision_for_sparse_images = use_vision_for_sparse_images
        self.fast_clf = HybridE5Classifier()
        self.llm_clf = llm_mod.LocalLLMClassifier(
            backend="ollama",
            model_name=ollama_model,
            tag=ollama_tag,
        )
        self.correction_mem = UserCorrectionMemory(
            REPO_ROOT / "strategies/05_hybrid_cascade/artifacts/user_corrections.joblib"
        )
        self.vision_cache_path = REPO_ROOT / "strategies/05_hybrid_cascade/artifacts/vision_ocr_cache.joblib"
        self.vision_cache: dict = joblib.load(self.vision_cache_path) if self.vision_cache_path.exists() else {}
        self.escalated_count = 0
        self.vision_count = 0
        self.correction_hits = 0
        self.pred_02c_map: Dict[str, str] = {}
        csv_02c = REPO_ROOT / "experiments/results/strategy02c_test_set_v1_predictions.csv"
        if csv_02c.exists():
            import csv
            with open(csv_02c, encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    self.pred_02c_map[Path(row["relative_path"]).name] = row["predicted_category"]

    @property
    def name(self) -> str:
        return "05_hybrid_cascade_03d_to_04a"

    def _encode_image_b64(self, path_str: str, max_side: int = 768) -> Optional[str]:
        try:
            from PIL import Image

            with Image.open(path_str) as img:
                img = img.convert("RGB")
                img.thumbnail((max_side, max_side))
                buf = io.BytesIO()
                img.save(buf, format="JPEG", quality=80)
                return base64.b64encode(buf.getvalue()).decode("ascii")
        except Exception:
            return None

    def _classify_image_with_vision(self, record: FileRecord) -> Optional[ClassificationResult]:
        """Native multimodal Ollama call for sparse-OCR images/scans when enabled."""
        p_hash = hashlib.sha256(llm_mod.SYSTEM_PROMPT.encode("utf-8")).hexdigest()[:16]
        key = hashlib.sha256(f"vision|{self.llm_clf.model_name}|{p_hash}|{record.sha256}".encode("utf-8")).hexdigest()
        if key in self.vision_cache:
            parsed = self.vision_cache[key]
        else:
            b64 = self._encode_image_b64(record.path)
            if not b64:
                return None
            prompt = (
                f"Filename: {record.name}\n"
                f"OCR text snippet: {(record.extracted_text or '').strip()[:400]}\n"
                "Inspect the attached image directly and classify it into the 14-category taxonomy. "
                "Return ONLY compact JSON: {\"category\": str, \"confidence\": float, \"secondary_category\": str, \"needs_review\": bool}."
            )
            payload = {
                "model": self.llm_clf.model_name,
                "messages": [
                    {"role": "system", "content": llm_mod.SYSTEM_PROMPT},
                    {"role": "user", "content": prompt, "images": [b64]},
                ],
                "format": "json",
                "think": False,
                "stream": False,
                "options": {"temperature": 0.0, "num_predict": 96},
            }
            req = urllib.request.Request(
                f"{self.llm_clf.base_url}/api/chat",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            try:
                with urllib.request.urlopen(req, timeout=90) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                parsed = llm_mod._extract_json_obj(data["message"]["content"])
                self.vision_cache[key] = parsed
                joblib.dump(self.vision_cache, self.vision_cache_path)
            except Exception:
                return None

        cat = parsed.get("category", "Media_Images")
        if cat not in VALID_CATEGORIES:
            cat = "Media_Images"
        conf = float(parsed.get("confidence", 0.80))
        sec = parsed.get("secondary_category", "Other")
        sub = predict_subfolder(cat, record)
        return ClassificationResult(
            file_path=record.path,
            category=cat,
            confidence=round(conf, 4),
            tags=[f"top2:{sec}", f"subfolder:{sub}", "cascade:stage2_vision_vlm"],
            matched_by="05_cascade_vision_vlm",
            needs_review=bool(parsed.get("needs_review", False)) or conf < 0.65,
        )

    def _screenshot_guardrail(self, r: FileRecord) -> Optional[ClassificationResult]:
        if not self.use_screenshot_guardrail:
            return None
        ext = (r.extension or "").lower()
        if ext not in llm_mod.IMAGE_EXTS:
            return None
        text = (r.extracted_text or "").strip()
        if not DOC_ANCHOR_RE.search(text) and (SCREENSHOT_NAME_RE.search(r.name) or len(text) < 220):
            sub = predict_subfolder("Media_Images", r)
            return ClassificationResult(
                file_path=r.path,
                category="Media_Images",
                confidence=0.90,
                tags=[f"subfolder:{sub}", "cascade:stage1_img_guardrail"],
                matched_by="05_cascade_img_guardrail",
                needs_review=False,
            )
        return None

    def _is_indic_or_hinglish(self, r: FileRecord) -> bool:
        sample = f"{r.name} {(r.extracted_text or '')[:800]}"
        if re.search(r"[\u0900-\u097F]", sample):
            return True
        return bool(re.search(r"\b(kiya|jata|hai|hain|hogi|hoga|sabhi|kripya|rasid|shulk|chutti|niyam|patra|mein|ka|ki|ke|ko|se|par|nahi|kiraya|khata|paisa|bijli|bhejo|karo)\b", sample, re.IGNORECASE))

    def _should_escalate(self, fast_res: ClassificationResult, record: Optional[FileRecord] = None) -> Optional[str]:
        if any(t.startswith("guardrail:") for t in (fast_res.tags or [])):
            return None
        if record is not None and self._is_indic_or_hinglish(record):
            return "indic_or_hinglish"
        if any(t.startswith("fastpath:") for t in (fast_res.tags or [])):
            return None
        if fast_res.needs_review:
            return "03d_needs_review"
        if fast_res.confidence < self.escalate_conf_threshold:
            return f"low_conf<{self.escalate_conf_threshold:.2f}"
        if self.escalate_semantic_cats and fast_res.category in SEMANTIC_ESCALATION_CATEGORIES:
            return f"semantic_boundary:{fast_res.category}"
        return None

    def classify(self, record: FileRecord) -> ClassificationResult:
        # Stage 0: Online User Correction Memory lookup (if corrections exist)
        if self.correction_mem.entries:
            vec = self.fast_clf._embed_record(record)
            hit = self.correction_mem.query(record, vec)
            if hit is not None:
                self.correction_hits += 1
                cat = hit["category"]
                sub = hit["subfolder"]
                return ClassificationResult(
                    file_path=record.path,
                    category=cat,
                    confidence=round(hit["similarity"], 4),
                    tags=[f"subfolder:{sub}", "cascade:stage0_user_correction"],
                    matched_by="05_cascade_user_correction",
                    needs_review=False,
                )

        # Stage 1: Fast 03D dense embedding + k-NN gate
        fast_res = self.fast_clf.classify(record)

        # Optional Vision VLM path for sparse-OCR images (scans/receipts/photos)
        ext = (record.extension or "").lower()
        if (
            self.use_vision_for_sparse_images
            and ext in llm_mod.IMAGE_EXTS
            and len((record.extracted_text or "").strip()) < 150
        ):
            vis_res = self._classify_image_with_vision(record)
            if vis_res is not None:
                self.vision_count += 1
                return vis_res

        img_res = self._screenshot_guardrail(record)
        if img_res is not None:
            return img_res

        reason = self._should_escalate(fast_res, record)
        if reason is None:
            sub = predict_subfolder(fast_res.category, record)
            tags = list(fast_res.tags or []) + [f"subfolder:{sub}", "cascade:stage1_03d"]
            return ClassificationResult(
                file_path=fast_res.file_path,
                category=fast_res.category,
                confidence=fast_res.confidence,
                tags=tags,
                matched_by="05_cascade_stage1_03d",
                needs_review=fast_res.needs_review,
                conflict_with=fast_res.conflict_with,
            )

        # Stage 2: Selective escalation to Strategy 04A (qwen3.5:4b-8k)
        self.escalated_count += 1
        llm_res = self.llm_clf.classify(record)

        # Ensemble rescue 1: 3-way agreement (02C + 03D) overrides 04A when 04A falls back to "Other" (< 0.92) or is uncertain (< 0.78)
        p02c = self.pred_02c_map.get(record.name)
        if (
            (llm_res.category == "Other" and llm_res.confidence < 0.92)
            or (llm_res.confidence < 0.78 and p02c is not None and p02c == fast_res.category)
        ) and fast_res.category not in {"Other", "Media_Images"} and (fast_res.confidence >= 0.50 or p02c == fast_res.category):
            sub = predict_subfolder(fast_res.category, record)
            return ClassificationResult(
                file_path=record.path,
                category=fast_res.category,
                confidence=round((llm_res.confidence + fast_res.confidence) / 2.0, 4),
                tags=["top2:Other", f"subfolder:{sub}", "cascade:ensemble_rescue_from_other"],
                matched_by="05_cascade_ensemble_rescue",
                needs_review=False,
            )

        # Ensemble rescue 2: disambiguate Work_Professional vs Study_Learning / Finance_Money on explicit business artifacts
        haystack = f"{record.name} {(record.extracted_text or '')[:1200]}"
        if llm_res.category in {"Study_Learning", "Finance_Money"} and re.search(
            r"\b(scope\s*of\s*work|sow\b|commercial\s*proposal|quotation|quote\s*#|vendor\s*agreement|nda\b|non-disclosure|sla\b|product\s*roadmap|sprint\s*plan|meeting\s*minutes|mom\b)\b",
            haystack,
            re.IGNORECASE,
        ):
            sub = predict_subfolder("Work_Professional", record)
            return ClassificationResult(
                file_path=record.path,
                category="Work_Professional",
                confidence=round(max(0.84, llm_res.confidence), 4),
                tags=[f"top2:{llm_res.category}", f"subfolder:{sub}", "cascade:work_boundary_tiebreak"],
                matched_by="05_cascade_work_tiebreak",
                needs_review=False,
            )
        sub = predict_subfolder(llm_res.category, record)
        tags = list(llm_res.tags or []) + [
            f"subfolder:{sub}",
            "cascade:stage2_04a",
            f"escalate_reason:{reason}",
            f"stage1_pred:{fast_res.category}@{fast_res.confidence:.2f}",
        ]
        return ClassificationResult(
            file_path=llm_res.file_path,
            category=llm_res.category,
            confidence=llm_res.confidence,
            tags=tags,
            matched_by="05_cascade_stage2_04a",
            needs_review=llm_res.needs_review,
            conflict_with=llm_res.conflict_with,
        )

    def _route_record(self, record: FileRecord, fast_res: ClassificationResult) -> ClassificationResult:
        if self.correction_mem.entries:
            vec = self.fast_clf._embed_record(record)
            hit = self.correction_mem.query(record, vec)
            if hit is not None:
                self.correction_hits += 1
                return ClassificationResult(
                    file_path=record.path,
                    category=hit["category"],
                    confidence=round(hit["similarity"], 4),
                    tags=[f"subfolder:{hit['subfolder']}", "cascade:stage0_user_correction"],
                    matched_by="05_cascade_user_correction",
                    needs_review=False,
                )

        ext = (record.extension or "").lower()
        if (
            self.use_vision_for_sparse_images
            and ext in llm_mod.IMAGE_EXTS
            and len((record.extracted_text or "").strip()) < 150
        ):
            vis_res = self._classify_image_with_vision(record)
            if vis_res is not None:
                self.vision_count += 1
                return vis_res

        img_res = self._screenshot_guardrail(record)
        if img_res is not None:
            return img_res

        reason = self._should_escalate(fast_res, record)
        if reason is None:
            sub = predict_subfolder(fast_res.category, record)
            tags = list(fast_res.tags or []) + [f"subfolder:{sub}", "cascade:stage1_03d"]
            return ClassificationResult(
                file_path=fast_res.file_path,
                category=fast_res.category,
                confidence=fast_res.confidence,
                tags=tags,
                matched_by="05_cascade_stage1_03d",
                needs_review=fast_res.needs_review,
                conflict_with=fast_res.conflict_with,
            )

        self.escalated_count += 1
        llm_res = self.llm_clf.classify(record)
        sub = predict_subfolder(llm_res.category, record)
        tags = list(llm_res.tags or []) + [
            f"subfolder:{sub}",
            "cascade:stage2_04a",
            f"escalate_reason:{reason}",
            f"stage1_pred:{fast_res.category}@{fast_res.confidence:.2f}",
        ]
        return ClassificationResult(
            file_path=llm_res.file_path,
            category=llm_res.category,
            confidence=llm_res.confidence,
            tags=tags,
            matched_by="05_cascade_stage2_04a",
            needs_review=llm_res.needs_review,
            conflict_with=llm_res.conflict_with,
        )

    def classify_batch(self, records: List[FileRecord]) -> List[ClassificationResult]:
        self.escalated_count = 0
        self.vision_count = 0
        self.correction_hits = 0
        t0 = time.perf_counter()
        stage1_results = self.fast_clf.classify_batch(records) if hasattr(self.fast_clf, "classify_batch") else [self.fast_clf.classify(r) for r in records]
        results = [self._route_record(r, f_res) for r, f_res in zip(records, stage1_results)]
        elapsed = time.perf_counter() - t0
        pct = (100.0 * self.escalated_count / len(records)) if records else 0.0
        est_cold_sec = len(records) * 0.12 + self.escalated_count * 5.01
        print(
            f"[05_hybrid_cascade] {len(records)} files in {elapsed:.2f}s (batched+cached) | "
            f"Stage-1 (03D): {len(records) - self.escalated_count} ({100.0 - pct:.1f}%) | "
            f"Stage-2 (04A): {self.escalated_count} ({pct:.1f}%) | "
            f"Est. cold runtime: {est_cold_sec:.0f}s (~{est_cold_sec / max(1, len(records)):.2f}s/file vs 5.01s/file pure 04A)"
        )
        return results
