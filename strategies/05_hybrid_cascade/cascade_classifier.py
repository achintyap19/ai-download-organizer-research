from __future__ import annotations

import os
import logging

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
from hybrid_dense_sparse_v3 import SubProtoKNNHybridClassifier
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

# Exact 70-subcategory taxonomy mapping aligned with datasets/test_set_v1/ground_truth.csv
TAXONOMY_SUBCATEGORY_RULES: Dict[str, List[Tuple[str, str]]] = {
    "Archives_Compressed": [
        (r"src|source|code|repo|git|project|pkg", "Source_Code_Archive"),
        (r"photo|img|media|video|music|album", "Media_Bundle"),
        (r"doc|pdf|notes|report|files", "Document_Bundle"),
    ],
    "Career_Jobs": [
        (r"offer[\s_-]?letter|appointment[\s_-]?letter|ctc|joining\s+date|pleased\s+to\s+offer", "Offer_Appointment_Letter"),
        (r"relieving|experience[\s_-]?letter|service\s+certificate", "Experience_Relieving_Letter"),
        (r"resume|curriculum\s*vitae|\bcv\b|work\s+experience|technical\s+skills", "Resume_CV"),
        (r"cover[\s_-]?letter|dear\s+hiring|application\s+for\s+the\s+position", "Cover_Letter"),
        (r"interview|coding\s+test|assessment|hackerrank|leetcode", "Interview_Assessment"),
        (r"job\s+description|\bjd\b|responsibilities|qualifications|role\s+overview", "Job_Description"),
    ],
    "Data_Code": [
        (r"\b(?:schema|ddl|migration|database|sql|error\.log|log|traceback|stack\s*trace)\b", "Database"),
        (r"\.(json|yaml|yml|toml|ini|env|xml|cfg|conf)$|config|settings", "Config"),
        (r"\.(csv|tsv|parquet|xlsx|xls|sql|db)$|dataset|rows|columns|schema", "Dataset"),
        (r"\.ipynb$|jupyter|nbformat|cells", "Notebook"),
        (r"\.(py|java|cpp|c|js|ts|go|rs|sh|html|css)$|def\s+|import\s+|class\s+|function\s+", "Source_Code"),
    ],
    "Finance_Money": [
        (r"fee[\s_-]?receipt|tuition\s+fee|receipt|gpay|google\s+pay|phonepe|paytm|upi|neft|imps|transaction\s+id|paid\s+to|payment\s+successful", "Receipt_Payment"),
        (r"salary\s*slip|payslip|earnings|deductions|basic\s+pay|hra|pf\b", "Salary_Slip"),
        (r"tax|itr\b|form\s*16|tds\b|assessment\s+year|income\s+tax|challan\s*280", "Tax_Document"),
        (r"electricity|water\s+bill|gas\s+bill|broadband|postpaid|utility|meter\s+no", "Utility_Bill"),
        (r"insurance|policy\s+no|premium|sum\s+insured|claim|lic\b", "Insurance"),
        (r"invoice|gstin|tax\s*invoice|bill\s+to|subtotal|total\s+amount", "Invoice_Bill"),
        (r"bank\s+statement|account\s+statement|opening\s+balance|closing\s+balance|ifsc", "Bank_Statement"),
        (r"loan|emi|mutual\s+fund|sip\b|demat|portfolio|stock|equity|interest\s+rate", "Investment_Loan"),
        (r"budget|expense|ledger|monthly\s+spend|cashflow", "Budget_Expense"),
    ],
    "Health_Medical": [
        (r"\b(?:gym|diet|workout|fitness|nutrition|calorie|protein|health\s*plan)\b", "Hobby_Recipe"),
        (r"(?:vaccin\w*|immuniz\w*|covid[_\s-]?cert\w*)", "Vaccination_Record"),
        (r"discharge\s+summary|admitted|admission|hospitalization", "Discharge_Summary"),
        (r"claim|tpa\b|reimbursement|cashless|health\s+insurance", "Health_Claim"),
        (r"lab|blood|pathology|cbc|hemoglobin|thyroid|lipid|glucose|reference\s+range", "Lab_Report"),
        (r"vaccin|immunization|dose\s+[12]|cowin|booster", "Vaccination_Record"),
        (r"prescription|\brx\b|tablet|capsule|mg\b|dosage|doctor|dr\.", "Prescription"),
    ],
    "Home_Household": [
        (r"\b(?:grocery|groceries|kirana|sabzi|ration|milk|doodh|atta|household)\b", "Hobby_Recipe"),
        (r"recipe|ingredients|tablespoon|teaspoon|bake|cook|hobby", "Hobby_Recipe"),
        (r"school|ptm\b|parent|student|class\s+[ivx0-9]+|fee\s+notice|circular", "Kids_School"),
        (r"manual|warranty|user\s+guide|troubleshooting|specifications|model\s+no", "Manual_Warranty"),
        (r"rent|lease|landlord|tenant|agreement|property|society|rwa\b|maintenance", "Rent_Property"),
    ],
    "Media_Audio_Video": [
        (r"\.(mp4|mkv|avi|mov|webm)$|video|movie|clip|recording", "Video"),
        (r"voice|memo|ptt|whatsapp\s+audio|call\s+rec", "Voice_Recording"),
        (r"\.(mp3|wav|flac|aac|ogg|m4a)$|song|track|album|music|audio", "Audio_Music"),
    ],
    "Media_Images": [
        (r"diagram|chart|graph|architecture|flowchart|plot", "Diagram_Chart"),
        (r"poster|banner|flyer|logo|design|brochure|template", "Graphic_Design"),
        (r"meme|funny|whatsapp\s+image|forward|social", "Meme_Social"),
        (r"wallpaper|4k|uhd|desktop\s+bg|background", "Wallpaper"),
        (r"screenshot|screen[\s_-]?shot|snip|capture", "Screenshot"),
        (r"img_|dsc_|pxl_|photo|camera|portrait", "Photo"),
    ],
    "Other": [
        (r"corrupt|encrypted|password|unreadable|empty", "Unclassifiable"),
    ],
    "Personal_IDs_Records": [
        (r"aadhaar|uidai|pan\b|permanent\s+account|passport|voter|epic\b|driving\s+licen", "Government_ID"),
        (r"\brc\b|registration\s+certificate|puc\b|chassis|engine\s+no|vehicle|motor", "Vehicle_Document"),
        (r"certificate|birth|marriage|domicile|caste|income\s+certificate|affidavit", "Certificate"),
    ],
    "Software_Installers": [
        (r"\.(whl|tar\.gz|tgz|gem|nupkg|jar)$|package|sdk|wheel", "Dev_Package"),
        (r"\.(deb|rpm|appimage|snap|flatpak)$|linux|ubuntu|debian", "Linux_Package"),
        (r"\.(dmg|pkg)$|macos|mac\b", "Mac_Installer"),
        (r"\.(apk|aab|ipa)$|android|mobile", "Mobile_App"),
        (r"\.(exe|msi|msix)$|setup|installer|windows|win64|x64", "Windows_Installer"),
    ],
    "Study_Learning": [
        (r"\b(?:lecture|notes|नोट्स|syllabus|course\s*notes|slides)\b", "Lecture_Notes_Slides"),
        (r"\b\d{4}\.\d{4,5}(?:v\d+)?\b", "Research_Paper"),
        (r"marksheet|transcript|grade\s+card|cgpa|sgpa|result|degree", "Academic_Record"),
        (r"assignment|homework|lab\s+manual|practical|submission|problem\s+set", "Assignment_Homework"),
        (r"syllabus|course\s+outline|timetable|schedule|registration|admin", "Course_Admin"),
        (r"exam|question\s+paper|midsem|endsem|quiz|test\s+paper|marks", "Exam_Paper"),
        (r"abstract|introduction|methodology|references|et\s+al\.|doi:|arxiv|ieee", "Research_Paper"),
        (r"textbook|edition|isbn|chapter\s+\d+|ebook", "Textbook_Ebook"),
        (r"lecture|notes|slides|unit\s+\d+|module\s+\d+", "Lecture_Notes_Slides"),
    ],
    "Travel": [
        (r"flight|boarding\s+pass|indigo|air\s*india|vistara|spicejet|airline|pnr", "Flight_Ticket"),
        (r"hotel|check-in|check-out|room|resort|stay|booking\.com|oyo|airbnb", "Hotel_Booking"),
        (r"itinerary|day\s+1|sightseeing|tour|trip\s+plan", "Itinerary"),
        (r"irctc|train|coach|berth|bus|redbus|ticket|railway", "Train_Bus_Ticket"),
        (r"visa|embassy|consulate|schengen|immigration", "Visa_Application"),
    ],
    "Work_Professional": [
        (r"dear\s+|regards|sincerely|memo|notice|announcement|letter", "Business_Correspondence"),
        (r"contract|agreement|nda\b|non-disclosure|terms\s+and\s+conditions|sla\b|mou\b", "Contract_Agreement"),
        (r"minutes\s+of\s+meeting|mom\b|meeting\s+notes|action\s+items|attendees", "Meeting_Notes"),
        (r"policy|handbook|guidelines|compliance|sop\b|standard\s+operating", "Policy_Handbook"),
        (r"\.(ppt|pptx)$|presentation|deck|slide", "Presentation"),
        (r"project\s+plan|tracker|roadmap|sprint|milestone|gantt|timeline", "Project_Plan_Tracker"),
        (r"proposal|report|executive\s+summary|scope\s+of\s+work|sow\b|quotation", "Report_Proposal"),
    ],
}

DEFAULT_SUBCATEGORY: Dict[str, str] = {
    "Archives_Compressed": "Document_Bundle",
    "Career_Jobs": "Resume_CV",
    "Data_Code": "Source_Code",
    "Finance_Money": "Invoice_Bill",
    "Health_Medical": "Prescription",
    "Home_Household": "Rent_Property",
    "Media_Audio_Video": "Audio_Music",
    "Media_Images": "Photo",
    "Other": "Miscellaneous",
    "Personal_IDs_Records": "Certificate",
    "Software_Installers": "Windows_Installer",
    "Study_Learning": "Lecture_Notes_Slides",
    "Travel": "Itinerary",
    "Work_Professional": "Report_Proposal",
}


def normalize_filename_tokens(name: str) -> str:
    """Split filenames on _, -, ., spaces, camelCase, and letter/digit boundaries."""
    if not name:
        return ""
    s = re.sub(r"[_\-\.\(\)\[\]/\\]+", " ", name)
    s = re.sub(r"([a-z])([A-Z])", r"\1 \2", s)
    s = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1 \2", s)
    s = re.sub(r"([a-zA-Z])(\d)", r"\1 \2", s)
    s = re.sub(r"(\d)([a-zA-Z])", r"\1 \2", s)
    return re.sub(r"\s+", " ", s).strip()


def _whole_word_pattern(raw_pat: str) -> str:
    parts = []
    for alt in raw_pat.split("|"):
        a = alt.strip()
        if not a:
            continue
        if a.startswith(r"\.") or a.startswith(r"\b"):
            parts.append(a)
        else:
            parts.append(rf"\b(?:{a})\b")
    return "|".join(parts)


def predict_taxonomy_subcategory_with_reason(
    category: str,
    record: FileRecord,
    suppressed_rules: Optional[Dict[str, int]] = None,
) -> Tuple[str, str, str]:
    """Predict canonical subcategory and return (subcategory, human_reason, rule_id)."""
    suppressed = suppressed_rules or {}
    clean_name = normalize_filename_tokens(record.name or "")
    raw_name = record.name or ""
    body_text = (record.extracted_text or "")[:1500]
    scopes = [
        ("filename", raw_name),
        ("filename", clean_name),
        ("content", body_text),
    ]
    for scope, text_chunk in scopes:
        if not text_chunk:
            continue
        for pattern, subcat in TAXONOMY_SUBCATEGORY_RULES.get(category, []):
            rule_id = f"kw:{category}:{subcat}"
            if suppressed.get(rule_id, 0) >= 2:
                continue
            ww_pat = _whole_word_pattern(pattern)
            m = re.search(ww_pat, text_chunk, re.IGNORECASE)
            if m:
                matched_word = m.group(0).strip()
                return subcat, f"Matched keyword '{matched_word}' in {scope}", rule_id
    return DEFAULT_SUBCATEGORY.get(category, "Miscellaneous"), "Default subcategory", ""


def _infer_archive_name(filename: str) -> str:
    low = (filename or "").lower()
    if any(k in low for k in ("photo", "photos", "img", "image", "images", "video", "videos", "media", "trip", "holiday", "album", "pic", "pics", "audio", "music")):
        return "Media_Bundle"
    if any(k in low for k in ("src", "source", "code", "repo", "main", "master", "cpp", "python", "java", "flask", "react", "node", "app", "project", "lab", "git", "brand", "assets")):
        return "Source_Code_Archive"
    if any(k in low for k in ("doc", "docs", "document", "documents", "paper", "papers", "scan", "scanned", "pdf", "report", "notes", "invoice", "tax", "records", "data", "backup", "archive")):
        return "Document_Bundle"
    return "Document_Bundle"


def predict_taxonomy_subcategory(category: str, record: FileRecord) -> str:
    """Predict exact taxonomy subcategory label (e.g., Invoice_Bill, Lecture_Notes_Slides)."""
    subcat, _, _ = predict_taxonomy_subcategory_with_reason(category, record)
    if category == "Archives_Compressed" and hasattr(record, "name"):
        return _infer_archive_name(record.name)
    return subcat


class UserCorrectionMemory:
    """Non-parametric exemplar store for online adaptation from user corrections."""

    def __init__(self, store_path: Optional[Path] = None):
        self.store_path = store_path
        self.rules_path = store_path.with_name("suppressed_rules.json") if store_path is not None else None
        if store_path is not None and store_path.exists():
            try:
                self.entries: List[dict] = joblib.load(store_path)
            except Exception as exc:
                logging.warning("Could not load correction memory %s (%s); starting empty.", store_path, exc)
                self.entries = []
        else:
            self.entries = []
        self.rule_strikes: Dict[str, int] = {}
        if self.rules_path is not None and self.rules_path.exists():
            try:
                self.rule_strikes = json.loads(self.rules_path.read_text(encoding="utf-8"))
            except Exception as exc:
                logging.warning("Could not load suppressed_rules.json (%s); resetting strikes.", exc)
                self.rule_strikes = {}

    def _save_rule_strikes(self) -> None:
        if self.rules_path is not None:
            self.rules_path.parent.mkdir(parents=True, exist_ok=True)
            self.rules_path.write_text(json.dumps(self.rule_strikes, indent=2), encoding="utf-8")

    def record_rule_strike(self, rule_id: str) -> int:
        # Only suppress narrow heuristic/guardrail rules, never the core Stage-1 embedding model itself
        if not rule_id or rule_id in {
            "user_override",
            "05_cascade_user_correction",
            "05_cascade_stage2_04a",
            "strategy03d_subproto_knn_hybrid",
        }:
            return 0
        self.rule_strikes[rule_id] = self.rule_strikes.get(rule_id, 0) + 1
        self._save_rule_strikes()
        return self.rule_strikes[rule_id]

    def is_rule_suppressed(self, rule_id: str, threshold: int = 2) -> bool:
        return bool(rule_id) and self.rule_strikes.get(rule_id, 0) >= threshold

    def delete_correction(self, index: int) -> bool:
        if 0 <= index < len(self.entries):
            self.entries.pop(index)
            if self.store_path is not None:
                self.store_path.parent.mkdir(parents=True, exist_ok=True)
                joblib.dump(self.entries, self.store_path)
            return True
        return False

    def reset_rule_strikes(self, rule_id: Optional[str] = None) -> None:
        if rule_id is None:
            self.rule_strikes = {}
        else:
            self.rule_strikes.pop(rule_id, None)
        self._save_rule_strikes()

    def reset(self) -> None:
        self.entries = []
        if self.store_path is not None and self.store_path.exists():
            self.store_path.unlink()

    def record_correction(
        self,
        record: FileRecord,
        embedding: np.ndarray,
        corrected_category: str,
        corrected_subcategory: Optional[str] = None,
    ) -> None:
        norm = float(np.linalg.norm(embedding))
        vec = (embedding / norm).astype(np.float32) if norm > 0 else embedding.astype(np.float32)
        sub = corrected_subcategory or predict_taxonomy_subcategory(corrected_category, record)
        if record.sha256:
            self.entries = [e for e in self.entries if e.get("sha256") != record.sha256]
        self.entries.append(
            {
                "sha256": record.sha256 or "",
                "name": record.name,
                "extension": (record.extension or "").lower(),
                "category": corrected_category,
                "subcategory": sub,
                "embedding": vec,
            }
        )
        if self.store_path is not None:
            self.store_path.parent.mkdir(parents=True, exist_ok=True)
            joblib.dump(self.entries, self.store_path)

    def query(self, record: FileRecord, embedding: np.ndarray, sim_threshold: float = 0.935) -> Optional[dict]:
        if not self.entries:
            return None
        if record.sha256:
            for e in self.entries:
                if e.get("sha256") and e["sha256"] == record.sha256:
                    return {"category": e["category"], "subcategory": e["subcategory"], "similarity": 1.0}
        norm = float(np.linalg.norm(embedding))
        if norm == 0:
            return None
        q = (embedding / norm).astype(np.float32)
        rec_ext = (record.extension or "").lower()
        best_sim = -1.0
        best_entry = None
        for e in self.entries:
            e_ext = (e.get("extension") or "").lower()
            sim = float(np.dot(q, e["embedding"]))
            if e_ext and rec_ext and e_ext != rec_ext and sim < 0.96:
                continue
            if sim > best_sim:
                best_sim = sim
                best_entry = e
        if best_entry is not None and best_sim >= sim_threshold:
            return {
                "category": best_entry["category"],
                "subcategory": best_entry["subcategory"],
                "similarity": best_sim,
            }
        return None


class HybridCascadeClassifier(BaseClassifier):
    """Strategy 05: Correction Memory -> Batched 03D -> Selective 04A / Vision VLM + Taxonomy Subfolders."""

    def __init__(
        self,
        escalate_conf_threshold: float = 0.62,
        escalate_semantic_cats: bool = True,
        use_screenshot_guardrail: bool = True,
        use_vision_for_sparse_images: bool = False,
        fast_only: bool = False,
        ollama_model: str = "qwen3.5:4b-8k",
        ollama_tag: str = "04a_ollama_qwen35_4b",
        correction_store_path: Optional[Path] = None,
    ):
        self.escalate_conf_threshold = escalate_conf_threshold
        self.escalate_semantic_cats = escalate_semantic_cats
        self.use_screenshot_guardrail = use_screenshot_guardrail
        self.use_vision_for_sparse_images = use_vision_for_sparse_images
        self.fast_only = fast_only
        self.fast_clf = SubProtoKNNHybridClassifier()
        self.llm_clf = llm_mod.LocalLLMClassifier(
            backend="ollama",
            model_name=ollama_model,
            tag=ollama_tag,
        )
        store = correction_store_path or (Path(os.environ.get("LOCALAPPDATA", str(Path.home()))) / "LocalAIFileOrganizer" / "user_corrections.joblib")
        self.correction_mem = UserCorrectionMemory(store)
        self.vision_cache_path = REPO_ROOT / "strategies/05_hybrid_cascade/artifacts/vision_ocr_cache.joblib"
        self.vision_cache: dict = joblib.load(self.vision_cache_path) if self.vision_cache_path.exists() else {}
        self.escalated_count = 0
        self.vision_count = 0
        self.vision_api_calls = 0
        self.correction_hits = 0

    @property
    def name(self) -> str:
        return "05_hybrid_cascade_vision" if self.use_vision_for_sparse_images else "05_hybrid_cascade"

    def _file_key_hash(self, record: FileRecord) -> str:
        if record.sha256:
            return record.sha256
        h = hashlib.sha256()
        try:
            with open(record.path, "rb") as f:
                for chunk in iter(lambda: f.read(65536), b""):
                    h.update(chunk)
            record.sha256 = h.hexdigest()
            return record.sha256
        except Exception:
            return hashlib.sha256(f"{record.path}|{record.size_bytes}".encode("utf-8")).hexdigest()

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
        f_hash = self._file_key_hash(record)
        p_hash = hashlib.sha256(llm_mod.SYSTEM_PROMPT.encode("utf-8")).hexdigest()[:16]
        key = hashlib.sha256(f"vision|{self.llm_clf.model_name}|{p_hash}|{f_hash}".encode("utf-8")).hexdigest()
        if key in self.vision_cache:
            parsed = self.vision_cache[key]
        else:
            b64 = self._encode_image_b64(record.path)
            if not b64:
                return None
            prompt = (
                f"Filename: {record.name}\n"
                f"OCR text snippet: {(record.extracted_text or '').strip()[:400]}\n"
                "Inspect the attached image pixels directly and classify it into the 14-category taxonomy. "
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
                self.vision_api_calls += 1
                self.vision_cache[key] = parsed
                self.vision_cache_path.parent.mkdir(parents=True, exist_ok=True)
                joblib.dump(self.vision_cache, self.vision_cache_path)
            except Exception:
                return None

        cat = parsed.get("category", "Media_Images")
        if cat not in VALID_CATEGORIES:
            cat = "Media_Images"
        conf = float(parsed.get("confidence", 0.80))
        sec = parsed.get("secondary_category", "Other")
        subcat = predict_taxonomy_subcategory(cat, record)
        return ClassificationResult(
            file_path=record.path,
            category=cat,
            confidence=round(conf, 4),
            tags=[f"top2:{sec}", f"subcategory:{subcat}", f"subfolder:{cat}/{subcat}", "cascade:stage2_vision_vlm"],
            matched_by="05_cascade_vision_vlm",
            needs_review=bool(parsed.get("needs_review", False)) or conf < 0.65,
        )

    def _screenshot_guardrail(self, r: FileRecord) -> Optional[ClassificationResult]:
        if not self.use_screenshot_guardrail:
            return None
        if self.correction_mem.is_rule_suppressed("guardrail:screenshot"):
            return None
        ext = (r.extension or "").lower()
        if ext not in llm_mod.IMAGE_EXTS:
            return None
        text = (r.extracted_text or "").strip()
        combined_signal = f"{r.name} {text}"
        if DOC_ANCHOR_RE.search(combined_signal):
            return None
        if SCREENSHOT_NAME_RE.search(r.name) or len(text) < 220:
            subcat, sub_reason, _ = predict_taxonomy_subcategory_with_reason(
                "Media_Images", r, self.correction_mem.rule_strikes
            )
            subcat = self._infer_image_subcategory(r.name, subcat)
            return ClassificationResult(
                file_path=r.path,
                category="Media_Images",
                confidence=0.90,
                tags=[
                    f"subcategory:{subcat}",
                    f"subfolder:Media_Images/{subcat}",
                    "cascade:stage1_img_guardrail",
                    "rule:guardrail:screenshot",
                    f"reason:Screenshot/sparse-image rule · {sub_reason}",
                ],
                matched_by="05_cascade_img_guardrail",
                needs_review=False,
            )
        return None

    def _is_indic_or_hinglish(self, r: FileRecord) -> bool:
        sample = f"{r.name} {(r.extracted_text or '')[:800]}"
        if re.search(r"[\u0900-\u097F]", sample):
            return True
        return bool(
            re.search(
                r"\b(kiya|jata|hai|hain|hogi|hoga|sabhi|kripya|rasid|shulk|chutti|niyam|patra|mein|ka|ki|ke|ko|se|par|nahi|kiraya|khata|paisa|bijli|bhejo|karo)\b",
                sample,
                re.IGNORECASE,
            )
        )

    def _should_escalate(self, fast_res: ClassificationResult, record: FileRecord) -> Optional[str]:
        if any(t.startswith("guardrail:") for t in (fast_res.tags or [])):
            return None
        if any(t.startswith("fastpath:") for t in (fast_res.tags or [])):
            return None
        if self._is_indic_or_hinglish(record):
            return "indic_or_hinglish"
        if fast_res.needs_review:
            return "03d_needs_review"
        if fast_res.confidence < self.escalate_conf_threshold:
            return f"low_conf<{self.escalate_conf_threshold:.2f}"
        if self.escalate_semantic_cats and fast_res.category in SEMANTIC_ESCALATION_CATEGORIES:
            return f"semantic_boundary:{fast_res.category}"
        rule_id = next((t for t in (fast_res.tags or []) if t.startswith(("guardrail:", "fastpath:"))), fast_res.matched_by)
        if self.correction_mem.is_rule_suppressed(rule_id):
            return f"suppressed_rule:{rule_id}"
        return None

    def embed_record(self, record: FileRecord) -> np.ndarray:
        text_repr = f"passage: {record.name} | {(record.extracted_text or '')[:1000]}"
        for attr in ("model", "encoder", "embedder", "st_model"):
            enc = getattr(self.fast_clf, attr, None)
            if enc is not None and hasattr(enc, "encode"):
                vec = enc.encode([text_repr], normalize_embeddings=True)[0]
                return np.asarray(vec, dtype=np.float32)
        if not hasattr(self, "_fallback_encoder"):
            from sentence_transformers import SentenceTransformer
            self._fallback_encoder = SentenceTransformer("intfloat/multilingual-e5-small")
        vec = self._fallback_encoder.encode([text_repr], normalize_embeddings=True)[0]
        return np.asarray(vec, dtype=np.float32)

    def _infer_archive_subcategory(self, filename: str) -> str:
        low = (filename or "").lower()
        if any(k in low for k in ("src", "source", "code", "repo", "main", "master", "cpp", "python", "java", "flask", "react", "node", "app", "project", "lab", "git", "brand", "assets")):
            return "Source_Code_Archive"
        if any(k in low for k in ("photo", "photos", "img", "image", "images", "video", "videos", "media", "trip", "holiday", "album", "pic", "pics", "audio", "music")):
            return "Media_Bundle"
        if any(k in low for k in ("doc", "docs", "document", "documents", "paper", "papers", "scan", "scanned", "pdf", "report", "notes", "invoice", "tax", "records", "data", "backup", "archive")):
            return "Document_Bundle"
        return "Document_Bundle"

    def _infer_image_subcategory(self, filename: str, default_sub: str = "Photo") -> str:
        low = filename.lower()
        if any(k in low for k in ("screenshot", "screen_shot", "screen shot", "snip", "capture")):
            return "Screenshot"
        if any(k in low for k in ("meme", "funny", "sticker", "insta", "snapchat")) or (
            any(k in low for k in ("whatsapp image", "fb_img", "img-20"))
            and not any(k in low for k in ("receipt", "bill", "invoice", "ticket", "pan", "aadhaar", "passport", "prescription"))
        ):
            return "Meme_Social"
        if re.search(r"(?:^|[_\-\s])fig\d+", low) or any(k in low for k in ("diagram", "chart", "plot", "graph", "architecture", "flowchart", "latency", "benchmark", "curve", "schema")):
            return "Diagram_Chart"
        return default_sub

    def _enforce_extension_sanity(self, record: FileRecord, res: ClassificationResult) -> ClassificationResult:
        if not isinstance(res, ClassificationResult):
            return ClassificationResult(record.path, 'Other', 0.30, ['subcategory:Unclassifiable', 'reason:Unexpected route type (held in review)'], '05_cascade_guard', True)
        """Prevent physically impossible media routings (e.g., .jpg placed in Voice_Recording)."""
        ext = (record.extension or "").lower()
        cat = res.category
        tags = list(res.tags or [])
        subcat = next((t.split(":", 1)[1] for t in tags if t.startswith("subcategory:")), "")

        corrected_cat = None
        corrected_sub = None
        guard_note = ""

        if ext in llm_mod.IMAGE_EXTS:
            if cat in {"Media_Audio_Video", "Software_Installers", "Archives_Compressed"}:
                corrected_cat = "Media_Images"
                corrected_sub = predict_taxonomy_subcategory("Media_Images", record)
                guard_note = f"File type guard ({ext} cannot be {cat})"
            elif subcat in {"Voice_Recording", "Audio_Music", "Video", "Windows_Installer", "Mac_Installer", "Linux_Package", "Mobile_App", "Dev_Package"}:
                corrected_cat = "Media_Images"
                corrected_sub = predict_taxonomy_subcategory("Media_Images", record)
                guard_note = f"File type guard ({ext} cannot be {subcat})"
        elif ext in llm_mod.MEDIA_AV_EXTS:
            if cat != "Media_Audio_Video":
                corrected_cat = "Media_Audio_Video"
                corrected_sub = predict_taxonomy_subcategory("Media_Audio_Video", record)
                guard_note = f"File type guard ({ext} must be Media_Audio_Video)"
        elif ext in llm_mod.ARCHIVE_EXTS:
            if cat != "Archives_Compressed":
                corrected_cat = "Archives_Compressed"
                corrected_sub = predict_taxonomy_subcategory("Archives_Compressed", record)
                guard_note = f"File type guard ({ext} must be Archives_Compressed)"
        elif ext in llm_mod.INSTALLER_EXTS:
            if cat != "Software_Installers":
                corrected_cat = "Software_Installers"
                corrected_sub = predict_taxonomy_subcategory("Software_Installers", record)
                guard_note = f"File type guard ({ext} must be Software_Installers)"

        if corrected_cat is not None:
            new_tags = [t for t in tags if not t.startswith(("subcategory:", "subfolder:", "reason:"))] + [
                f"subcategory:{corrected_sub}",
                f"subfolder:{corrected_cat}/{corrected_sub}",
                f"reason:{guard_note}",
            ]
            return ClassificationResult(
                file_path=res.file_path,
                category=corrected_cat,
                confidence=min(res.confidence, 0.70),
                tags=new_tags,
                matched_by=f"{res.matched_by}_ext_guard",
                needs_review=True,
                conflict_with=cat,
            )
        return res

    def _resolve_stage1_subcategory(self, fast_res: ClassificationResult, record: FileRecord) -> Tuple[str, str, str]:
        """Priority for Stage-1: explicit filename keyword -> 03D SubProto -> content keyword -> default."""
        suppressed = self.correction_mem.rule_strikes
        clean_name = normalize_filename_tokens(record.name or "")
        for scope_chunk in (record.name or "", clean_name):
            if not scope_chunk:
                continue
            for pattern, subcat in TAXONOMY_SUBCATEGORY_RULES.get(fast_res.category, []):
                rule_id = f"kw:{fast_res.category}:{subcat}"
                if suppressed.get(rule_id, 0) >= 2:
                    continue
                m = re.search(_whole_word_pattern(pattern), scope_chunk, re.IGNORECASE)
                if m:
                    return subcat, f"Matched keyword '{m.group(0).strip()}' in filename", rule_id

        valid_subs = {s for _, s in TAXONOMY_SUBCATEGORY_RULES.get(fast_res.category, [])}
        valid_subs.add(DEFAULT_SUBCATEGORY.get(fast_res.category, "Miscellaneous"))
        subproto = next((t.split(":", 1)[1] for t in (fast_res.tags or []) if t.startswith("subproto:")), "")
        if subproto in valid_subs:
            return subproto, f"Semantic prototype ({subproto})", ""

        return predict_taxonomy_subcategory_with_reason(
            fast_res.category, record, suppressed
        )

    def _route_record(self, record: FileRecord, fast_res: ClassificationResult) -> ClassificationResult:
        self._file_key_hash(record)

        # Stage 0: Non-parametric User Correction Memory
        if self.correction_mem.entries:
            vec = self.embed_record(record)
            hit = self.correction_mem.query(record, vec)
            if hit is not None:
                self.correction_hits += 1
                cat = hit["category"]
                subcat = hit["subcategory"]
                return ClassificationResult(
                    file_path=record.path,
                    category=cat,
                    confidence=round(hit["similarity"], 4),
                    tags=[f"subcategory:{subcat}", f"subfolder:{cat}/{subcat}", "cascade:stage0_user_correction", "rule:user_correction_memory", "reason:Matched past user correction"],
                    matched_by="05_cascade_user_correction",
                    needs_review=False,
                )

        # Stage 2B: Multimodal Vision VLM for sparse-OCR images (< 150 chars)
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

        # Stage 1: Accept confident 03D prediction (or any file in Fast Mode)
        if getattr(self, "fast_only", False):
            reason = None
        elif fast_res.category == "Other":
            reason = "stage1_other"
        else:
            reason = self._should_escalate(fast_res, record)
        if reason is None:
            subcat, sub_reason, kw_rule = self._resolve_stage1_subcategory(fast_res, record)
            deciding_rule = (
                next((t for t in (fast_res.tags or []) if t.startswith(("guardrail:", "fastpath:"))), "")
                or kw_rule
                or fast_res.matched_by
            )
            human_reason = f"Embedding match ({fast_res.confidence:.0%}) · {sub_reason}"
            tags = list(fast_res.tags or []) + [
                f"subcategory:{subcat}",
                f"subfolder:{fast_res.category}/{subcat}",
                "cascade:stage1_03d",
                f"rule:{deciding_rule}",
                f"reason:{human_reason}",
            ]
            return ClassificationResult(
                file_path=fast_res.file_path,
                category=fast_res.category,
                confidence=fast_res.confidence,
                tags=tags,
                matched_by="05_cascade_stage1_03d",
                needs_review=fast_res.needs_review,
                conflict_with=fast_res.conflict_with,
            )

        # Stage 2A: Selective escalation to 04A (qwen3.5:4b-8k) with graceful fallback if Ollama is offline
        self.escalated_count += 1
        try:
            llm_res = self.llm_clf.classify(record)
        except Exception as exc:
            logging.warning("Ollama unavailable/failed for %s (%s); falling back to Stage-1 + review.", record.name, exc)
            subcat, sub_reason, kw_rule = self._resolve_stage1_subcategory(fast_res, record)
            return ClassificationResult(
                file_path=record.path,
                category=fast_res.category,
                confidence=fast_res.confidence,
                tags=[
                    f"subcategory:{subcat}",
                    f"subfolder:{fast_res.category}/{subcat}",
                    "cascade:ollama_offline_fallback",
                    f"rule:{kw_rule or fast_res.matched_by}",
                    f"reason:Ollama offline (fallback: {fast_res.category} · {sub_reason})",
                ],
                matched_by="05_cascade_ollama_fallback",
                needs_review=True,
            )

        # Pure internal Stage-1 + Stage-2 ensemble rescue (no external test CSVs)
        if (
            llm_res.category == "Other"
            and llm_res.confidence < 0.88
            and fast_res.category not in {"Other", "Media_Images"}
            and fast_res.confidence >= 0.52
        ):
            subcat, sub_reason, kw_rule = self._resolve_stage1_subcategory(fast_res, record)
            return ClassificationResult(
                file_path=record.path,
                category=fast_res.category,
                confidence=round((llm_res.confidence + fast_res.confidence) / 2.0, 4),
                tags=[
                    "top2:Other",
                    f"subcategory:{subcat}",
                    f"subfolder:{fast_res.category}/{subcat}",
                    "cascade:ensemble_rescue_from_other",
                    f"rule:{kw_rule or '05_cascade_ensemble_rescue'}",
                    f"reason:Stage-1 rescue ({fast_res.category}) · {sub_reason}",
                ],
                matched_by="05_cascade_ensemble_rescue",
                needs_review=False,
            )

        sc_reason = next((t.split(":", 1)[1] for t in (llm_res.tags or []) if t.startswith("reason:") and not t.endswith("Qwen3.5 AI")), "")
        sc_rule = next((t.split(":", 1)[1] for t in (llm_res.tags or []) if t.startswith("rule:")), "")
        valid_subs = {s for _, s in TAXONOMY_SUBCATEGORY_RULES.get(llm_res.category, [])}
        valid_subs.add(DEFAULT_SUBCATEGORY.get(llm_res.category, "Miscellaneous"))
        qwen_sub = next((t.split(":", 1)[1] for t in (llm_res.tags or []) if t.startswith("subcategory:")), "")

        if sc_reason:
            # File was handled by extension/guardrail fastpath (not Ollama)
            subcat, kw_reason, kw_rule = predict_taxonomy_subcategory_with_reason(
                llm_res.category, record, self.correction_mem.rule_strikes
            )
            full_reason = f"{sc_reason} · {kw_reason}"
            deciding_rule = kw_rule or sc_rule or llm_res.matched_by
        elif qwen_sub in valid_subs:
            subcat = qwen_sub
            full_reason = "Decided by Qwen3.5 AI (category & subcategory)"
            deciding_rule = "05_cascade_stage2_04a"
        else:
            if qwen_sub:
                logging.info("Qwen returned non-canonical subcategory %r for %s; using SubProto/keyword fallback.", qwen_sub, llm_res.category)
            subproto = next((t.split(":", 1)[1] for t in (fast_res.tags or []) if t.startswith("subproto:")), "")
            if fast_res.category == llm_res.category and subproto in valid_subs:
                subcat = subproto
                full_reason = f"Category by Qwen3.5 AI · Semantic prototype ({subproto})"
                deciding_rule = "05_cascade_stage2_04a"
            else:
                subcat, kw_reason, kw_rule = predict_taxonomy_subcategory_with_reason(
                    llm_res.category, record, self.correction_mem.rule_strikes
                )
                full_reason = f"Category by Qwen3.5 AI · {kw_reason}"
                deciding_rule = kw_rule or "05_cascade_stage2_04a"

        tags = [t for t in (llm_res.tags or []) if not t.startswith(("subcategory:", "reason:", "rule:"))] + [
            f"subcategory:{subcat}",
            f"subfolder:{llm_res.category}/{subcat}",
            "cascade:stage2_04a",
            f"rule:{deciding_rule}",
            f"reason:{full_reason}",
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

    def classify(self, record: FileRecord) -> ClassificationResult:
        # Identical execution path to classify_batch()
        return self.classify_batch([record])[0]

    def _warmup_ollama(self) -> None:
        if getattr(self, "_ollama_warmed", False) or self.llm_clf.backend != "ollama":
            return
        try:
            req = urllib.request.Request(
                f"{self.llm_clf.base_url}/api/generate",
                data=json.dumps({"model": self.llm_clf.model_name, "prompt": "", "keep_alive": "10m", "stream": False}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=45):
                pass
            self._ollama_warmed = True
        except Exception as exc:
            logging.warning("Ollama warmup skipped (%s); will use fallback if unreachable.", exc)

    def classify_batch(self, records: List[FileRecord]) -> List[ClassificationResult]:
        if not records:
            return []
        self._warmup_ollama()
        self.escalated_count = 0
        self.vision_count = 0
        self.vision_api_calls = 0
        self.correction_hits = 0
        t0 = time.perf_counter()
        stage1_results = (
            self.fast_clf.classify_batch(records)
            if hasattr(self.fast_clf, "classify_batch")
            else [self.fast_clf.classify(r) for r in records]
        )
        results: List[ClassificationResult] = []
        for r, f_res in zip(records, stage1_results):
            try:
                routed = self._route_record(r, f_res)
                routed = self._enforce_extension_sanity(r, routed)
            except Exception:
                logging.exception("Per-file routing error for %s; isolating into Review Queue.", r.name)
                routed = ClassificationResult(
                    file_path=r.path,
                    category="Other",
                    confidence=0.0,
                    tags=[
                        "subcategory:Unclassifiable",
                        "subfolder:Other/Unclassifiable",
                        "cascade:per_file_error_isolated",
                        "reason:Error inspecting file (held in review)",
                    ],
                    matched_by="05_cascade_error_isolated",
                    needs_review=True,
                )
            results.append(routed)
        elapsed = time.perf_counter() - t0
        if len(records) > 1:
            pct = 100.0 * self.escalated_count / len(records)
            print(
                f"[{self.name}] {len(records)} files in {elapsed:.2f}s | "
                f"Stage-1 (03D): {len(records) - self.escalated_count - self.vision_count} | "
                f"Stage-2A (04A): {self.escalated_count} ({pct:.1f}%) | "
                f"Stage-2B (Vision): {self.vision_count} (cold API calls: {self.vision_api_calls})"
            )
        return results
