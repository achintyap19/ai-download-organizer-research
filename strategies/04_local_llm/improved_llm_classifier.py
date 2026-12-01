from __future__ import annotations

import re
import sys
import time
from pathlib import Path
from typing import List, Optional

import joblib

REPO_ROOT = Path(__file__).resolve().parents[2]
for p in (REPO_ROOT, REPO_ROOT / "strategies" / "04_local_llm"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from shared.models import ClassificationResult, FileRecord
import llm_classifier as base_mod

IMPROVED_SYSTEM_PROMPT = """You are a precise file-organization classifier for a user's Downloads folder.
Classify each file into EXACTLY ONE primary category from this 14-category taxonomy:
- Study_Learning: university/school lectures, notes, textbooks, homework, assignments, exam papers, academic research papers, college marksheets/transcripts, syllabi.
- Work_Professional: client project proposals, statements of work (SOW), commercial quotations/estimates, NDAs, vendor contracts, meeting minutes (MoM), company SOPs, HR policies, pitch decks, product roadmaps, business whitepapers, office memos.
- Career_Jobs: personal CVs/resumes, cover letters, job offer/appointment letters, experience/relieving letters, job descriptions, interview schedules.
- Finance_Money: issued tax invoices, GST bills, purchase/UPI/NEFT payment receipts, bank/credit card statements, ITR/Form 16, salary payslips, loan/EMI schedules, utility bills (electricity/internet/mobile), insurance premium receipts.
- Personal_IDs_Records: government ID cards (Aadhaar, PAN, passport, driving licence, voter ID), vehicle registration (RC) and PUC certificates, birth/marriage/domicile certificates, notarized affidavits.
- Travel: flight e-tickets, boarding passes, IRCTC train/bus tickets, hotel bookings, travel itineraries, visas, travel insurance.
- Health_Medical: pathology/blood lab reports, MRI/CT/X-ray radiology reports, doctor prescriptions (Rx), hospital discharge summaries, vaccination certificates, health insurance TPA claims.
- Home_Household: residential rent/lease agreements, appliance user manuals & warranties, housing society/RWA notices, municipal property tax, school parent circulars/PTM/school report cards, cooking recipes, household checklists.
- Software_Installers: OS installers and setup packages (.exe, .msi, .dmg, .pkg, .deb, .apk, .whl, .jar).
- Archives_Compressed: compressed archive bundles (.zip, .rar, .7z, .tar.gz).
- Media_Images: standalone camera photos, wallpapers, screenshots (including screenshots of code, terminals, chats, or web UIs), logos, icons without standalone document purpose.
- Media_Audio_Video: video recordings, movies, audio tracks, podcasts, voice notes.
- Data_Code: raw structured datasets (.csv, .tsv, .parquet, .json) and source code/config files (.py, .js, .java, .cpp, .sql, .yaml, .ipynb).
- Other: corrupted/unreadable files, password-protected files with no text, fonts, torrents, leisure fiction ebooks, or genuinely uncategorizable files.

Critical Disambiguation Rules:
1. NEVER predict "Other" if filename or OCR text has ANY recognizable domain cue (receipt, bill, UPI, invoice, ID, Aadhaar, PAN, lease, society, RWA, school, prescription, ticket, PNR, proposal, SOW, resume, lecture).
2. Work_Professional vs Finance_Money: Commercial proposals, SOWs, quotations, NDAs, and vendor agreements are Work_Professional. Issued tax invoices, paid receipts, bank statements, payslips, and utility bills are Finance_Money.
3. Home_Household vs Finance_Money / Study_Learning: Residential rent/lease agreements, housing society/RWA circulars, municipal property tax, appliance manuals/warranties, and school parent circulars/PTM notices are Home_Household (NOT Work_Professional, Finance_Money, or Study_Learning).
4. Screenshots & Photos: An image file (.png/.jpg/.webp) showing a code IDE, terminal, browser UI, or wallpaper is Media_Images (NOT Data_Code or Work_Professional) unless the OCR text is a clear scanned document (receipt, ID, prescription, ticket, certificate).
5. Support English, Hindi, and Hinglish seamlessly.

Few-Shot Examples:
- "COMMERCIAL_QUOTE_ERP.pdf" ("Prepared for Metro Retail. Scope of Work, deliverables, timeline 12 weeks") -> {"category":"Work_Professional","confidence":0.93,"secondary_category":"Finance_Money","needs_review":false}
- "RWA_Notice_Oct.txt" ("Sabhi residents ko inform kiya jata hai ki Sunday ko society water tank cleaning aur maintenance meeting hogi") -> {"category":"Home_Household","confidence":0.94,"secondary_category":"Other","needs_review":false}
- "IMG_20260911_scan.jpg" ("UPI Transaction ID 4281904812 Paid Rs 1,450 to Airtel Broadband Bill") -> {"category":"Finance_Money","confidence":0.95,"secondary_category":"Media_Images","needs_review":false}
- "Screenshot_2026-10-02_vscode.png" ("File Edit Selection View Go Run Terminal import pandas as pd def main():") -> {"category":"Media_Images","confidence":0.92,"secondary_category":"Data_Code","needs_review":false}

Return ONLY compact JSON with keys: {"category": str, "confidence": float, "secondary_category": str, "needs_review": bool}. Do not include explanations."""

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


class ImprovedLocalLLMClassifier(base_mod.LocalLLMClassifier):
    """Strategy 04A-v2: Few-shot + disambiguation prompt + image-OCR guardrail + 04A high-conf reuse."""

    def __init__(self, reuse_04a_conf: float = 0.88):
        # Swap module prompt cleanly before calling Ollama
        base_mod.SYSTEM_PROMPT = IMPROVED_SYSTEM_PROMPT
        super().__init__(
            backend="ollama",
            model_name="qwen3.5:4b-8k",
            tag="04a_v2_ollama_qwen35_4b",
            conf_threshold=0.65,
        )
        self.reuse_04a_conf = reuse_04a_conf
        old_cache_path = REPO_ROOT / "strategies/04_local_llm/artifacts/cache_04a_ollama_qwen35_4b.joblib"
        self.old_04a_cache = joblib.load(old_cache_path) if old_cache_path.exists() else {}

    def _old_04a_key(self, r: FileRecord) -> str:
        import hashlib
        raw = f"ollama|qwen3.5:4b-8k|{r.sha256}|{r.name}|{(r.extracted_text or '')[:2500]}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def _image_ocr_guardrail(self, r: FileRecord) -> Optional[ClassificationResult]:
        ext = (r.extension or "").lower()
        if ext not in base_mod.IMAGE_EXTS:
            return None
        text = (r.extracted_text or "").strip()
        # If it is an image file with noisy UI/code OCR and zero document anchors, keep it in Media_Images
        if not DOC_ANCHOR_RE.search(text) and (SCREENSHOT_NAME_RE.search(r.name) or len(text) < 220):
            return ClassificationResult(
                file_path=r.path,
                category="Media_Images",
                confidence=0.89,
                tags=["guardrail:non_doc_image_ocr"],
                matched_by=f"{self.tag}_img_guardrail",
                needs_review=False,
            )
        return None

    def classify(self, record: FileRecord) -> ClassificationResult:
        sc = self._short_circuit(record)
        if sc is not None:
            return sc

        img_guard = self._image_ocr_guardrail(record)
        if img_guard is not None:
            return img_guard

        # Reuse 04A's prediction when 04A was highly confident on a non-ambiguous category
        old_k = self._old_04a_key(record)
        if old_k in self.old_04a_cache:
            prev = self.old_04a_cache[old_k]
            prev_cat = prev.get("category", "Other")
            prev_conf = float(prev.get("confidence", 0.0))
            if (
                prev_conf >= self.reuse_04a_conf
                and not prev.get("needs_review", False)
                and prev_cat not in {"Other", "Data_Code", "Work_Professional", "Home_Household"}
            ):
                sec = prev.get("secondary_category", "Other")
                return ClassificationResult(
                    file_path=record.path,
                    category=prev_cat,
                    confidence=round(prev_conf, 4),
                    tags=[f"top2:{sec}", "reused:04a_high_conf"],
                    matched_by=f"{self.tag}_reused04a",
                    needs_review=False,
                )

        base_mod.SYSTEM_PROMPT = IMPROVED_SYSTEM_PROMPT
        return super().classify(record)
