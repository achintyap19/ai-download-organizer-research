from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from shared.base_classifier import BaseClassifier
from shared.models import ClassificationResult, FileRecord

TAXONOMY_CATEGORIES: List[str] = [
    "Study_Learning",
    "Work_Professional",
    "Career_Jobs",
    "Finance_Money",
    "Personal_IDs_Records",
    "Travel",
    "Health_Medical",
    "Home_Household",
    "Software_Installers",
    "Archives_Compressed",
    "Media_Images",
    "Media_Audio_Video",
    "Data_Code",
    "Other",
]

TEMP_EXTS = {".crdownload", ".part", ".tmp", ".download"}
INSTALLER_EXTS = {".exe", ".msi", ".msix", ".deb", ".rpm", ".appimage", ".dmg", ".pkg", ".apk", ".whl", ".jar", ".vsix"}
ARCHIVE_EXTS = {".zip", ".rar", ".7z", ".tar", ".gz", ".tgz", ".xz", ".bz2"}
MEDIA_AV_EXTS = {".mp4", ".mkv", ".avi", ".mov", ".webm", ".wmv", ".mp3", ".wav", ".flac", ".m4a", ".ogg", ".aac", ".opus"}
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".gif", ".webp", ".bmp", ".svg", ".heic"}

SYSTEM_PROMPT = """You are a precise file-organization classifier for a user's Downloads folder.
Classify each file into EXACTLY ONE primary category from this 14-category taxonomy:
- Study_Learning: university/school lectures, notes, textbooks, homework, assignments, exam papers, academic research papers, marksheets, grade transcripts, syllabi.
- Work_Professional: client project proposals, statements of work (SOW), commercial quotations, NDAs, vendor contracts, meeting minutes (MoM), company SOPs, HR policies, pitch decks, product roadmaps, business whitepapers, office memos.
- Career_Jobs: personal CVs/resumes, cover letters, job offer/appointment letters, experience/relieving letters, job descriptions, interview schedules.
- Finance_Money: tax invoices, GST bills, purchase receipts, bank/credit card statements, UPI/NEFT receipts, ITR/Form 16, salary payslips, loan/EMI schedules, utility bills (electricity/internet/mobile), insurance premium receipts.
- Personal_IDs_Records: government ID cards (Aadhaar, PAN, passport, driving licence, voter ID), vehicle registration (RC) and PUC certificates, birth/marriage/domicile certificates, notarized affidavits.
- Travel: flight e-tickets, boarding passes, IRCTC train/bus tickets, hotel bookings, travel itineraries, visas, travel insurance.
- Health_Medical: pathology/blood lab reports, MRI/CT/X-ray radiology reports, doctor prescriptions (Rx), hospital discharge summaries, vaccination certificates, health insurance TPA claims, workout/gym routines, fitness plans, and diet/nutrition plans.
- Home_Household: residential rent/lease agreements, appliance user manuals & warranties, housing society/RWA notices, municipal property tax, school parent circulars/PTM/report cards, cooking recipes, household checklists.
- Software_Installers: OS installers and setup packages (.exe, .msi, .dmg, .pkg, .deb, .apk, .whl, .jar).
- Archives_Compressed: compressed archive bundles (.zip, .rar, .7z, .tar.gz).
- Media_Images: standalone camera photos, wallpapers, screenshots, UI mockups, logos, icons without document purpose.
- Media_Audio_Video: video recordings, movies, audio tracks, podcasts, voice notes.
- Data_Code: structured datasets (.csv, .tsv, .parquet, .json), source code/config files (.py, .js, .java, .cpp, .sql, .yaml, .ipynb), and log files (.log), error logs, connection/runtime logs, or stack traces.
- Other: corrupted/unreadable files, password-protected files with no text, fonts, torrents, leisure fiction ebooks, or truly uncategorizable miscellaneous files (do NOT put .log/error logs or diet/fitness plans in Other or Home_Household).

Disambiguation rules:
1. Classify by document PURPOSE, not container format (e.g., a receipt photo or scanned ID is Finance_Money or Personal_IDs_Records, NOT Media_Images).
2. Distinguish Work_Professional (client proposals, SOWs, NDAs, internal memos, SOPs, pitch decks) from Finance_Money (invoices, bills, bank statements, payslips, tax filings) and Study_Learning (academic lectures, exams, research papers).
3. Support English, Hindi, and Hinglish text seamlessly.
4. Set needs_review=true if the file has no readable text and an uninformative filename, or if two categories are nearly tied.

Also pick the EXACT canonical subcategory from this 70-item list: Academic_Record, Assignment_Homework, Audio_Music, Backup_Other, Bank_Statement, Budget_Expense, Business_Correspondence, Certificate, Config, Contract_Agreement, Course_Admin, Cover_Letter, Dataset, Dev_Package, Diagram_Chart, Discharge_Summary, Document_Bundle, Exam_Paper, Experience_Relieving_Letter, Flight_Ticket, Government_ID, Graphic_Design, Health_Claim, Hobby_Recipe, Hotel_Booking, Insurance, Interview_Assessment, Investment_Loan, Invoice_Bill, Itinerary, Job_Description, Kids_School, Lab_Report, Lecture_Notes_Slides, Linux_Package, Mac_Installer, Manual_Warranty, Media_Bundle, Meeting_Notes, Meme_Social, Miscellaneous, Mobile_App, Notebook, Offer_Appointment_Letter, Photo, Policy_Handbook, Prescription, Presentation, Project_Plan_Tracker, Receipt_Payment, Rent_Property, Report_Proposal, Research_Paper, Resume_CV, Salary_Slip, Screenshot, Source_Code, Source_Code_Archive, Tax_Document, Textbook_Ebook, Train_Bus_Ticket, Unclassifiable, Utility_Bill, Vaccination_Record, Vehicle_Document, Video, Visa_Application, Voice_Recording, Wallpaper, Windows_Installer.
Return ONLY compact JSON with keys: {"category": str, "subcategory": str, "confidence": float, "secondary_category": str, "needs_review": bool}. Do not include explanations."""

JSON_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "category": {"type": "string", "enum": TAXONOMY_CATEGORIES},
        "subcategory": {"type": "string"},
        "confidence": {"type": "number"},
        "secondary_category": {"type": "string", "enum": TAXONOMY_CATEGORIES},
        "needs_review": {"type": "boolean"},
    },
    "required": ["category", "subcategory", "confidence", "secondary_category", "needs_review"],
    "additionalProperties": False,
}


def _infer_archive_subcategory_tag(filename: str) -> str:
    low = (filename or "").lower()
    if any(k in low for k in ("photo", "photos", "img", "image", "images", "video", "videos", "media", "trip", "holiday", "album", "pic", "pics", "audio", "music")):
        return "Media_Bundle"
    if any(k in low for k in ("src", "source", "code", "repo", "main", "master", "cpp", "python", "java", "flask", "react", "node", "app", "project", "lab", "git", "brand", "assets")):
        return "Source_Code_Archive"
    return "Document_Bundle"


def _build_user_prompt(r: FileRecord) -> str:
    text = re.sub(r"\s+", " ", (r.extracted_text or "")).strip()
    if len(text) > 2400:
        text_view = f"{text[:1600]} ... [TRUNCATED] ... {text[-800:]}"
    else:
        text_view = text or "[NO_EXTRACTED_TEXT]"

    return (
        f"Filename: {r.name}\n"
        f"Extension: {(r.extension or '').lower() or 'none'}\n"
        f"SizeBytes: {r.size_bytes}\n"
        f"ExtractionStatus: {r.extraction_status}\n"
        f"ExtractedText:\n{text_view}"
    )


def _extract_json_obj(raw: str) -> Dict[str, Any]:
    raw = raw.strip()
    raw = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", raw, flags=re.DOTALL)
        if m:
            try:
                return json.loads(m.group(0))
            except json.JSONDecodeError:
                pass
        cat_m = re.search(r'"category"\s*:\s*"([^"]+)"', raw)
        if cat_m:
            conf_m = re.search(r'"confidence"\s*:\s*([0-9.]+)', raw)
            sec_m = re.search(r'"secondary_category"\s*:\s*"([^"]+)"', raw)
            rev_m = re.search(r'"needs_review"\s*:\s*(true|false)', raw, re.I)
            return {
                "category": cat_m.group(1),
                "confidence": float(conf_m.group(1)) if conf_m else 0.70,
                "secondary_category": sec_m.group(1) if sec_m else "Other",
                "needs_review": (rev_m.group(1).lower() == "true") if rev_m else False,
            }
        raise


class LocalLLMClassifier(BaseClassifier):
    """Strategy 04: Constrained-JSON LLM/SLM classifier across Ollama, LM Studio, and Groq."""

    def __init__(
        self,
        backend: str = "ollama",
        model_name: str = "qwen3.5:4b-8k",
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        tag: str = "04a_ollama_qwen35_4b",
        conf_threshold: float = 0.65,
        timeout_sec: float = 35.0,
    ):
        self.backend = backend.lower().strip()
        self.model_name = model_name
        self.tag = tag
        self.conf_threshold = conf_threshold
        self.timeout_sec = timeout_sec

        if self.backend == "ollama":
            self.base_url = (base_url or os.getenv("OLLAMA_BASE_URL") or "http://127.0.0.1:11434").rstrip("/")
            self.api_key = ""
        elif self.backend == "lmstudio":
            self.base_url = (base_url or os.getenv("LMSTUDIO_BASE_URL") or "http://127.0.0.1:1234/v1").rstrip("/")
            self.api_key = api_key or "lm-studio"
        elif self.backend == "groq":
            self.base_url = (base_url or "https://api.groq.com/openai/v1").rstrip("/")
            self.api_key = api_key or os.getenv("GROQ_API_KEY") or ""
            if not self.api_key:
                raise RuntimeError("GROQ_API_KEY environment variable is required for backend='groq'.")
        else:
            raise ValueError(f"Unsupported backend: {backend}")

        self.cache_path = REPO_ROOT / f"strategies/04_local_llm/artifacts/cache_{self.tag}.joblib"
        self.cache: Dict[str, Dict[str, Any]] = {}
        if self.cache_path.exists():
            try:
                self.cache = joblib.load(self.cache_path)
            except Exception as exc:
                logging.warning("Failed to load LLM cache %s (%s); starting fresh.", self.cache_path, exc)
                self.cache = {}

    @property
    def name(self) -> str:
        return self.tag

    def _prompt_hash(self) -> str:
        return hashlib.sha256(SYSTEM_PROMPT.encode("utf-8")).hexdigest()[:16]

    def _legacy_cache_key(self, r: FileRecord) -> str:
        raw = f"{self.backend}|{self.model_name}|{r.sha256}|{r.name}|{(r.extracted_text or '')[:2500]}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def _cache_key(self, r: FileRecord) -> str:
        raw = f"{self.backend}|{self.model_name}|{self._prompt_hash()}|{r.sha256}|{r.name}|{(r.extracted_text or '')[:2500]}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def _save_cache(self) -> None:
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.cache, self.cache_path)

    def _call_llm(self, user_prompt: str) -> Dict[str, Any]:
        if self.backend == "ollama":
            url = f"{self.base_url}/api/chat"
            payload: Dict[str, Any] = {
                "model": self.model_name,
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
                "stream": False,
                "think": False,
                "format": JSON_SCHEMA,
                "keep_alive": "10m",
                "options": {"temperature": 0.0, "num_predict": 160},
            }
            headers = {"Content-Type": "application/json"}
        else:
            url = f"{self.base_url}/chat/completions"
            payload = {
                "model": self.model_name,
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
                "temperature": 0.0,
                "max_tokens": 512,
                "response_format": {"type": "json_object"},
            }
            headers = {
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
                "User-Agent": "ai-download-organizer-research/1.0",
            }

        body = json.dumps(payload).encode("utf-8")
        last_err: Optional[Exception] = None
        for attempt in range(3):
            try:
                req = urllib.request.Request(url, data=body, headers=headers, method="POST")
                with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                if self.backend == "ollama":
                    content = data["message"]["content"]
                else:
                    content = data["choices"][0]["message"]["content"]
                if self.backend == "groq":
                    time.sleep(2.1)
                return _extract_json_obj(content)
            except urllib.error.HTTPError as exc:
                err_body = ""
                try:
                    err_body = exc.read().decode("utf-8", errors="replace")[:300]
                except Exception:
                    pass
                last_err = RuntimeError(f"HTTP {exc.code}: {err_body or exc.reason}")
                wait = 15.0 * (attempt + 1) if exc.code == 429 else 2.0 * (attempt + 1)
                time.sleep(wait)
            except TimeoutError as exc:
                last_err = exc
                break
            except Exception as exc:
                last_err = exc
                if "timed out" in str(exc).lower():
                    break
                time.sleep(1.5 * (attempt + 1))
        raise RuntimeError(f"LLM call failed after 3 attempts ({self.backend}/{self.model_name}): {last_err}")

    def _short_circuit(self, r: FileRecord) -> Optional[ClassificationResult]:
        ext = (r.extension or "").lower()
        text_len = len((r.extracted_text or "").strip())

        if ext in TEMP_EXTS or r.size_bytes == 0:
            return ClassificationResult(
                file_path=r.path,
                category="Other",
                confidence=0.95,
                tags=["guardrail:empty_or_partial", "rule:guardrail:empty_or_partial", "reason:Empty or partial download file"],
                matched_by=f"{self.tag}_guardrail",
                needs_review=True,
            )
        if r.extraction_status == "PASSWORD_PROTECTED":
            return ClassificationResult(
                file_path=r.path,
                category="Other",
                confidence=0.25,
                tags=["guardrail:password_protected", "rule:guardrail:password_protected", "reason:Password-protected file (held for review)"],
                matched_by=f"{self.tag}_guardrail",
                needs_review=True,
            )
        if ext in INSTALLER_EXTS:
            return ClassificationResult(
                file_path=r.path,
                category="Software_Installers",
                confidence=0.99,
                tags=["fastpath:installer_ext", "rule:fastpath:installer_ext", "reason:Installer extension fastpath"],
                matched_by=f"{self.tag}_fastpath",
                needs_review=False,
            )
        if ext in ARCHIVE_EXTS:
            subcat = _infer_archive_subcategory_tag(r.name)
            return ClassificationResult(
                file_path=r.path,
                category="Archives_Compressed",
                confidence=0.99,
                tags=[
                    f"subcategory:{subcat}",
                    f"subfolder:Archives_Compressed/{subcat}",
                    "fastpath:archive_ext",
                    "rule:fastpath:archive_ext",
                    "reason:Archive extension fastpath",
                ],
                matched_by=f"{self.tag}_fastpath",
                needs_review=False,
            )
        if ext in MEDIA_AV_EXTS:
            return ClassificationResult(
                file_path=r.path,
                category="Media_Audio_Video",
                confidence=0.99,
                tags=["fastpath:media_av_ext", "rule:fastpath:media_av_ext", "reason:Audio/Video extension fastpath"],
                matched_by=f"{self.tag}_fastpath",
                needs_review=False,
            )
        if ext in IMAGE_EXTS and text_len < 15:
            return ClassificationResult(
                file_path=r.path,
                category="Media_Images",
                confidence=0.90,
                tags=["fastpath:image_no_ocr", "rule:fastpath:image_no_ocr", "reason:Image with sparse OCR text"],
                matched_by=f"{self.tag}_fastpath",
                needs_review=False,
            )
        return None

    def classify(self, record: FileRecord) -> ClassificationResult:
        sc = self._short_circuit(record)
        if sc is not None:
            return sc

        ck = self._cache_key(record)
        if ck not in self.cache:
            parsed = self._call_llm(_build_user_prompt(record))
            self.cache[ck] = parsed
            self._save_cache()

        obj = self.cache[ck]
        cat = obj.get("category", "Other")
        if cat not in TAXONOMY_CATEGORIES:
            cat = "Other"
        sec = obj.get("secondary_category", "Other")
        if sec not in TAXONOMY_CATEGORIES:
            sec = "Other"

        try:
            conf = float(obj.get("confidence", 0.5))
        except (TypeError, ValueError):
            conf = 0.5
        conf = max(0.0, min(1.0, conf))

        llm_review = bool(obj.get("needs_review", False))
        needs_review = llm_review or (conf < self.conf_threshold)

        return ClassificationResult(
            file_path=record.path,
            category=cat,
            confidence=round(conf, 4),
            tags=([f"subcategory:{obj['subcategory'].strip()}"] if str(obj.get("subcategory", "")).strip() else []) + [f"top2:{sec}", f"backend:{self.backend}", f"model:{self.model_name}", "reason:Decided by Qwen3.5 AI"],
            matched_by=self.tag,
            needs_review=needs_review,
            conflict_with=sec if needs_review and sec != cat else None,
        )

    def classify_batch(self, records: List[FileRecord]) -> List[ClassificationResult]:
        results: List[ClassificationResult] = []
        total = len(records)
        t0 = time.perf_counter()
        for idx, r in enumerate(records, start=1):
            results.append(self.classify(r))
            if idx % 50 == 0 or idx == total:
                elapsed = time.perf_counter() - t0
                print(f"[{self.tag}] {idx}/{total} files processed ({elapsed:.1f}s, cache={len(self.cache)})")
        self._save_cache()
        return results
