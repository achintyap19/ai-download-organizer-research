from __future__ import annotations

import hashlib
import math
import os
import logging
import pickle
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import joblib
import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

torch.set_num_threads(max(1, os.cpu_count() or 4))

REPO_ROOT = Path(__file__).resolve().parents[2]
for p in (
    REPO_ROOT,
    REPO_ROOT / "strategies" / "02_ml_classification",
    REPO_ROOT / "strategies" / "03_dense_embeddings",
):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import __main__
from ml_classifier_v2 import PurposeFieldExtractor, PurposeFirstMLClassifier
__main__.PurposeFieldExtractor = PurposeFieldExtractor

from shared.base_classifier import BaseClassifier
from shared.models import ClassificationResult, FileRecord

MODEL_NAME = "intfloat/multilingual-e5-small"
EMB_CACHE_PATH = REPO_ROOT / "strategies/03_dense_embeddings/artifacts/e5_multiview_cache.joblib"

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

# Natural-language descriptions per subcategory (Guide recommendation #1)
SUBCATEGORY_PROTOTYPES: Dict[str, List[str]] = {
    "Study_Learning": [
        "University course lecture notes, presentation slides, textbook chapters, and academic study guides.",
        "Homework assignments, lab practical records, coding problem sets, and tutorial worksheets.",
        "Exam question papers, mid-term and end-semester answer keys, grading rubrics, and syllabus schedules.",
        "Academic research papers, literature reviews, thesis manuscripts, and conference proceedings with citations.",
        "Student marksheets, semester grade transcripts, CGPA scorecards, degree certificates, and exam admit cards.",
    ],
    "Work_Professional": [
        "Client project proposals, commercial quotations, statements of work (SOW), and enterprise RFP responses.",
        "Corporate contracts, non-disclosure agreements (NDA), master services agreements, and vendor SLAs.",
        "Minutes of meeting (MoM), project status reports, sprint retrospectives, and stakeholder action items.",
        "Company standard operating procedures (SOP), HR employee policies, compliance manuals, and internal office memos.",
        "Executive pitch decks, product roadmaps, business whitepapers, quarterly business reviews, and architecture decision records.",
    ],
    "Career_Jobs": [
        "Personal curriculum vitae (CV) or professional resume listing work experience, education, and technical skills.",
        "Job application cover letters addressed to hiring managers or recruitment teams.",
        "Employment offer letters, appointment letters, compensation CTC breakdowns, and internship selection letters.",
        "Experience certificates, relieving letters, and professional recommendation letters from former employers.",
        "Job descriptions, role qualification requirements, and candidate interview assessment schedules.",
    ],
    "Finance_Money": [
        "Tax invoices, GST bills, commercial purchase receipts, and e-commerce order payment confirmations.",
        "Bank account statements, credit card monthly statements, UPI transaction logs, and NEFT transfer receipts.",
        "Income tax returns (ITR), Form 16 TDS certificates, tax challans, and GST filing acknowledgments.",
        "Monthly employee salary slips, payslips with HRA and provident fund deductions, and loan EMI schedules.",
        "Utility bills for electricity, broadband internet, mobile postpaid, piped gas, and insurance premium receipts.",
    ],
    "Personal_IDs_Records": [
        "Government-issued identity cards including Aadhaar card, PAN card, passport, driving licence, and voter ID.",
        "Motor vehicle registration certificates (RC), chassis records, and pollution under control (PUC) certificates.",
        "Civil registry certificates including birth certificates, marriage certificates, domicile, and caste or income certificates.",
        "Notarized legal affidavits, power of attorney deeds, gazette notifications, and official identity attestations.",
    ],
    "Travel": [
        "Airline e-tickets, flight itineraries, PNR confirmations, and airport boarding passes.",
        "Railway and IRCTC train reservation tickets, berth allocations, bus tickets, and metro travel passes.",
        "Hotel, resort, and homestay booking confirmations with check-in and check-out dates.",
        "International visa application forms, embassy visa approval letters, and overseas travel insurance certificates.",
    ],
    "Health_Medical": [
        "Clinical pathology and diagnostic laboratory reports including blood tests, CBC, HbA1c, and lipid panels.",
        "Radiology and medical imaging reports such as MRI, CT scan, ultrasound, and X-ray findings.",
        "Doctor outpatient prescriptions (Rx), medication dosage instructions, and specialist consultation notes.",
        "Hospital inpatient discharge summaries, surgical case notes, vaccination certificates, and health insurance TPA claims.",
    ],
    "Home_Household": [
        "Residential rent agreements, flat lease contracts, tenant police verification forms, and landlord addendums.",
        "Home appliance owner manuals, installation guides, and warranty cards for washing machines, ACs, TVs, and purifiers.",
        "Housing society and Resident Welfare Association (RWA) circulars, maintenance notices, and municipal property tax bills.",
        "Children school parent circulars, PTM notices, school report cards, and family cooking recipes or home care guides.",
    ],
    "Software_Installers": [
        "Windows executable installers and setup packages such as exe, msi, and msix files.",
        "macOS disk images and installer packages including dmg and pkg files.",
        "Linux packages, Android application APKs, Python wheels, Java JARs, and IDE extensions.",
    ],
    "Archives_Compressed": [
        "Compressed ZIP, RAR, 7z, and TAR.GZ archive bundles containing multiple files or backups.",
        "Packaged source code repositories, dataset archives, and compressed document bundles.",
    ],
    "Media_Images": [
        "Standalone camera photographs, personal portraits, outdoor scenery, and mobile phone photos.",
        "Device screenshots, screen captures, UI mockups, banners, logos, icons, and graphic illustrations.",
    ],
    "Media_Audio_Video": [
        "Video recordings, movies, screen capture videos, and multimedia clips in MP4, MKV, AVI, or MOV format.",
        "Audio files, music tracks, podcasts, voice notes, and recorded phone calls in MP3, WAV, or M4A format.",
    ],
    "Data_Code": [
        "Structured tabular datasets and data exports in CSV, TSV, Parquet, JSON, or JSONL format.",
        "Programming source code files written in Python, Java, JavaScript, TypeScript, C++, or SQL.",
        "Software configuration files, environment manifests, YAML, TOML, and Jupyter notebooks.",
    ],
    "Other": [
        "Corrupted, unreadable, empty, or password-protected files with no extractable content.",
        "Miscellaneous uncategorized files such as fonts, calendar invites, torrents, or leisure fiction ebooks.",
    ],
}


SUBPROTO_CANONICAL_LABELS: Dict[str, List[str]] = {
    "Study_Learning": ["Lecture_Notes_Slides", "Assignment_Homework", "Exam_Paper", "Research_Paper", "Academic_Record"],
    "Work_Professional": ["Report_Proposal", "Contract_Agreement", "Meeting_Notes", "Policy_Handbook", "Presentation"],
    "Career_Jobs": ["Resume_CV", "Cover_Letter", "Offer_Appointment_Letter", "Experience_Relieving_Letter", "Job_Description"],
    "Finance_Money": ["Invoice_Bill", "Bank_Statement", "Tax_Document", "Salary_Slip", "Utility_Bill"],
    "Personal_IDs_Records": ["Government_ID", "Vehicle_Document", "Certificate", "Certificate"],
    "Travel": ["Flight_Ticket", "Train_Bus_Ticket", "Hotel_Booking", "Visa_Application"],
    "Health_Medical": ["Lab_Report", "Lab_Report", "Prescription", "Discharge_Summary"],
    "Home_Household": ["Rent_Property", "Manual_Warranty", "Rent_Property", "Kids_School"],
    "Software_Installers": ["Windows_Installer", "Mac_Installer", "Dev_Package"],
    "Archives_Compressed": ["Backup_Other", "Source_Code_Archive"],
    "Media_Images": ["Photo", "Screenshot"],
    "Media_Audio_Video": ["Video", "Audio_Music"],
    "Data_Code": ["Dataset", "Source_Code", "Config"],
    "Other": ["Unclassifiable", "Miscellaneous"],
}

TOKEN_SPLIT_RE = re.compile(r"[_\-\.\(\)\[\]\s]+")
NOISE_STEM_RE = re.compile(
    r"(?i)\b(?:img|dsc|pxl|vid|aud|ptt|wa\d+|whatsapp|image|photo|screenshot|screen\s*shot|scan|scanned|doc|document|file|untitled|download|copy|final|new|sample|altacv|template)\b|\b\d{4,}\b"
)

TEMP_EXTS = {".crdownload", ".part", ".tmp", ".download"}
INSTALLER_EXTS = {".exe", ".msi", ".msix", ".deb", ".rpm", ".appimage", ".dmg", ".pkg", ".apk", ".whl", ".jar", ".vsix"}
ARCHIVE_EXTS = {".zip", ".rar", ".7z", ".tar", ".gz", ".tgz", ".xz", ".bz2"}
MEDIA_AV_EXTS = {".mp4", ".mkv", ".avi", ".mov", ".webm", ".wmv", ".mp3", ".wav", ".flac", ".m4a", ".ogg", ".aac"}
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".gif", ".webp", ".bmp", ".svg", ".heic"}
DATA_EXTS = {".csv", ".tsv", ".xlsx", ".xls", ".parquet", ".json", ".jsonl"}
CODE_EXTS = {".py", ".js", ".ts", ".jsx", ".tsx", ".java", ".cpp", ".cc", ".c", ".h", ".cs", ".go", ".rs", ".sql", ".sh", ".ps1", ".bat", ".yaml", ".yml", ".toml", ".ini", ".cfg", ".env", ".ipynb"}

RE_FINANCE_TXN = re.compile(r"\b(?:invoice\s*(?:no|#|number)|gstin|cgst|sgst|igst|itr|form\s*16|tds|receipt|upi|neft|imps|utr|challan|payslip|salary|hra|pf|emi|loan|bank\s*statement|account\s*summary|amount\s*payable|premium|policy\s*no|utility\s*bill|electricity\s*bill)\b", re.I)
RE_WORK_DELIV = re.compile(r"\b(?:proposal|executive\s*summary|scope\s*of\s*work|sow|nda|non[\s\-]?disclosure|minutes\s*of\s*meeting|mom|agenda|action\s*items|employee\s*handbook|sop|standard\s*operating|roadmap|sprint|timesheet|memorandum|whitepaper|deliverables|sla|stakeholder|milestone|client\s*agreement|vendor\s*agreement|pitch\s*deck|statement\s*of\s*work|rfp|qbr|postmortem)\b", re.I)
RE_STUDY = re.compile(r"\b(?:lecture|syllabus|semester|mid[\s\-]?term|end[\s\-]?sem|question\s*paper|answer\s*key|assignment|homework|lab\s*record|marksheet|transcript|sgpa|cgpa|admit\s*card|hall\s*ticket|convocation|abstract|references|arxiv|theorem|algorithm|chapter)\b", re.I)
RE_CAREER = re.compile(r"\b(?:resume|curriculum\s*vitae|cover\s*letter|hiring\s*manager|offer\s*letter|appointment\s*letter|relieving\s*letter|experience\s*letter|job\s*description|responsibilities|qualifications|stipend|probation|ctc|shortlist|interview|candidate)\b", re.I)
RE_IDENTITY = re.compile(r"\b(?:aadhaar|uidai|permanent\s*account\s*number|pan\s*card|passport|driving\s*licence|driver\s*license|voter\s*id|epic|birth\s*certificate|domicile|caste\s*certificate|income\s*certificate|registration\s*certificate|chassis|puc|affidavit|notary|power\s*of\s*attorney)\b", re.I)
RE_TRAVEL = re.compile(r"\b(?:pnr|boarding\s*pass|e[\s\-]?ticket|flight|airline|indigo|air\s*india|vistara|irctc|train\s*no|berth|coach|hotel\s*booking|check[\s\-]?in|check[\s\-]?out|itinerary|visa|embassy|consulate|baggage)\b", re.I)
RE_MEDICAL = re.compile(r"\b(?:pathology|laboratory\s*report|blood\s*count|hemoglobin|platelets|prescription|rx|diagnosis|dosage|paracetamol|discharge\s*summary|hospital|radiology|mri|ct\s*scan|vaccination|cowin|health\s*claim|cashless|patient)\b", re.I)
RE_HOUSEHOLD = re.compile(r"\b(?:rent\s*agreement|lease\s*agreement|landlord|tenant|security\s*deposit|housing\s*society|maintenance\s*notice|user\s*manual|owner'?s\s*manual|warranty|serial\s*number|parent\s*teacher|ptm|report\s*card|recipe|ingredients|preheat|property\s*tax|rwa)\b", re.I)
RE_CODE = re.compile(r"\b(?:import\s+|from\s+\w+\s+import|def\s+\w+|class\s+\w+|function\s*\(|const\s+\w+\s*=|select\s+.+\s+from|create\s+table|version:\s*['\"]?\d|docker|kubernetes|api_key|localhost)\b", re.I)


def _clean_text(r: FileRecord) -> str:
    return (r.extracted_text or "").strip()


def _sanitize_stem(stem: str) -> str:
    s = TOKEN_SPLIT_RE.sub(" ", stem.lower()).strip()
    s = NOISE_STEM_RE.sub(" ", s)
    return re.sub(r"\s+", " ", s).strip()


def _effective_extension(r: FileRecord) -> str:
    ext = (r.extension or "").lower()
    if len(_clean_text(r)) >= 20 and (ext in IMAGE_EXTS or ext in DATA_EXTS):
        return ".purpose_text"
    return ext


def _build_chunks(r: FileRecord) -> tuple[str, str, Optional[str]]:
    eff_ext = _effective_extension(r)
    raw_ext = (r.extension or "").lower()
    stem = _sanitize_stem(r.stem) or "unnamed"
    text = re.sub(r"\s+", " ", _clean_text(r)).strip()

    if eff_ext == ".purpose_text":
        kind = f"Document extracted from {raw_ext} image or table"
    elif raw_ext in INSTALLER_EXTS:
        kind = f"Software installer binary {raw_ext}"
    elif raw_ext in ARCHIVE_EXTS:
        kind = f"Compressed archive bundle {raw_ext}"
    elif raw_ext in MEDIA_AV_EXTS:
        kind = f"Audio or video media file {raw_ext}"
    elif raw_ext in IMAGE_EXTS:
        kind = f"Standalone visual image or screenshot {raw_ext}"
    elif raw_ext in CODE_EXTS:
        kind = f"Source code or configuration file {raw_ext}"
    else:
        kind = f"File {raw_ext or 'unknown'}"

    title_q = f"passage: {kind}. Filename title: {stem}."
    if not text:
        return title_q, title_q, None
    if len(text) <= 1600:
        return title_q, f"passage: {kind}. Title: {stem}. Content: {text}", None
    head_q = f"passage: {kind}. Title: {stem}. Beginning: {text[:1400]}"
    tail_q = f"passage: {kind}. Title: {stem}. Ending: {text[-1000:]}"
    return title_q, head_q, tail_q


def _record_cache_key(r: FileRecord) -> str:
    raw = f"{MODEL_NAME}|{r.sha256}|{r.stem}|{r.extension}|{_clean_text(r)[:4000]}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def encode_cached_records(encoder: SentenceTransformer, records: Sequence[FileRecord]) -> np.ndarray:
    cache: Dict[str, np.ndarray] = {}
    if EMB_CACHE_PATH.exists():
        try:
            cache = joblib.load(EMB_CACHE_PATH)
        except Exception:
            cache = {}

    keys = [_record_cache_key(r) for r in records]
    missing_indices = [i for i, k in enumerate(keys) if k not in cache]

    if missing_indices:
        unique_strings: List[str] = []
        str_to_idx: Dict[str, int] = {}
        spans: List[tuple[int, int, int, Optional[int]]] = []

        for idx in missing_indices:
            t_s, h_s, tail_s = _build_chunks(records[idx])
            for s in (t_s, h_s, tail_s):
                if s is not None and s not in str_to_idx:
                    str_to_idx[s] = len(unique_strings)
                    unique_strings.append(s)
            spans.append((idx, str_to_idx[t_s], str_to_idx[h_s], str_to_idx[tail_s] if tail_s is not None else None))

        vecs = np.asarray(
            encoder.encode(unique_strings, batch_size=64, show_progress_bar=False, normalize_embeddings=True),
            dtype=np.float32,
        )

        for idx, ti, hi, taili in spans:
            if taili is None:
                body = vecs[hi]
            else:
                body = 0.65 * vecs[hi] + 0.35 * vecs[taili]
                bn = float(np.linalg.norm(body))
                if bn > 1e-8:
                    body = body / bn
            comb = 0.25 * vecs[ti] + 0.75 * body
            cn = float(np.linalg.norm(comb))
            cache[keys[idx]] = comb / cn if cn > 1e-8 else comb

        EMB_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(cache, EMB_CACHE_PATH)

    return np.vstack([cache[k] for k in keys]).astype(np.float32)


def extract_structural_features(r: FileRecord) -> List[float]:
    ext = (r.extension or "").lower()
    eff_ext = _effective_extension(r)
    text = _clean_text(r)[:12000]
    stem = _sanitize_stem(r.stem)
    combined = f"{stem}\n{text}"
    t_len = len(text)
    has_text = 1.0 if t_len >= 20 else 0.0
    digits = sum(c.isdigit() for c in text)
    digit_ratio = digits / max(1, t_len)
    non_ascii = sum(1 for c in text if ord(c) > 127)
    non_ascii_ratio = non_ascii / max(1, t_len)

    return [
        1.0 if ext in INSTALLER_EXTS else 0.0,
        1.0 if ext in ARCHIVE_EXTS else 0.0,
        1.0 if ext in MEDIA_AV_EXTS else 0.0,
        1.0 if (ext in IMAGE_EXTS and eff_ext != ".purpose_text") else 0.0,
        1.0 if (ext in DATA_EXTS and eff_ext != ".purpose_text") else 0.0,
        1.0 if ext in CODE_EXTS else 0.0,
        1.0 if eff_ext == ".purpose_text" else 0.0,
        1.0 if r.extraction_status == "OCR_USED" else 0.0,
        has_text,
        math.log1p(t_len) / 10.0,
        math.log1p(max(0, r.size_bytes)) / 20.0,
        digit_ratio,
        non_ascii_ratio,
        min(5.0, float(len(RE_FINANCE_TXN.findall(combined)))) / 5.0,
        min(5.0, float(len(RE_WORK_DELIV.findall(combined)))) / 5.0,
        min(5.0, float(len(RE_STUDY.findall(combined)))) / 5.0,
        min(5.0, float(len(RE_CAREER.findall(combined)))) / 5.0,
        min(5.0, float(len(RE_IDENTITY.findall(combined)))) / 5.0,
        min(5.0, float(len(RE_TRAVEL.findall(combined)))) / 5.0,
        min(5.0, float(len(RE_MEDICAL.findall(combined)))) / 5.0,
        min(5.0, float(len(RE_HOUSEHOLD.findall(combined)))) / 5.0,
        min(5.0, float(len(RE_CODE.findall(combined)))) / 5.0,
    ]


def _softmax(logits: np.ndarray, tau: float) -> np.ndarray:
    scaled = logits / max(1e-4, tau)
    scaled = scaled - np.max(scaled, axis=-1, keepdims=True)
    exp_v = np.exp(scaled)
    return exp_v / np.sum(exp_v, axis=-1, keepdims=True)


def compute_subproto_probs(
    embs: np.ndarray,
    sub_proto_vecs: np.ndarray,
    sub_proto_class_ids: np.ndarray,
    num_classes: int,
    tau: float,
) -> np.ndarray:
    # Max cosine similarity across each category's natural-language subcategory descriptions
    sims = embs @ sub_proto_vecs.T
    cat_max = np.full((len(embs), num_classes), -1.0, dtype=np.float32)
    for c_idx in range(num_classes):
        cols = np.where(sub_proto_class_ids == c_idx)[0]
        if len(cols) > 0:
            cat_max[:, c_idx] = np.max(sims[:, cols], axis=1)
    return _softmax(cat_max, tau)


def compute_cosine_knn_probs(
    query_embs: np.ndarray,
    ref_embs: np.ndarray,
    ref_y: np.ndarray,
    num_classes: int,
    k: int = 7,
    tau: float = 0.08,
) -> np.ndarray:
    sims = query_embs @ ref_embs.T
    n_q = len(query_embs)
    k_eff = min(k, ref_embs.shape[0])
    top_idx = np.argpartition(-sims, kth=k_eff - 1, axis=1)[:, :k_eff]
    rows = np.arange(n_q)[:, None]
    top_sims = sims[rows, top_idx]
    top_labels = ref_y[top_idx]

    scaled = (top_sims - np.max(top_sims, axis=1, keepdims=True)) / max(1e-4, tau)
    weights = np.exp(scaled)
    weights /= np.sum(weights, axis=1, keepdims=True)

    probs = np.zeros((n_q, num_classes), dtype=np.float32)
    for c_idx in range(num_classes):
        probs[:, c_idx] = np.sum(weights * (top_labels == c_idx), axis=1)
    return probs


class SubProtoKNNHybridClassifier(BaseClassifier):
    """Strategy 03D: Subcategory NL Prototypes + Cosine k-NN + Expanded Weak-Class Hybrid."""

    def __init__(self, artifact_path: Optional[Path] = None, encoder: Optional[SentenceTransformer] = None):
        if artifact_path is None:
            artifact_path = REPO_ROOT / "strategies/03_dense_embeddings/artifacts/hybrid_dense_sparse_v3_14cat.joblib"
        if not artifact_path.exists():
            corpus_path = REPO_ROOT / "datasets/train_14cat_corpus_v2.pkl"
            if corpus_path.exists():
                logging.info("Artifact %s missing; training local gitignored bundle from %s...", artifact_path.name, corpus_path.name)
                train_and_save(corpus_path=corpus_path, artifact_path=artifact_path)
            else:
                logging.warning("Artifact %s and corpus missing; initializing zero-shot prototype fallback.", artifact_path.name)
                self._init_zeroshot_fallback(encoder)
                return
        bundle = joblib.load(artifact_path)
        self.model_name: str = bundle["model_name"]
        self.classes: List[str] = bundle["classes"]
        self.sub_proto_vecs: np.ndarray = bundle["sub_proto_vecs"]
        self.sub_proto_class_ids: np.ndarray = bundle["sub_proto_class_ids"]
        self.ref_embs: np.ndarray = bundle["ref_embs"]
        self.ref_y: np.ndarray = bundle["ref_y"]
        self.scaler: StandardScaler = bundle["scaler"]
        self.dense_clf: LogisticRegression = bundle["dense_clf"]
        self.sparse_clf: PurposeFirstMLClassifier = bundle["sparse_clf"]
        self.w_dense: float = float(bundle["w_dense"])
        self.w_sparse: float = float(bundle["w_sparse"])
        self.w_knn: float = float(bundle["w_knn"])
        self.w_proto: float = float(bundle["w_proto"])
        self.knn_k: int = int(bundle["knn_k"])
        self.tau: float = float(bundle["tau"])
        self.conf_threshold: float = float(bundle["conf_threshold"])
        self.margin_threshold: float = float(bundle["margin_threshold"])
        self.encoder = encoder or SentenceTransformer(self.model_name, device="cpu")

    @property
    def name(self) -> str:
        return "03d_subproto_knn_hybrid"

    def _init_zeroshot_fallback(self, encoder: Optional[SentenceTransformer] = None) -> None:
        self.model_name = MODEL_NAME
        self.classes = sorted(TAXONOMY_CATEGORIES)
        self.encoder = encoder or SentenceTransformer(self.model_name, device="cpu")
        proto_texts: List[str] = []
        proto_class_ids: List[int] = []
        for c_idx, c_name in enumerate(self.classes):
            for desc in SUBCATEGORY_PROTOTYPES.get(c_name, [c_name]):
                proto_texts.append(f"query: {desc}")
                proto_class_ids.append(c_idx)
        self.sub_proto_vecs = np.asarray(
            self.encoder.encode(proto_texts, batch_size=32, show_progress_bar=False, normalize_embeddings=True),
            dtype=np.float32,
        )
        self.sub_proto_class_ids = np.asarray(proto_class_ids, dtype=np.int64)
        self.ref_embs = self.sub_proto_vecs
        self.ref_y = self.sub_proto_class_ids
        self.scaler = None
        self.dense_clf = None
        self.sparse_clf = None
        self.w_dense, self.w_sparse, self.w_knn, self.w_proto = 0.0, 0.0, 0.3, 0.7
        self.knn_k = 5
        self.tau = 0.08
        self.conf_threshold = 0.42
        self.margin_threshold = 0.08

    def _predict_probs(self, records: Sequence[FileRecord]) -> np.ndarray:
        embs = encode_cached_records(self.encoder, records)
        p_knn = compute_cosine_knn_probs(embs, self.ref_embs, self.ref_y, len(self.classes), k=self.knn_k, tau=self.tau)
        p_proto = compute_subproto_probs(embs, self.sub_proto_vecs, self.sub_proto_class_ids, len(self.classes), tau=self.tau)
        if self.dense_clf is None or self.sparse_clf is None or self.scaler is None:
            return self.w_knn * p_knn + self.w_proto * p_proto

        struct_raw = np.asarray([extract_structural_features(r) for r in records], dtype=np.float32)
        X_dense = np.hstack([embs, self.scaler.transform(struct_raw)])
        p_dense = self.dense_clf.predict_proba(X_dense)

        p_sparse_raw = self.sparse_clf.pipeline.predict_proba(list(records))
        p_sparse = np.zeros((len(records), len(self.classes)), dtype=np.float32)
        cls_map = {c: i for i, c in enumerate(self.classes)}
        for src_col, cls_name in enumerate(list(self.sparse_clf.classes_)):
            if cls_name in cls_map:
                p_sparse[:, cls_map[cls_name]] = p_sparse_raw[:, src_col]

        return self.w_dense * p_dense + self.w_sparse * p_sparse + self.w_knn * p_knn + self.w_proto * p_proto

    def _to_result(self, r: FileRecord, probs: np.ndarray) -> ClassificationResult:
        ext = (r.extension or "").lower()
        if ext in TEMP_EXTS or r.size_bytes == 0:
            return ClassificationResult(
                file_path=r.path,
                category="Other",
                confidence=0.95,
                tags=["guardrail:empty_or_partial"],
                matched_by="strategy03d_guardrail",
                needs_review=True,
            )

        if r.extraction_status == "PASSWORD_PROTECTED":
            return ClassificationResult(
                file_path=r.path,
                category="Other",
                confidence=0.25,
                tags=["guardrail:password_protected"],
                matched_by="strategy03d_guardrail",
                needs_review=True,
            )

        order = np.argsort(probs)[::-1]
        top_idx, second_idx = int(order[0]), int(order[1])
        top_cat = self.classes[top_idx]
        second_cat = self.classes[second_idx]
        p1 = float(probs[top_idx])
        p2 = float(probs[second_idx])
        margin = p1 - p2

        subproto_tag = ""
        try:
            q_emb = encode_cached_records(self.encoder, [r])[0]
            cols = np.where(self.sub_proto_class_ids == top_idx)[0]
            labels_for_cat = SUBPROTO_CANONICAL_LABELS.get(top_cat, [])
            if len(cols) > 0 and len(cols) == len(labels_for_cat):
                sims = self.sub_proto_vecs[cols] @ q_emb
                best_j = int(np.argmax(sims))
                if float(sims[best_j]) >= 0.72:
                    subproto_tag = f"subproto:{labels_for_cat[best_j]}"
        except Exception:
            subproto_tag = ""

        needs_review = (p1 < self.conf_threshold) or (margin < self.margin_threshold)
        if str(r.extraction_status or "").startswith("CORRUPT"):
            needs_review = True

        tags = [f"top2:{second_cat}:{p2:.2f}", f"wknn:{self.w_knn:.2f}"]
        if subproto_tag:
            tags.append(subproto_tag)

        return ClassificationResult(
            file_path=r.path,
            category=top_cat,
            confidence=round(p1, 4),
            tags=tags,
            matched_by="strategy03d_subproto_knn_hybrid",
            needs_review=needs_review,
            conflict_with=second_cat if margin < self.margin_threshold else None,
        )

    def classify(self, record: FileRecord) -> ClassificationResult:
        return self.classify_batch([record])[0]

    def classify_batch(self, records: List[FileRecord]) -> List[ClassificationResult]:
        if not records:
            return []
        probs = self._predict_probs(records)
        return [self._to_result(r, probs[i]) for i, r in enumerate(records)]


def train_and_save(
    corpus_path: Path = REPO_ROOT / "datasets/train_14cat_corpus_v2.pkl",
    artifact_path: Path = REPO_ROOT / "strategies/03_dense_embeddings/artifacts/hybrid_dense_sparse_v3_14cat.joblib",
) -> None:
    with open(corpus_path, "rb") as f:
        payload = pickle.load(f)

    records: List[FileRecord] = payload["records"]
    labels: List[str] = payload["labels"]

    valid_idx = [i for i, lbl in enumerate(labels) if lbl in TAXONOMY_CATEGORIES]
    records = [records[i] for i in valid_idx]
    labels = [labels[i] for i in valid_idx]

    classes = sorted(set(labels))
    class_to_idx = {c: i for i, c in enumerate(classes)}
    y = np.asarray([class_to_idx[c] for c in labels], dtype=np.int64)

    print(f"[Strategy 03D] Loaded {len(records)} SHA-256-disjoint training files across {len(classes)} categories.")
    encoder = SentenceTransformer(MODEL_NAME, device="cpu")

    proto_texts: List[str] = []
    proto_class_ids: List[int] = []
    for c_idx, c_name in enumerate(classes):
        for desc in SUBCATEGORY_PROTOTYPES[c_name]:
            proto_texts.append(f"query: {desc}")
            proto_class_ids.append(c_idx)

    sub_proto_vecs = np.asarray(
        encoder.encode(proto_texts, batch_size=32, show_progress_bar=False, normalize_embeddings=True),
        dtype=np.float32,
    )
    sub_proto_class_ids = np.asarray(proto_class_ids, dtype=np.int64)

    embs = encode_cached_records(encoder, records)
    struct_raw = np.asarray([extract_structural_features(r) for r in records], dtype=np.float32)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_sparse = np.zeros((len(records), len(classes)), dtype=np.float32)
    oof_dense = np.zeros((len(records), len(classes)), dtype=np.float32)
    oof_knn = np.zeros((len(records), len(classes)), dtype=np.float32)

    knn_k = 7
    tau = 0.08
    for train_idx, val_idx in skf.split(embs, y):
        s_clf = PurposeFirstMLClassifier(model_type="soft_voting_ensemble")
        s_clf.fit([records[i] for i in train_idx], [labels[i] for i in train_idx])
        s_probs = s_clf.pipeline.predict_proba([records[i] for i in val_idx])
        fold_probs = np.zeros((len(val_idx), len(classes)), dtype=np.float32)
        for src_col, cls_name in enumerate(list(s_clf.classes_)):
            if cls_name in class_to_idx:
                fold_probs[:, class_to_idx[cls_name]] = s_probs[:, src_col]
        oof_sparse[val_idx] = fold_probs

        scaler = StandardScaler()
        X_tr = np.hstack([embs[train_idx], scaler.fit_transform(struct_raw[train_idx])])
        X_va = np.hstack([embs[val_idx], scaler.transform(struct_raw[val_idx])])
        d_clf = LogisticRegression(C=2.0, max_iter=1000, random_state=42)
        d_clf.fit(X_tr, y[train_idx])
        oof_dense[val_idx] = d_clf.predict_proba(X_va)

        oof_knn[val_idx] = compute_cosine_knn_probs(embs[val_idx], embs[train_idx], y[train_idx], len(classes), k=knn_k, tau=tau)

    oof_proto = compute_subproto_probs(embs, sub_proto_vecs, sub_proto_class_ids, len(classes), tau=tau)

    best_score = -1.0
    best_weights = (0.35, 0.40, 0.15, 0.10)
    best_oof = oof_dense
    for w_d in [0.30, 0.35, 0.40]:
        for w_s in [0.35, 0.40, 0.45]:
            for w_k in [0.10, 0.15, 0.20]:
                w_p = round(1.0 - w_d - w_s - w_k, 4)
                if w_p < 0.05 or w_p > 0.20:
                    continue
                blended = w_d * oof_dense + w_s * oof_sparse + w_k * oof_knn + w_p * oof_proto
                preds = np.argmax(blended, axis=1)
                sc = 0.5 * accuracy_score(y, preds) + 0.5 * f1_score(y, preds, average="macro")
                if sc > best_score:
                    best_score = sc
                    best_weights = (w_d, w_s, w_k, w_p)
                    best_oof = blended

    w_dense, w_sparse, w_knn, w_proto = best_weights
    oof_preds = np.argmax(best_oof, axis=1)
    oof_acc = accuracy_score(y, oof_preds)
    oof_f1 = f1_score(y, oof_preds, average="macro")

    sorted_p = np.sort(best_oof, axis=1)[:, ::-1]
    p1_arr = sorted_p[:, 0]
    margin_arr = sorted_p[:, 0] - sorted_p[:, 1]
    correct_arr = (oof_preds == y)

    best_conf = 0.42
    best_margin = 0.08
    best_utility = -1.0
    for c_th in [0.38, 0.42, 0.46, 0.50]:
        for m_th in [0.06, 0.08, 0.10]:
            auto_mask = (p1_arr >= c_th) & (margin_arr >= m_th)
            cov = float(auto_mask.mean())
            if cov < 0.65:
                continue
            prec = float(correct_arr[auto_mask].mean())
            if prec >= 0.92:
                util = prec + 0.35 * cov
                if util > best_utility:
                    best_utility = util
                    best_conf = c_th
                    best_margin = m_th

    final_scaler = StandardScaler()
    X_full = np.hstack([embs, final_scaler.fit_transform(struct_raw)])
    final_dense = LogisticRegression(C=2.0, max_iter=1000, random_state=42)
    final_dense.fit(X_full, y)

    final_sparse = PurposeFirstMLClassifier(model_type="soft_voting_ensemble")
    final_sparse.fit(records, labels)

    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model_name": MODEL_NAME,
            "classes": classes,
            "sub_proto_vecs": sub_proto_vecs,
            "sub_proto_class_ids": sub_proto_class_ids,
            "ref_embs": embs,
            "ref_y": y,
            "scaler": final_scaler,
            "dense_clf": final_dense,
            "sparse_clf": final_sparse,
            "w_dense": w_dense,
            "w_sparse": w_sparse,
            "w_knn": w_knn,
            "w_proto": w_proto,
            "knn_k": knn_k,
            "tau": tau,
            "conf_threshold": best_conf,
            "margin_threshold": best_margin,
            "oof_accuracy": float(oof_acc),
            "oof_macro_f1": float(oof_f1),
        },
        artifact_path,
    )

    print(f"[Strategy 03D] 5-Fold Train OOF Accuracy: {oof_acc*100:.2f}% | Macro F1: {oof_f1*100:.2f}%")
    print(f"[Strategy 03D] CV-Locked Fusion -> w_dense={w_dense:.2f}, w_sparse={w_sparse:.2f}, w_knn={w_knn:.2f}, w_proto={w_proto:.2f}")
    print(f"[Strategy 03D] CV-Locked Gates  -> conf>={best_conf:.2f}, margin>={best_margin:.2f}")
    print(f"[Strategy 03D] Saved artifact -> {artifact_path}")


if __name__ == "__main__":
    train_and_save()
