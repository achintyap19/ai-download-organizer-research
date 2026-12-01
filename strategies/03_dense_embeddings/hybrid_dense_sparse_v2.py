from __future__ import annotations

import math
import pickle
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import joblib
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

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

# Set True for BAAI/bge-m3 (1024-D, 8192-token context, strong Hindi/English),
# or False to keep intfloat/multilingual-e5-small (384-D, faster CPU).
USE_BGE_M3 = True
MODEL_NAME = "BAAI/bge-m3" if USE_BGE_M3 else "intfloat/multilingual-e5-small"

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

TAXONOMY_PROTOTYPES: Dict[str, str] = {
    "Study_Learning": (
        "academic course lecture notes slides assignment homework lab record question paper exam answer key "
        "research paper thesis textbook syllabus timetable academic calendar marksheet transcript degree certificate admit card"
    ),
    "Work_Professional": (
        "corporate business project proposal whitepaper executive summary presentation pitch deck meeting minutes "
        "agenda client contract NDA vendor agreement scope of work HR policy SOP roadmap sprint tracker timesheet official memo"
    ),
    "Career_Jobs": (
        "job search recruitment resume curriculum vitae CV cover letter job offer letter appointment letter "
        "internship offer experience relieving recommendation letter job description interview schedule assessment"
    ),
    "Finance_Money": (
        "financial transaction purchase invoice bill subscription payment receipt UPI bank transfer fee receipt "
        "traffic challan utility electricity gas water bill bank statement tax return ITR Form 16 GST salary payslip insurance loan EMI budget"
    ),
    "Personal_IDs_Records": (
        "government identity document Aadhaar card PAN card passport driving licence voter ID birth certificate "
        "domicile income caste marriage certificate vehicle registration RC PUC affidavit will power of attorney"
    ),
    "Travel": (
        "trip travel airline flight e-ticket boarding pass train railway IRCTC bus metro ticket hotel homestay "
        "booking confirmation tour itinerary visa application approval travel insurance"
    ),
    "Health_Medical": (
        "medical health pathology laboratory blood test report radiology MRI CT scan doctor prescription medicine "
        "hospital discharge summary case summary health insurance claim settlement vaccination certificate"
    ),
    "Home_Household": (
        "home household family rent lease agreement landlord tenant housing society maintenance notice property tax "
        "appliance user manual warranty card children school circular report card cooking recipe hobby guide"
    ),
    "Software_Installers": (
        "software application installer executable setup package Windows exe msi macOS dmg pkg Linux deb rpm "
        "AppImage Android apk Python wheel whl Java jar VSCode vsix driver firmware update"
    ),
    "Archives_Compressed": (
        "compressed archive bundle zip rar 7z tar gz tgz xz bz2 source code archive document bundle media bundle backup"
    ),
    "Media_Images": (
        "standalone visual image camera photograph phone photo screenshot screen capture graphic design logo banner "
        "poster icon wallpaper meme diagram chart infographic"
    ),
    "Media_Audio_Video": (
        "audio video multimedia movie clip screen recording MP4 MKV AVI MOV music song podcast voice note call recording MP3 WAV"
    ),
    "Data_Code": (
        "raw structured dataset CSV TSV Parquet JSON JSONL source code Python Java JavaScript TypeScript C++ SQL "
        "configuration YAML TOML env Jupyter notebook ipynb"
    ),
    "Other": (
        "unclassifiable corrupted empty unknown binary miscellaneous font calendar invite ics torrent leisure novel ebook"
    ),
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
RE_WORK_DELIV = re.compile(r"\b(?:proposal|executive\s*summary|scope\s*of\s*work|sow|nda|non[\s\-]?disclosure|minutes\s*of\s*meeting|mom|agenda|action\s*items|employee\s*handbook|sop|standard\s*operating|roadmap|sprint|timesheet|memorandum|whitepaper|deliverables|sla|stakeholder|milestone|client\s*agreement|vendor\s*agreement|pitch\s*deck)\b", re.I)
RE_STUDY = re.compile(r"\b(?:lecture|syllabus|semester|mid[\s\-]?term|end[\s\-]?sem|question\s*paper|answer\s*key|assignment|homework|lab\s*record|marksheet|transcript|sgpa|cgpa|admit\s*card|hall\s*ticket|convocation|abstract|references|arxiv|theorem|algorithm|chapter)\b", re.I)
RE_CAREER = re.compile(r"\b(?:resume|curriculum\s*vitae|cover\s*letter|hiring\s*manager|offer\s*letter|appointment\s*letter|relieving\s*letter|experience\s*letter|job\s*description|responsibilities|qualifications|stipend|probation|ctc|shortlist|interview|candidate)\b", re.I)
RE_IDENTITY = re.compile(r"\b(?:aadhaar|uidai|permanent\s*account\s*number|pan\s*card|passport|driving\s*licence|driver\s*license|voter\s*id|epic|birth\s*certificate|domicile|caste\s*certificate|income\s*certificate|registration\s*certificate|chassis|puc|affidavit|notary|power\s*of\s*attorney)\b", re.I)
RE_TRAVEL = re.compile(r"\b(?:pnr|boarding\s*pass|e[\s\-]?ticket|flight|airline|indigo|air\s*india|vistara|irctc|train\s*no|berth|coach|hotel\s*booking|check[\s\-]?in|check[\s\-]?out|itinerary|visa|embassy|consulate|baggage)\b", re.I)
RE_MEDICAL = re.compile(r"\b(?:pathology|laboratory\s*report|blood\s*count|hemoglobin|platelets|prescription|rx|diagnosis|dosage|paracetamol|discharge\s*summary|hospital|radiology|mri|ct\s*scan|vaccination|cowin|health\s*claim|cashless|patient)\b", re.I)
RE_HOUSEHOLD = re.compile(r"\b(?:rent\s*agreement|lease\s*agreement|landlord|tenant|security\s*deposit|housing\s*society|maintenance\s*notice|user\s*manual|warranty|serial\s*number|parent\s*teacher|ptm|report\s*card|recipe|ingredients|preheat|property\s*tax)\b", re.I)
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


def _format_prefix(text: str, is_query: bool, model_name: str) -> str:
    if "e5" in model_name.lower():
        return f"{'query' if is_query else 'passage'}: {text}"
    return text


def build_title_and_windows(r: FileRecord, model_name: str) -> tuple[str, List[str]]:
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

    title_view = _format_prefix(f"{kind}. Filename title: {stem}.", is_query=False, model_name=model_name)

    if not text:
        return title_view, [title_view]

    max_win = 4200 if "bge-m3" in model_name.lower() else 1700
    if len(text) <= max_win:
        w0 = _format_prefix(f"{kind}. Title: {stem}. Content: {text}", is_query=False, model_name=model_name)
        return title_view, [w0]

    mid_start = max(0, (len(text) // 2) - (max_win // 2))
    w_head = _format_prefix(f"{kind}. Title: {stem}. Beginning: {text[:max_win]}", is_query=False, model_name=model_name)
    w_mid = _format_prefix(f"{kind}. Title: {stem}. Middle: {text[mid_start:mid_start + max_win]}", is_query=False, model_name=model_name)
    w_tail = _format_prefix(f"{kind}. Title: {stem}. Ending: {text[-max_win:]}", is_query=False, model_name=model_name)
    return title_view, [w_head, w_mid, w_tail]


def encode_multiview_records(encoder: SentenceTransformer, records: Sequence[FileRecord], model_name: str) -> np.ndarray:
    title_texts: List[str] = []
    flat_windows: List[str] = []
    window_spans: List[tuple[int, int]] = []

    for r in records:
        t_view, wins = build_title_and_windows(r, model_name)
        title_texts.append(t_view)
        start = len(flat_windows)
        flat_windows.extend(wins)
        window_spans.append((start, len(flat_windows)))

    title_embs = np.asarray(
        encoder.encode(title_texts, batch_size=32, show_progress_bar=False, normalize_embeddings=True),
        dtype=np.float32,
    )
    win_embs = np.asarray(
        encoder.encode(flat_windows, batch_size=32, show_progress_bar=False, normalize_embeddings=True),
        dtype=np.float32,
    )

    out = np.zeros_like(title_embs)
    for i, (s, e) in enumerate(window_spans):
        n_w = e - s
        if n_w == 1:
            body_vec = win_embs[s]
        else:
            # Head (0.50) + Middle (0.20) + Tail (0.30)
            body_vec = 0.50 * win_embs[s] + 0.20 * win_embs[s + 1] + 0.30 * win_embs[s + 2]
            b_norm = float(np.linalg.norm(body_vec))
            if b_norm > 1e-8:
                body_vec = body_vec / b_norm

        combined = 0.25 * title_embs[i] + 0.75 * body_vec
        c_norm = float(np.linalg.norm(combined))
        out[i] = combined / c_norm if c_norm > 1e-8 else combined
    return out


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


class DenseSparseHybridV2Classifier(BaseClassifier):
    """Strategy 03C: Multi-Window BGE-M3 / Multilingual-E5 + Purpose-Gated Sparse Hybrid."""

    def __init__(self, artifact_path: Optional[Path] = None, encoder: Optional[SentenceTransformer] = None):
        if artifact_path is None:
            artifact_path = REPO_ROOT / "strategies/03_dense_embeddings/artifacts/hybrid_dense_sparse_v2_14cat.joblib"
        bundle = joblib.load(artifact_path)
        self.model_name: str = bundle["model_name"]
        self.classes: List[str] = bundle["classes"]
        self.prototype_matrix: np.ndarray = bundle["prototype_matrix"]
        self.scaler: StandardScaler = bundle["scaler"]
        self.dense_clf: LogisticRegression = bundle["dense_clf"]
        self.sparse_clf: PurposeFirstMLClassifier = bundle["sparse_clf"]
        self.w_dense: float = float(bundle["w_dense"])
        self.w_sparse: float = float(bundle["w_sparse"])
        self.w_proto: float = float(bundle["w_proto"])
        self.tau: float = float(bundle["tau"])
        self.conf_threshold: float = float(bundle["conf_threshold"])
        self.margin_threshold: float = float(bundle["margin_threshold"])
        self.encoder = encoder or SentenceTransformer(self.model_name, device="cpu")

    @property
    def name(self) -> str:
        return "03c_multiview_dense_sparse"

    def _predict_probs(self, records: Sequence[FileRecord]) -> np.ndarray:
        embs = encode_multiview_records(self.encoder, records, self.model_name)
        struct_raw = np.asarray([extract_structural_features(r) for r in records], dtype=np.float32)
        X_dense = np.hstack([embs, self.scaler.transform(struct_raw)])
        p_dense = self.dense_clf.predict_proba(X_dense)

        p_sparse_raw = self.sparse_clf.pipeline.predict_proba(list(records))
        p_sparse = np.zeros((len(records), len(self.classes)), dtype=np.float32)
        cls_map = {c: i for i, c in enumerate(self.classes)}
        for src_col, cls_name in enumerate(list(self.sparse_clf.classes_)):
            if cls_name in cls_map:
                p_sparse[:, cls_map[cls_name]] = p_sparse_raw[:, src_col]

        p_proto = _softmax(embs @ self.prototype_matrix.T, self.tau)
        return self.w_dense * p_dense + self.w_sparse * p_sparse + self.w_proto * p_proto

    def _to_result(self, r: FileRecord, probs: np.ndarray) -> ClassificationResult:
        ext = (r.extension or "").lower()
        if ext in TEMP_EXTS or r.size_bytes == 0:
            return ClassificationResult(
                file_path=r.path,
                category="Other",
                confidence=0.95,
                tags=["guardrail:empty_or_partial"],
                matched_by="strategy03c_guardrail",
                needs_review=True,
            )

        if r.extraction_status == "PASSWORD_PROTECTED":
            return ClassificationResult(
                file_path=r.path,
                category="Other",
                confidence=0.25,
                tags=["guardrail:password_protected"],
                matched_by="strategy03c_guardrail",
                needs_review=True,
            )

        order = np.argsort(probs)[::-1]
        top_idx, second_idx = int(order[0]), int(order[1])
        top_cat = self.classes[top_idx]
        second_cat = self.classes[second_idx]
        p1 = float(probs[top_idx])
        p2 = float(probs[second_idx])
        margin = p1 - p2

        needs_review = (p1 < self.conf_threshold) or (margin < self.margin_threshold)
        if r.extraction_status == "CORRUPT" and len(_sanitize_stem(r.stem)) < 6:
            needs_review = True

        return ClassificationResult(
            file_path=r.path,
            category=top_cat,
            confidence=round(p1, 4),
            tags=[f"top2:{second_cat}:{p2:.2f}", f"wd:{self.w_dense:.2f}"],
            matched_by="strategy03c_multiview_hybrid",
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
    corpus_path: Path = REPO_ROOT / "datasets/train_14cat_corpus.pkl",
    artifact_path: Path = REPO_ROOT / "strategies/03_dense_embeddings/artifacts/hybrid_dense_sparse_v2_14cat.joblib",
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

    print(f"[Strategy 03C] Loaded {len(records)} SHA-256-disjoint training files across {len(classes)} categories.")
    print(f"[Strategy 03C] Loading encoder '{MODEL_NAME}' on CPU...")
    encoder = SentenceTransformer(MODEL_NAME, device="cpu")

    proto_texts = [_format_prefix(TAXONOMY_PROTOTYPES[c], is_query=True, model_name=MODEL_NAME) for c in classes]
    prototype_matrix = np.asarray(
        encoder.encode(proto_texts, batch_size=16, show_progress_bar=False, normalize_embeddings=True),
        dtype=np.float32,
    )

    embs = encode_multiview_records(encoder, records, MODEL_NAME)
    struct_raw = np.asarray([extract_structural_features(r) for r in records], dtype=np.float32)
    proto_sims = embs @ prototype_matrix.T

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_sparse = np.zeros((len(records), len(classes)), dtype=np.float32)
    for train_idx, val_idx in skf.split(embs, y):
        s_clf = PurposeFirstMLClassifier(model_type="soft_voting_ensemble")
        s_clf.fit([records[i] for i in train_idx], [labels[i] for i in train_idx])
        s_probs = s_clf.pipeline.predict_proba([records[i] for i in val_idx])
        fold_probs = np.zeros((len(val_idx), len(classes)), dtype=np.float32)
        for src_col, cls_name in enumerate(list(s_clf.classes_)):
            if cls_name in class_to_idx:
                fold_probs[:, class_to_idx[cls_name]] = s_probs[:, src_col]
        oof_sparse[val_idx] = fold_probs

    best_c = 1.5
    best_oof_dense = np.zeros((len(records), len(classes)), dtype=np.float32)
    best_dense_score = -1.0
    for c_val in [0.5, 1.0, 1.5, 2.5]:
        oof_d = np.zeros((len(records), len(classes)), dtype=np.float32)
        for train_idx, val_idx in skf.split(embs, y):
            scaler = StandardScaler()
            X_tr = np.hstack([embs[train_idx], scaler.fit_transform(struct_raw[train_idx])])
            X_va = np.hstack([embs[val_idx], scaler.transform(struct_raw[val_idx])])
            d_clf = LogisticRegression(C=c_val, max_iter=1000, random_state=42)
            d_clf.fit(X_tr, y[train_idx])
            oof_d[val_idx] = d_clf.predict_proba(X_va)
        preds = np.argmax(oof_d, axis=1)
        sc = 0.5 * accuracy_score(y, preds) + 0.5 * f1_score(y, preds, average="macro")
        if sc > best_dense_score:
            best_dense_score = sc
            best_c = c_val
            best_oof_dense = oof_d

    best_score = -1.0
    best_weights = (0.45, 0.50, 0.05, 0.08)
    best_oof = best_oof_dense
    for w_d in [0.35, 0.45, 0.55, 0.65]:
        for w_s in [0.30, 0.40, 0.50, 0.60]:
            w_p = round(1.0 - w_d - w_s, 4)
            if w_p < 0.0 or w_p > 0.15:
                continue
            for tau in [0.06, 0.10]:
                blended = w_d * best_oof_dense + w_s * oof_sparse + w_p * _softmax(proto_sims, tau)
                preds = np.argmax(blended, axis=1)
                sc = 0.5 * accuracy_score(y, preds) + 0.5 * f1_score(y, preds, average="macro")
                if sc > best_score:
                    best_score = sc
                    best_weights = (w_d, w_s, w_p, tau)
                    best_oof = blended

    w_dense, w_sparse, w_proto, best_tau = best_weights
    oof_preds = np.argmax(best_oof, axis=1)
    oof_acc = accuracy_score(y, oof_preds)
    oof_f1 = f1_score(y, oof_preds, average="macro")

    # Select calibrated confidence/margin cutoffs targeting >=92% OOF auto-move precision
    sorted_p = np.sort(best_oof, axis=1)[:, ::-1]
    p1_arr = sorted_p[:, 0]
    margin_arr = sorted_p[:, 0] - sorted_p[:, 1]
    correct_arr = (oof_preds == y)

    best_conf = 0.48
    best_margin = 0.10
    best_utility = -1.0
    for c_th in [0.42, 0.46, 0.50, 0.54]:
        for m_th in [0.08, 0.10, 0.14]:
            auto_mask = (p1_arr >= c_th) & (margin_arr >= m_th)
            cov = float(auto_mask.mean())
            if cov < 0.60:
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
    final_dense = LogisticRegression(C=best_c, max_iter=1000, random_state=42)
    final_dense.fit(X_full, y)

    final_sparse = PurposeFirstMLClassifier(model_type="soft_voting_ensemble")
    final_sparse.fit(records, labels)

    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model_name": MODEL_NAME,
            "classes": classes,
            "prototype_matrix": prototype_matrix,
            "scaler": final_scaler,
            "dense_clf": final_dense,
            "sparse_clf": final_sparse,
            "w_dense": w_dense,
            "w_sparse": w_sparse,
            "w_proto": w_proto,
            "tau": best_tau,
            "conf_threshold": best_conf,
            "margin_threshold": best_margin,
            "oof_accuracy": float(oof_acc),
            "oof_macro_f1": float(oof_f1),
        },
        artifact_path,
    )

    print(f"[Strategy 03C] 5-Fold Train OOF Accuracy: {oof_acc*100:.2f}% | Macro F1: {oof_f1*100:.2f}% (C={best_c})")
    print(f"[Strategy 03C] CV-Locked Fusion -> w_dense={w_dense:.2f}, w_sparse={w_sparse:.2f}, w_proto={w_proto:.2f}, tau={best_tau:.2f}")
    print(f"[Strategy 03C] CV-Locked Gates  -> conf>={best_conf:.2f}, margin>={best_margin:.2f}")
    print(f"[Strategy 03C] Saved artifact -> {artifact_path}")


if __name__ == "__main__":
    train_and_save()
