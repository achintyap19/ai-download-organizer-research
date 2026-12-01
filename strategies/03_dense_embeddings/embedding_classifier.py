from __future__ import annotations

import math
import pickle
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import joblib
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from shared.base_classifier import BaseClassifier
from shared.models import ClassificationResult, FileRecord

MODEL_NAME = "intfloat/multilingual-e5-small"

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

# Rich multilingual prototype anchors derived strictly from TAXONOMY.md
TAXONOMY_PROTOTYPE_TEXTS: Dict[str, str] = {
    "Study_Learning": (
        "passage: Study_Learning academic education college school university course lecture notes slides "
        "assignment homework lab record question paper exam answer key research paper thesis textbook ebook "
        "syllabus timetable academic calendar marksheet transcript degree certificate admit card hall ticket "
        "padhai notes pariksha marksheet praman patra"
    ),
    "Work_Professional": (
        "passage: Work_Professional office business job project report proposal whitepaper executive summary "
        "presentation pitch deck meeting minutes agenda action items client contract NDA vendor agreement "
        "statement of work HR policy employee handbook SOP roadmap sprint tracker timesheet official memo "
        "karyalaya baithak prastav anubandh"
    ),
    "Career_Jobs": (
        "passage: Career_Jobs employment recruitment resume curriculum vitae CV cover letter job offer letter "
        "appointment letter internship offer experience letter relieving letter recommendation letter "
        "job description posting interview schedule coding assessment candidate feedback naukri resume "
        "niyukti patra sakshatkar"
    ),
    "Finance_Money": (
        "passage: Finance_Money billing accounting invoice purchase bill subscription receipt payment UPI transfer "
        "fee receipt traffic challan fine electricity water gas internet utility bill bank statement credit card "
        "tax return ITR Form 16 GST salary payslip insurance policy premium loan EMI mutual fund budget expense "
        "paisa rasid bijli bill kar bhugtan vetan"
    ),
    "Personal_IDs_Records": (
        "passage: Personal_IDs_Records government identity proof Aadhaar card UIDAI PAN card passport driving licence "
        "voter ID EPIC birth certificate domicile income caste marriage certificate vehicle registration RC PUC "
        "affidavit will power of attorney pehchan patra janm praman patra"
    ),
    "Travel": (
        "passage: Travel trip journey airline flight e-ticket boarding pass train railway IRCTC bus metro ticket "
        "hotel homestay booking confirmation tour itinerary visa application approval travel insurance yatra "
        "hawai jahaz rail ticket hotel aarakshan"
    ),
    "Health_Medical": (
        "passage: Health_Medical hospital clinic doctor pathology laboratory blood test report radiology MRI CT scan "
        "prescription medicine dosage hospital discharge summary case summary health insurance claim settlement "
        "vaccination certificate CoWIN swasthya dawai ilaj jaanch report"
    ),
    "Home_Household": (
        "passage: Home_Household family domestic residence rent agreement lease landlord tenant housing society "
        "maintenance notice property tax appliance user manual warranty card children school circular report card "
        "fee notice cooking recipe hobby guide ghar kiraya parivar rashan"
    ),
    "Software_Installers": (
        "passage: Software_Installers executable setup program binary installer Windows exe msi msix macOS dmg pkg "
        "Linux deb rpm AppImage Android apk Python wheel whl Java jar VSCode vsix device driver firmware update"
    ),
    "Archives_Compressed": (
        "passage: Archives_Compressed compressed archive bundle zip rar 7z tar gz tgz xz bz2 source code archive "
        "document bundle media bundle backup archive"
    ),
    "Media_Images": (
        "passage: Media_Images visual picture camera photograph phone photo screenshot screen capture graphic design "
        "logo banner poster icon wallpaper meme social forward standalone diagram chart infographic tasveer photo"
    ),
    "Media_Audio_Video": (
        "passage: Media_Audio_Video multimedia video movie clip screen recording MP4 MKV AVI MOV audio music song "
        "podcast voice note call recording MP3 WAV FLAC M4A"
    ),
    "Data_Code": (
        "passage: Data_Code raw structured dataset tabular CSV TSV Parquet JSON JSONL source code script Python Java "
        "JavaScript TypeScript C++ SQL shell configuration YAML TOML env Jupyter notebook ipynb"
    ),
    "Other": (
        "passage: Other unclassifiable corrupted empty unknown binary miscellaneous font calendar invite ics torrent "
        "leisure fiction novel ebook"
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

RE_FINANCE = re.compile(r"[\$\₹\€\£]|\b(?:invoice|gst|gstin|cgst|sgst|tax|itr|form\s*16|tds|receipt|upi|neft|imps|utr|challan|payslip|salary|hra|pf|emi|loan|statement|balance|subtotal|amount\s*payable|premium|policy\s*no|budget|expense|rasid|bhugtan|vetan)\b", re.I)
RE_STUDY = re.compile(r"\b(?:lecture|syllabus|semester|mid[\s\-]?term|end[\s\-]?sem|question\s*paper|answer\s*key|assignment|homework|lab\s*record|marksheet|transcript|sgpa|cgpa|admit\s*card|hall\s*ticket|convocation|abstract|references|arxiv|theorem|algorithm|chapter|pariksha)\b", re.I)
RE_CAREER = re.compile(r"\b(?:resume|curriculum\s*vitae|cover\s*letter|hiring\s*manager|offer\s*letter|appointment\s*letter|relieving\s*letter|experience\s*letter|job\s*description|responsibilities|qualifications|stipend|probation|ctc|shortlist|interview|candidate|naukri)\b", re.I)
RE_WORK = re.compile(r"\b(?:proposal|executive\s*summary|scope\s*of\s*work|sow|nda|non[\s\-]?disclosure|minutes\s*of\s*meeting|mom|agenda|action\s*items|employee\s*handbook|sop|standard\s*operating|roadmap|sprint|timesheet|memorandum|whitepaper|deliverables|sla)\b", re.I)
RE_IDENTITY = re.compile(r"\b(?:aadhaar|uidai|permanent\s*account\s*number|pan\s*card|passport|driving\s*licence|driver\s*license|voter\s*id|epic|birth\s*certificate|domicile|caste\s*certificate|income\s*certificate|registration\s*certificate|chassis|puc|affidavit|notary|power\s*of\s*attorney)\b", re.I)
RE_TRAVEL = re.compile(r"\b(?:pnr|boarding\s*pass|e[\s\-]?ticket|flight|airline|indigo|air\s*india|vistara|irctc|train\s*no|berth|coach|hotel\s*booking|check[\s\-]?in|check[\s\-]?out|itinerary|visa|embassy|consulate|baggage|yatra)\b", re.I)
RE_MEDICAL = re.compile(r"\b(?:pathology|laboratory\s*report|blood\s*count|hemoglobin|platelets|prescription|rx|diagnosis|dosage|paracetamol|discharge\s*summary|hospital|radiology|mri|ct\s*scan|vaccination|cowin|health\s*claim|cashless|patient|swasthya)\b", re.I)
RE_HOUSEHOLD = re.compile(r"\b(?:rent\s*agreement|lease\s*agreement|landlord|tenant|security\s*deposit|housing\s*society|maintenance\s*notice|user\s*manual|warranty|serial\s*number|parent\s*teacher|ptm|report\s*card|recipe|ingredients|preheat|property\s*tax|kiraya)\b", re.I)
RE_CODE = re.compile(r"\b(?:import\s+|from\s+\w+\s+import|def\s+\w+|class\s+\w+|function\s*\(|const\s+\w+\s*=|select\s+.+\s+from|create\s+table|version:\s*['\"]?\d|docker|kubernetes|api_key|localhost)\b", re.I)


def _clean_text(r: FileRecord) -> str:
    return (r.extracted_text or "").strip()


def _has_meaningful_text(r: FileRecord) -> bool:
    return len(_clean_text(r)) >= 25


def _sanitize_stem(stem: str) -> str:
    s = TOKEN_SPLIT_RE.sub(" ", stem.lower()).strip()
    s = NOISE_STEM_RE.sub(" ", s)
    return re.sub(r"\s+", " ", s).strip()


def _effective_extension(r: FileRecord) -> str:
    ext = (r.extension or "").lower()
    if _has_meaningful_text(r) and (ext in IMAGE_EXTS or ext in DATA_EXTS):
        return ".purpose_text"
    return ext


def build_semantic_passage(r: FileRecord) -> str:
    eff_ext = _effective_extension(r)
    raw_ext = (r.extension or "").lower()
    stem = _sanitize_stem(r.stem) or "unnamed"
    text = _clean_text(r)
    header = re.sub(r"\s+", " ", text[:320]).strip()
    body = re.sub(r"\s+", " ", text[320:2600]).strip()

    if eff_ext == ".purpose_text":
        container_note = f"Document extracted from {raw_ext} image or table"
    elif raw_ext in INSTALLER_EXTS:
        container_note = f"Software installer binary {raw_ext}"
    elif raw_ext in ARCHIVE_EXTS:
        container_note = f"Compressed archive bundle {raw_ext}"
    elif raw_ext in MEDIA_AV_EXTS:
        container_note = f"Audio or video media file {raw_ext}"
    elif raw_ext in IMAGE_EXTS:
        container_note = f"Standalone visual image or screenshot {raw_ext}"
    elif raw_ext in CODE_EXTS:
        container_note = f"Source code or configuration file {raw_ext}"
    else:
        container_note = f"File format {raw_ext or 'unknown'}"

    parts = [f"passage: {container_note}.", f"Title: {stem}."]
    if header:
        parts.append(f"Header: {header}.")
    if body:
        parts.append(f"Content: {body}")
    return " ".join(parts)


def extract_structural_features(r: FileRecord) -> List[float]:
    ext = (r.extension or "").lower()
    eff_ext = _effective_extension(r)
    text = _clean_text(r)[:12000]
    stem = _sanitize_stem(r.stem)
    combined = f"{stem}\n{text}"
    t_len = len(text)
    has_text = 1.0 if t_len >= 25 else 0.0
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
        min(5.0, float(len(RE_FINANCE.findall(combined)))) / 5.0,
        min(5.0, float(len(RE_STUDY.findall(combined)))) / 5.0,
        min(5.0, float(len(RE_CAREER.findall(combined)))) / 5.0,
        min(5.0, float(len(RE_WORK.findall(combined)))) / 5.0,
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


class DenseEmbeddingClassifier(BaseClassifier):
    """Strategy 03: Multilingual Dense Sentence Embeddings + Taxonomy Prototypes + Calibrated Head."""

    def __init__(self, artifact_path: Optional[Path] = None, encoder: Optional[SentenceTransformer] = None):
        if artifact_path is None:
            artifact_path = REPO_ROOT / "strategies/03_dense_embeddings/artifacts/dense_embedding_14cat.joblib"
        bundle = joblib.load(artifact_path)
        self.model_name: str = bundle["model_name"]
        self.classes: List[str] = bundle["classes"]
        self.prototype_matrix: np.ndarray = bundle["prototype_matrix"]
        self.scaler: StandardScaler = bundle["scaler"]
        self.sup_clf = bundle["sup_clf"]
        self.alpha: float = float(bundle["alpha"])
        self.tau: float = float(bundle["tau"])
        self.conf_threshold: float = float(bundle["conf_threshold"])
        self.margin_threshold: float = float(bundle["margin_threshold"])
        self.encoder = encoder or SentenceTransformer(self.model_name, device="cpu")

    @property
    def name(self) -> str:
        return "03_dense_embeddings"

    def _predict_probs(self, records: Sequence[FileRecord]) -> np.ndarray:
        passages = [build_semantic_passage(r) for r in records]
        embs = self.encoder.encode(
            passages,
            batch_size=32,
            show_progress_bar=False,
            normalize_embeddings=True,
        )
        embs = np.asarray(embs, dtype=np.float32)

        struct_raw = np.asarray([extract_structural_features(r) for r in records], dtype=np.float32)
        struct_scaled = self.scaler.transform(struct_raw)
        X = np.hstack([embs, struct_scaled])

        p_sup = self.sup_clf.predict_proba(X)
        proto_sims = embs @ self.prototype_matrix.T
        p_proto = _softmax(proto_sims, self.tau)
        return (1.0 - self.alpha) * p_sup + self.alpha * p_proto

    def _to_result(self, r: FileRecord, probs: np.ndarray) -> ClassificationResult:
        ext = (r.extension or "").lower()
        if ext in TEMP_EXTS or r.size_bytes == 0:
            return ClassificationResult(
                file_path=r.path,
                category="Other",
                confidence=0.95,
                tags=["guardrail:empty_or_partial"],
                matched_by="strategy03_guardrail",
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
        if r.extraction_status in {"PASSWORD_PROTECTED", "CORRUPT"} and len(_sanitize_stem(r.stem)) < 4:
            needs_review = True

        return ClassificationResult(
            file_path=r.path,
            category=top_cat,
            confidence=round(p1, 4),
            tags=[f"top2:{second_cat}:{p2:.2f}", f"alpha:{self.alpha:.2f}"],
            matched_by="strategy03_multilingual_e5_hybrid",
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
    artifact_path: Path = REPO_ROOT / "strategies/03_dense_embeddings/artifacts/dense_embedding_14cat.joblib",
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

    print(f"[Strategy 03] Loaded {len(records)} SHA-256-disjoint training files across {len(classes)} categories.")
    print(f"[Strategy 03] Loading encoder '{MODEL_NAME}' on CPU...")
    encoder = SentenceTransformer(MODEL_NAME, device="cpu")

    proto_texts = [TAXONOMY_PROTOTYPE_TEXTS[c] for c in classes]
    prototype_matrix = np.asarray(
        encoder.encode(proto_texts, batch_size=16, show_progress_bar=False, normalize_embeddings=True),
        dtype=np.float32,
    )

    passages = [build_semantic_passage(r) for r in records]
    embs = np.asarray(
        encoder.encode(passages, batch_size=32, show_progress_bar=False, normalize_embeddings=True),
        dtype=np.float32,
    )
    struct_raw = np.asarray([extract_structural_features(r) for r in records], dtype=np.float32)
    proto_sims = embs @ prototype_matrix.T

    # 5-fold stratified CV on training set to select alpha, tau, and safe auto-move thresholds
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_p_sup = np.zeros((len(records), len(classes)), dtype=np.float32)

    for train_idx, val_idx in skf.split(embs, y):
        scaler = StandardScaler()
        s_tr = scaler.fit_transform(struct_raw[train_idx])
        s_va = scaler.transform(struct_raw[val_idx])
        X_tr = np.hstack([embs[train_idx], s_tr])
        X_va = np.hstack([embs[val_idx], s_va])

        base_lr = LogisticRegression(C=2.5, max_iter=1000, class_weight="balanced", random_state=42)
        min_count = min(Counter(y[train_idx]).values())
        cv_folds = min(3, min_count)
        clf = CalibratedClassifierCV(base_lr, method="sigmoid", cv=cv_folds)
        clf.fit(X_tr, y[train_idx])
        oof_p_sup[val_idx] = clf.predict_proba(X_va)

    best_score = -1.0
    best_alpha = 0.20
    best_tau = 0.08
    best_oof = oof_p_sup

    for alpha in [0.0, 0.10, 0.15, 0.20, 0.25, 0.35]:
        for tau in [0.05, 0.08, 0.12]:
            p_proto = _softmax(proto_sims, tau)
            blended = (1.0 - alpha) * oof_p_sup + alpha * p_proto
            preds = np.argmax(blended, axis=1)
            acc = accuracy_score(y, preds)
            mf1 = f1_score(y, preds, average="macro")
            combo = 0.5 * acc + 0.5 * mf1
            if combo > best_score:
                best_score = combo
                best_alpha = alpha
                best_tau = tau
                best_oof = blended

    oof_preds = np.argmax(best_oof, axis=1)
    oof_acc = accuracy_score(y, oof_preds)
    oof_f1 = f1_score(y, oof_preds, average="macro")

    # Select conservative CV-locked confidence & margin cutoffs targeting >=90% auto-move accuracy
    sorted_p = np.sort(best_oof, axis=1)[:, ::-1]
    p1_arr = sorted_p[:, 0]
    margin_arr = sorted_p[:, 0] - sorted_p[:, 1]
    correct_arr = (oof_preds == y)

    best_conf = 0.42
    best_margin = 0.12
    best_utility = -1.0
    for c_th in [0.35, 0.40, 0.45, 0.50, 0.55]:
        for m_th in [0.08, 0.12, 0.16, 0.20]:
            auto_mask = (p1_arr >= c_th) & (margin_arr >= m_th)
            if auto_mask.sum() < 0.50 * len(y):
                continue
            auto_prec = correct_arr[auto_mask].mean()
            coverage = auto_mask.mean()
            if auto_prec >= 0.90:
                util = auto_prec + 0.25 * coverage
                if util > best_utility:
                    best_utility = util
                    best_conf = c_th
                    best_margin = m_th

    # Fit final supervised classifier on 100% of SHA-256-disjoint training corpus
    final_scaler = StandardScaler()
    X_full = np.hstack([embs, final_scaler.fit_transform(struct_raw)])
    final_base = LogisticRegression(C=2.5, max_iter=1000, class_weight="balanced", random_state=42)
    final_clf = CalibratedClassifierCV(final_base, method="sigmoid", cv=3)
    final_clf.fit(X_full, y)

    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model_name": MODEL_NAME,
            "classes": classes,
            "prototype_matrix": prototype_matrix,
            "scaler": final_scaler,
            "sup_clf": final_clf,
            "alpha": best_alpha,
            "tau": best_tau,
            "conf_threshold": best_conf,
            "margin_threshold": best_margin,
            "oof_accuracy": float(oof_acc),
            "oof_macro_f1": float(oof_f1),
        },
        artifact_path,
    )

    print(f"[Strategy 03] 5-Fold Train OOF Accuracy: {oof_acc*100:.2f}% | Macro F1: {oof_f1*100:.2f}%")
    print(f"[Strategy 03] CV-Locked Params -> alpha={best_alpha:.2f}, tau={best_tau:.2f}, conf>={best_conf:.2f}, margin>={best_margin:.2f}")
    print(f"[Strategy 03] Saved artifact -> {artifact_path}")


if __name__ == "__main__":
    train_and_save()
