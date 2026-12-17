from __future__ import annotations

import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import json
import shutil
import sys
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parents[1]
for p in (REPO_ROOT, REPO_ROOT / "strategies" / "05_hybrid_cascade"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import shared.scanner as scanner_mod
from cascade_classifier import (
    DEFAULT_SUBCATEGORY,
    HybridCascadeClassifier,
    VALID_CATEGORIES,
    predict_taxonomy_subcategory,
)


@dataclass
class PlannedItem:
    item_id: int
    filename: str
    source_path: str
    sha256: str
    extension: str
    size_bytes: int
    category: str
    subcategory: str
    confidence: float
    matched_by: str
    needs_review: bool
    user_overridden: bool = False
    explanation: str = ""
    rule_id: str = ""


class LocalFileOrganizerEngine:
    """Offline-first file organizer using local rules, embeddings, Ollama SLM/VLM, and correction memory."""

    def __init__(self, use_vision: bool = False, conf_threshold: float = 0.62, fast_only: bool = False):
        self.fast_only = fast_only
        self.clf = HybridCascadeClassifier(
            escalate_conf_threshold=conf_threshold,
            escalate_semantic_cats=True,
            use_vision_for_sparse_images=use_vision,
        )
        self._records_by_path: Dict[str, object] = {}

    @staticmethod
    def list_top_level_files(target_dir: Path) -> List[Path]:
        target_dir = target_dir.resolve()
        if not target_dir.exists() or not target_dir.is_dir():
            raise FileNotFoundError(f"Folder does not exist: {target_dir}")
        files: List[Path] = []
        with os.scandir(target_dir) as it:
            for entry in it:
                if entry.is_file(follow_symlinks=False) and not entry.name.startswith("."):
                    files.append(Path(entry.path))
        files.sort(key=lambda p: p.name.lower())
        return files

    @classmethod
    def measure_folder(cls, target_dir: Path) -> Dict[str, int]:
        files = cls.list_top_level_files(target_dir)
        total_bytes = sum(f.stat().st_size for f in files)
        return {"total_files": len(files), "total_bytes": total_bytes}

    @staticmethod
    def _scan_single_file(file_path: Path):
        if hasattr(scanner_mod, "scan_file"):
            return scanner_mod.scan_file(file_path)
        if hasattr(scanner_mod, "_scan_file"):
            return scanner_mod._scan_file(file_path)
        st = file_path.stat()
        ext = file_path.suffix.lower()
        text, status = scanner_mod.extract_document_content(file_path, use_ocr=True)
        return scanner_mod.FileRecord(
            path=str(file_path.resolve()),
            name=file_path.name,
            stem=file_path.stem,
            extension=ext,
            size_bytes=st.st_size,
            created_at=datetime.fromtimestamp(st.st_ctime, timezone.utc).isoformat(),
            modified_at=datetime.fromtimestamp(st.st_mtime, timezone.utc).isoformat(),
            sha256=scanner_mod.compute_file_sha256(file_path),
            extracted_text=text,
            extraction_status=status,
        )

    def scan_and_plan(
        self,
        target_dir: Path,
        progress_cb: Optional[Callable[[int, int, int, int, str, str], None]] = None,
    ) -> List[PlannedItem]:
        target_dir = target_dir.resolve()
        files = self.list_top_level_files(target_dir)
        sizes = [f.stat().st_size for f in files]
        total_files = len(files)
        total_bytes = sum(sizes)

        # Stage A (0% -> 50% of bar): Extract text, metadata, and SHA-256 per file
        records = []
        extracted_bytes = 0
        for idx, (fp, f_size) in enumerate(zip(files, sizes)):
            if progress_cb:
                progress_cb(idx, total_files, extracted_bytes // 2, total_bytes, "Reading & extracting text", fp.name)
            try:
                rec = self._scan_single_file(fp)
            except Exception as exc:
                st = fp.stat() if fp.exists() else None
                rec = scanner_mod.FileRecord(
                    path=str(fp.resolve()),
                    name=fp.name,
                    stem=fp.stem,
                    extension=fp.suffix.lower(),
                    size_bytes=st.st_size if st else 0,
                    created_at=datetime.now(timezone.utc).isoformat(),
                    modified_at=datetime.now(timezone.utc).isoformat(),
                    sha256="",
                    extracted_text="",
                    extraction_status=f"ERROR:{type(exc).__name__}",
                )
            records.append(rec)
            extracted_bytes += f_size
            if progress_cb:
                progress_cb(idx + 1, total_files, extracted_bytes // 2, total_bytes, "Reading & extracting text", fp.name)

        self._records_by_path = {str(Path(r.path).resolve()): r for r in records}

        # Stage B (50% -> 100% of bar): Classify in mini-batches of 16 for vectorized e5-small speed + live progress
        results = []
        classified_bytes = 0
        half_bytes = total_bytes // 2
        batch_size = 16
        for start in range(0, len(records), batch_size):
            chunk_recs = records[start : start + batch_size]
            chunk_sizes = sizes[start : start + batch_size]
            if progress_cb:
                progress_cb(
                    start,
                    total_files,
                    half_bytes + (classified_bytes // 2),
                    total_bytes,
                    "Classifying batch",
                    f"{chunk_recs[0].name} (+{len(chunk_recs)-1} more)" if len(chunk_recs) > 1 else chunk_recs[0].name,
                )
            self.clf.fast_only = self.fast_only
            chunk_res = self.clf.classify_batch(chunk_recs)
            results.extend(chunk_res)
            classified_bytes += sum(chunk_sizes)
            if progress_cb:
                progress_cb(
                    min(total_files, start + len(chunk_recs)),
                    total_files,
                    half_bytes + (classified_bytes // 2),
                    total_bytes,
                    "Classifying batch",
                    chunk_recs[-1].name,
                )

        if progress_cb:
            progress_cb(total_files, total_files, total_bytes, total_bytes, "Done", "")

        plan: List[PlannedItem] = []
        for idx, (rec, res) in enumerate(zip(records, results)):
            tags = res.tags or []
            subcat = next((t.split(":", 1)[1] for t in tags if t.startswith("subcategory:")), "")
            if not subcat:
                subcat = predict_taxonomy_subcategory(res.category, rec)
            reason_txt = next((t.split(":", 1)[1] for t in tags if t.startswith("reason:")), "") or f"Classified via {res.matched_by}"
            rule_txt = next((t.split(":", 1)[1] for t in tags if t.startswith("rule:")), "") or res.matched_by
            plan.append(
                PlannedItem(
                    item_id=idx,
                    filename=rec.name,
                    source_path=str(Path(rec.path).resolve()),
                    sha256=rec.sha256 or "",
                    extension=(rec.extension or "").lower(),
                    size_bytes=int(getattr(rec, "size_bytes", 0) or 0),
                    category=res.category,
                    subcategory=subcat,
                    confidence=round(float(res.confidence), 4),
                    matched_by=res.matched_by,
                    needs_review=bool(res.needs_review),
                    user_overridden=False,
                    explanation=reason_txt,
                    rule_id=rule_txt,
                )
            )
        return plan

    def override_item_category(
        self,
        plan: List[PlannedItem],
        item_id: int,
        new_category: str,
        new_subcategory: Optional[str] = None,
    ) -> PlannedItem:
        if new_category not in VALID_CATEGORIES:
            raise ValueError(f"Unsupported category: {new_category}")
        target = next((x for x in plan if x.item_id == item_id), None)
        if target is None:
            raise KeyError(f"Item id {item_id} not found in current scan plan.")

        rec = self._records_by_path.get(target.source_path)
        if rec is None:
            rec = self._scan_single_file(Path(target.source_path))

        subcat = new_subcategory or (
            predict_taxonomy_subcategory(new_category, rec)
            if rec is not None
            else DEFAULT_SUBCATEGORY.get(new_category, "Miscellaneous")
        )

        if rec is not None:
            vec = self.clf.embed_record(rec)
            self.clf.correction_mem.record_correction(rec, vec, new_category, subcat)
        if target.rule_id and new_category != target.category:
            self.clf.correction_mem.record_rule_strike(target.rule_id)

        target.category = new_category
        target.subcategory = subcat
        target.confidence = 1.0
        target.matched_by = "user_override"
        target.explanation = f"User corrected to {new_category}/{subcat}"
        target.needs_review = False
        target.user_overridden = True
        return target

    @staticmethod
    def group_plan(plan: List[PlannedItem]) -> Dict[str, object]:
        ready_by_category: Dict[str, List[PlannedItem]] = defaultdict(list)
        review_items: List[PlannedItem] = []
        for item in plan:
            if item.needs_review:
                review_items.append(item)
            else:
                ready_by_category[item.category].append(item)
        return {
            "ready_by_category": dict(sorted(ready_by_category.items())),
            "review_items": review_items,
            "ready_count": sum(len(v) for v in ready_by_category.values()),
            "review_count": len(review_items),
        }

    @staticmethod
    def _unique_destination(dest: Path) -> Path:
        if not dest.exists():
            return dest
        stem, suffix = dest.stem, dest.suffix
        counter = 1
        while True:
            cand = dest.with_name(f"{stem}_{counter}{suffix}")
            if not cand.exists():
                return cand
            counter += 1

    def execute_moves(
        self,
        target_dir: Path,
        plan: List[PlannedItem],
        include_review: bool = False,
    ) -> Dict[str, object]:
        target_dir = target_dir.resolve()
        dest_root = target_dir / "Organized"
        history_path = target_dir / ".organizer_history.json"
        history: List[dict] = json.loads(history_path.read_text(encoding="utf-8")) if history_path.exists() else []

        moved_records: List[dict] = []
        skipped_review: List[str] = []
        batch_entry = {
            "batch_id": datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"),
            "moved_count": 0,
            "moves": moved_records,
        }

        def _flush_history() -> None:
            if not moved_records:
                return
            batch_entry["moved_count"] = len(moved_records)
            if not history or history[-1].get("batch_id") != batch_entry["batch_id"]:
                history.append(batch_entry)
            else:
                history[-1] = batch_entry
            history_path.write_text(json.dumps(history, indent=2), encoding="utf-8")

        try:
            for item in plan:
                src = Path(item.source_path)
                if not src.exists():
                    continue
                if item.needs_review and not include_review:
                    skipped_review.append(item.filename)
                    continue

                dest = self._unique_destination(dest_root / item.category / item.subcategory / item.filename)
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(src), str(dest))
                moved_records.append(
                    {
                        "filename": item.filename,
                        "from": str(src),
                        "to": str(dest),
                        "category": item.category,
                        "subcategory": item.subcategory,
                        "user_overridden": item.user_overridden,
                    }
                )
                _flush_history()
        finally:
            _flush_history()

        return {
            "moved_count": len(moved_records),
            "skipped_review_count": len(skipped_review),
            "dest_root": str(dest_root),
            "history_path": str(history_path),
        }

    def undo_last_batch(self, target_dir: Path) -> Dict[str, object]:
        target_dir = target_dir.resolve()
        history_path = target_dir / ".organizer_history.json"
        if not history_path.exists():
            return {"restored_count": 0, "message": "No undo history found in this folder."}

        history: List[dict] = json.loads(history_path.read_text(encoding="utf-8"))
        if not history:
            return {"restored_count": 0, "message": "Undo history is empty."}

        last_batch = history.pop()
        restored = 0
        renamed_conflicts = 0
        created_dirs = set()

        for entry in reversed(last_batch.get("moves", [])):
            cur = Path(entry["to"])
            orig = Path(entry["from"])
            if cur.exists():
                created_dirs.add(cur.parent)
                created_dirs.add(cur.parent.parent)
                orig.parent.mkdir(parents=True, exist_ok=True)
                restore_target = orig
                if restore_target.exists():
                    restore_target = self._unique_destination(
                        orig.parent / f"{orig.stem}_restored{orig.suffix}"
                    )
                    renamed_conflicts += 1
                shutil.move(str(cur), str(restore_target))
                restored += 1

        dest_root = target_dir / "Organized"
        for d in sorted(created_dirs, key=lambda p: len(str(p)), reverse=True):
            if d.exists() and d != target_dir and not any(d.iterdir()):
                d.rmdir()
        if dest_root.exists() and not any(dest_root.iterdir()):
            dest_root.rmdir()

        history_path.write_text(json.dumps(history, indent=2), encoding="utf-8")
        return {
            "restored_count": restored,
            "renamed_conflicts": renamed_conflicts,
            "batch_id": last_batch.get("batch_id", ""),
            "remaining_batches": len(history),
        }
