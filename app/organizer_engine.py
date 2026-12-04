from __future__ import annotations

import os

# Enforce strict offline mode before importing transformers / sentence-transformers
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

from shared.scanner import scan_directory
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
    def measure_folder(target_dir: Path) -> Dict[str, int]:
        """Fast stat-only pass to get total top-level file count and byte size before heavy scanning."""
        target_dir = target_dir.resolve()
        if not target_dir.exists() or not target_dir.is_dir():
            raise FileNotFoundError(f"Folder does not exist: {target_dir}")
        total_files = 0
        total_bytes = 0
        with os.scandir(target_dir) as it:
            for entry in it:
                if entry.is_file(follow_symlinks=False) and not entry.name.startswith("."):
                    total_files += 1
                    total_bytes += entry.stat(follow_symlinks=False).st_size
        return {"total_files": total_files, "total_bytes": total_bytes}

    def scan_and_plan(
        self,
        target_dir: Path,
        progress_cb: Optional[Callable[[int, int, int, int, str, str], None]] = None,
    ) -> List[PlannedItem]:
        target_dir = target_dir.resolve()
        stats = self.measure_folder(target_dir)
        total_files = stats["total_files"]
        total_bytes = stats["total_bytes"]

        if progress_cb:
            progress_cb(0, total_files, 0, total_bytes, "Extracting text & metadata...", "")

        # Scan top-level files in target_dir
        records = [
            r for r in scan_directory(target_dir)
            if Path(r.path).resolve().parent == target_dir and not r.name.startswith(".")
        ]
        self._records_by_path = {str(Path(r.path).resolve()): r for r in records}

        # Classify per file so progress bar and MB/GB counter advance in real time
        results = []
        processed_bytes = 0
        for idx, rec in enumerate(records):
            f_size = int(getattr(rec, "size_bytes", 0) or 0)
            if progress_cb:
                progress_cb(idx, len(records), processed_bytes, total_bytes, "Classifying", rec.name)

            if self.fast_only:
                res = self.clf.fast_clf.classify(rec)
            else:
                res = self.clf.classify(rec)
            results.append(res)

            processed_bytes += f_size
            if progress_cb:
                progress_cb(idx + 1, len(records), processed_bytes, total_bytes, "Classifying", rec.name)

        plan: List[PlannedItem] = []
        for idx, (rec, res) in enumerate(zip(records, results)):
            tags = res.tags or []
            subcat = next((t.split(":", 1)[1] for t in tags if t.startswith("subcategory:")), "")
            if not subcat:
                subcat = predict_taxonomy_subcategory(res.category, rec)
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
            scanned = scan_directory(Path(target.source_path).parent)
            rec = next((r for r in scanned if str(Path(r.path).resolve()) == target.source_path), None)

        subcat = new_subcategory or (
            predict_taxonomy_subcategory(new_category, rec)
            if rec is not None
            else DEFAULT_SUBCATEGORY.get(new_category, "Miscellaneous")
        )

        if rec is not None:
            vec = self.clf.embed_record(rec)
            self.clf.correction_mem.record_correction(rec, vec, new_category, subcat)

        target.category = new_category
        target.subcategory = subcat
        target.confidence = 1.0
        target.matched_by = "user_override"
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

        if moved_records:
            history.append(
                {
                    "batch_id": datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"),
                    "moved_count": len(moved_records),
                    "moves": moved_records,
                }
            )
            history_path.write_text(json.dumps(history, indent=2), encoding="utf-8")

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
        created_dirs = set()

        for entry in reversed(last_batch.get("moves", [])):
            cur = Path(entry["to"])
            orig = Path(entry["from"])
            if cur.exists():
                created_dirs.add(cur.parent)
                created_dirs.add(cur.parent.parent)
                orig.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(cur), str(orig))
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
            "batch_id": last_batch.get("batch_id", ""),
            "remaining_batches": len(history),
        }
