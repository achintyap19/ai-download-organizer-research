from __future__ import annotations

import html
import urllib.parse
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import List

from app.organizer_engine import LocalFileOrganizerEngine, PlannedItem
from cascade_classifier import VALID_CATEGORIES

ENGINE = LocalFileOrganizerEngine(use_vision=False)
TARGET_FOLDER: str = str((Path.home() / "Downloads").resolve())
CURRENT_PLAN: List[PlannedItem] = []
STATUS_BANNER: str = ""


def _fmt_size(num_bytes: int) -> str:
    if num_bytes < 1024:
        return f"{num_bytes} B"
    if num_bytes < 1024 * 1024:
        return f"{num_bytes / 1024:.1f} KB"
    return f"{num_bytes / (1024 * 1024):.1f} MB"


def _render_item_row(item: PlannedItem, is_review: bool = False) -> str:
    cat_opts = "".join(
        f'<option value="{c}" {"selected" if c == item.category else ""}>{c}</option>'
        for c in sorted(VALID_CATEGORIES)
    )
    badge = (
        '<span style="background:#fef3c7;color:#92400e;padding:2px 8px;border-radius:999px;font-size:12px;font-weight:600;">Needs Review</span>'
        if is_review
        else (
            '<span style="background:#dbeafe;color:#1e40af;padding:2px 8px;border-radius:999px;font-size:12px;font-weight:600;">User Fixed</span>'
            if item.user_overridden
            else '<span style="background:#dcfce7;color:#166534;padding:2px 8px;border-radius:999px;font-size:12px;font-weight:600;">Ready</span>'
        )
    )
    return f"""
    <tr>
      <td style="padding:9px 12px;border-bottom:1px solid #e5e7eb;font-weight:500;">{html.escape(item.filename)}</td>
      <td style="padding:9px 12px;border-bottom:1px solid #e5e7eb;color:#6b7280;font-size:13px;">{_fmt_size(item.size_bytes)}</td>
      <td style="padding:9px 12px;border-bottom:1px solid #e5e7eb;"><code>Organized/{html.escape(item.category)}/{html.escape(item.subcategory)}/</code></td>
      <td style="padding:9px 12px;border-bottom:1px solid #e5e7eb;">{item.confidence:.2f}</td>
      <td style="padding:9px 12px;border-bottom:1px solid #e5e7eb;">{badge}</td>
      <td style="padding:9px 12px;border-bottom:1px solid #e5e7eb;font-size:12px;color:#6b7280;">{html.escape(item.matched_by)}</td>
      <td style="padding:9px 12px;border-bottom:1px solid #e5e7eb;">
        <form method="POST" action="/override" style="display:flex;gap:6px;margin:0;">
          <input type="hidden" name="item_id" value="{item.item_id}" />
          <select name="category" style="padding:4px 6px;border:1px solid #d1d5db;border-radius:4px;font-size:13px;">{cat_opts}</select>
          <button type="submit" style="padding:4px 10px;background:#2563eb;color:white;border:none;border-radius:4px;cursor:pointer;font-size:13px;">Apply &amp; Learn</button>
        </form>
      </td>
    </tr>
    """


def render_html() -> str:
    grouped = ENGINE.group_plan(CURRENT_PLAN)
    ready_by_cat = grouped["ready_by_category"]
    review_items = grouped["review_items"]
    ready_count = grouped["ready_count"]
    review_count = grouped["review_count"]
    mem_count = len(ENGINE.clf.correction_mem.entries)

    banner = (
        f'<div style="background:#eff6ff;border:1px solid #bfdbfe;color:#1e3a8a;padding:12px 16px;border-radius:8px;margin-bottom:16px;font-weight:500;">{html.escape(STATUS_BANNER)}</div>'
        if STATUS_BANNER
        else ""
    )

    # Separate Uncertain / Review List section
    review_section = ""
    if review_items:
        r_rows = "".join(_render_item_row(x, is_review=True) for x in review_items)
        review_section = f"""
        <div style="background:#fffbeb;border:1px solid #fcd34d;border-radius:10px;margin-bottom:24px;overflow:hidden;">
          <div style="padding:12px 16px;background:#fef3c7;border-bottom:1px solid #fcd34d;display:flex;justify-content:space-between;align-items:center;">
            <strong style="color:#92400e;">Uncertain / Review Queue ({review_count} files — held back from automatic move)</strong>
            <span style="font-size:12px;color:#92400e;">Assign a category to move &amp; save to Correction Memory</span>
          </div>
          <table style="width:100%;border-collapse:collapse;text-align:left;font-size:14px;">
            <thead style="background:#fef9c3;">
              <tr>
                <th style="padding:8px 12px;">File</th>
                <th style="padding:8px 12px;">Size</th>
                <th style="padding:8px 12px;">Suggested Folder</th>
                <th style="padding:8px 12px;">Conf</th>
                <th style="padding:8px 12px;">Status</th>
                <th style="padding:8px 12px;">Engine</th>
                <th style="padding:8px 12px;">Change Category</th>
              </tr>
            </thead>
            <tbody>{r_rows}</tbody>
          </table>
        </div>
        """

    # Grouped by Category sections
    cat_sections = []
    for cat, items in ready_by_cat.items():
        rows = "".join(_render_item_row(x, is_review=False) for x in items)
        cat_sections.append(
            f"""
            <div style="background:white;border:1px solid #e5e7eb;border-radius:10px;margin-bottom:16px;overflow:hidden;box-shadow:0 1px 2px rgba(0,0,0,0.04);">
              <div style="padding:10px 16px;background:#f3f4f6;border-bottom:1px solid #e5e7eb;display:flex;justify-content:space-between;align-items:center;">
                <strong style="font-size:15px;">{html.escape(cat)}</strong>
                <span style="background:#e5e7eb;color:#374151;padding:2px 10px;border-radius:999px;font-size:12px;font-weight:600;">{len(items)} file(s)</span>
              </div>
              <table style="width:100%;border-collapse:collapse;text-align:left;font-size:14px;">
                <thead style="background:#f9fafb;color:#4b5563;font-size:12px;">
                  <tr>
                    <th style="padding:8px 12px;">File</th>
                    <th style="padding:8px 12px;">Size</th>
                    <th style="padding:8px 12px;">Destination Subfolder</th>
                    <th style="padding:8px 12px;">Conf</th>
                    <th style="padding:8px 12px;">Status</th>
                    <th style="padding:8px 12px;">Engine</th>
                    <th style="padding:8px 12px;">Change Category</th>
                  </tr>
                </thead>
                <tbody>{rows}</tbody>
              </table>
            </div>
            """
        )

    empty_state = (
        '<div style="background:white;border:1px dashed #d1d5db;border-radius:10px;padding:36px;text-align:center;color:#6b7280;">Enter a local folder path above and click <strong>Scan &amp; Preview</strong> to inspect files offline.</div>'
        if not CURRENT_PLAN
        else ""
    )

    return f"""<!DOCTYPE html>
<html>
<head>
  <meta charset="utf-8" />
  <title>Local AI File Organizer (v1 — 100% Offline)</title>
</head>
<body style="font-family:system-ui,-apple-system,sans-serif;max-width:1260px;margin:28px auto;padding:0 20px;color:#111827;background:#f8fafc;">
  <div style="display:flex;justify-content:space-between;align-items:baseline;flex-wrap:wrap;margin-bottom:8px;">
    <h1 style="margin:0;font-size:24px;">Local AI File Organizer <span style="font-size:13px;background:#dcfce7;color:#166534;padding:3px 10px;border-radius:999px;vertical-align:middle;">100% Offline</span></h1>
    <div style="font-size:13px;color:#4b5563;">Correction Memory: <strong>{mem_count}</strong> learned examples</div>
  </div>
  <p style="color:#4b5563;margin-top:0;margin-bottom:18px;font-size:14px;">
    Hybrid Cascade: Local Rules + <code>multilingual-e5-small</code> &rarr; Local Ollama <code>qwen3.5:4b</code> (+ optional Vision VLM)
  </p>

  {banner}

  <div style="background:white;padding:16px;border-radius:10px;border:1px solid #e5e7eb;box-shadow:0 1px 3px rgba(0,0,0,0.06);margin-bottom:20px;">
    <form method="POST" action="/scan" style="display:flex;gap:10px;align-items:center;flex-wrap:wrap;">
      <label style="font-weight:600;font-size:14px;">Folder:</label>
      <input type="text" name="folder" value="{html.escape(TARGET_FOLDER)}" style="flex:1;min-width:360px;padding:8px 12px;border:1px solid #d1d5db;border-radius:6px;font-size:14px;" />
      <label style="display:flex;align-items:center;gap:5px;font-size:13px;color:#374151;cursor:pointer;">
        <input type="checkbox" name="vision" value="1" {"checked" if ENGINE.clf.use_vision_for_sparse_images else ""} /> Vision VLM on sparse images
      </label>
      <button type="submit" style="padding:8px 18px;background:#111827;color:white;border:none;border-radius:6px;cursor:pointer;font-weight:600;font-size:14px;">Scan &amp; Preview</button>
    </form>

    <div style="display:flex;gap:12px;margin-top:14px;padding-top:12px;border-top:1px solid #f3f4f6;align-items:center;flex-wrap:wrap;">
      <form method="POST" action="/confirm_move" style="margin:0;" onsubmit="return confirm('Move {ready_count} ready file(s) into Organized/<Category>/<Subcategory>/?');">
        <button type="submit" {"disabled" if ready_count == 0 else ""} style="padding:8px 18px;background:{"#16a34a" if ready_count > 0 else "#9ca3af"};color:white;border:none;border-radius:6px;cursor:{"pointer" if ready_count > 0 else "not-allowed"};font-weight:600;font-size:14px;">
          Confirm &amp; Move Ready Files ({ready_count})
        </button>
      </form>
      <form method="POST" action="/undo" style="margin:0;">
        <button type="submit" style="padding:8px 16px;background:#dc2626;color:white;border:none;border-radius:6px;cursor:pointer;font-weight:600;font-size:14px;">
          Undo Last Move
        </button>
      </form>
      <span style="font-size:13px;color:#6b7280;">Ready: <strong>{ready_count}</strong> | Needs Review (held back): <strong>{review_count}</strong></span>
    </div>
  </div>

  {review_section}
  {"".join(cat_sections)}
  {empty_state}
</body>
</html>"""


class OrganizerHTTPHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args) -> None:
        return

    def _redirect(self, msg: str) -> None:
        global STATUS_BANNER
        STATUS_BANNER = msg
        self.send_response(303)
        self.send_header("Location", "/")
        self.end_headers()

    def do_GET(self) -> None:
        body = render_html().encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self) -> None:
        global TARGET_FOLDER, CURRENT_PLAN
        length = int(self.headers.get("Content-Length", "0"))
        form = urllib.parse.parse_qs(self.rfile.read(length).decode("utf-8"))

        if self.path == "/scan":
            folder = form.get("folder", [TARGET_FOLDER])[0].strip()
            TARGET_FOLDER = folder
            ENGINE.clf.use_vision_for_sparse_images = "vision" in form
            try:
                CURRENT_PLAN = ENGINE.scan_and_plan(Path(folder))
                g = ENGINE.group_plan(CURRENT_PLAN)
                self._redirect(
                    f"Scanned {len(CURRENT_PLAN)} files in '{folder}' — {g['ready_count']} ready to move, {g['review_count']} in review queue."
                )
            except Exception as exc:
                self._redirect(f"Scan error: {exc}")

        elif self.path == "/override":
            item_id = int(form.get("item_id", ["-1"])[0])
            new_cat = form.get("category", ["Other"])[0]
            try:
                updated = ENGINE.override_item_category(CURRENT_PLAN, item_id, new_cat)
                self._redirect(
                    f"Updated '{updated.filename}' -> {updated.category}/{updated.subcategory} and saved to Correction Memory ({len(ENGINE.clf.correction_mem.entries)} total)."
                )
            except Exception as exc:
                self._redirect(f"Override error: {exc}")

        elif self.path == "/confirm_move":
            if not CURRENT_PLAN:
                self._redirect("Run Scan & Preview before moving files.")
                return
            res = ENGINE.execute_moves(Path(TARGET_FOLDER), CURRENT_PLAN, include_review=False)
            CURRENT_PLAN = ENGINE.scan_and_plan(Path(TARGET_FOLDER))
            self._redirect(
                f"Moved {res['moved_count']} files into Organized/. Held back {res['skipped_review_count']} review file(s)."
            )

        elif self.path == "/undo":
            res = ENGINE.undo_last_batch(Path(TARGET_FOLDER))
            if Path(TARGET_FOLDER).exists():
                CURRENT_PLAN = ENGINE.scan_and_plan(Path(TARGET_FOLDER))
            self._redirect(
                f"Undo complete: restored {res.get('restored_count', 0)} file(s) to original locations."
            )


def main() -> None:
    host, port = "127.0.0.1", 8501
    server = HTTPServer((host, port), OrganizerHTTPHandler)
    print(f"Local AI File Organizer (v1 Offline) running at http://{host}:{port}")
    print("Press Ctrl+C to stop.")
    server.serve_forever()


if __name__ == "__main__":
    main()
