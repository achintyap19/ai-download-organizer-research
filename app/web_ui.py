from __future__ import annotations

import html
import json
import threading
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Dict, List

from app.organizer_engine import LocalFileOrganizerEngine, PlannedItem
from cascade_classifier import VALID_CATEGORIES

ENGINE = LocalFileOrganizerEngine(use_vision=False, fast_only=False)
TARGET_FOLDER: str = str((Path.home() / "Downloads").resolve())
CURRENT_PLAN: List[PlannedItem] = []
STATUS_BANNER: str = ""

SCAN_LOCK = threading.Lock()
SCAN_STATE: Dict[str, object] = {
    "running": False,
    "done": False,
    "error": "",
    "phase": "",
    "current_file": "",
    "scanned_files": 0,
    "total_files": 0,
    "scanned_bytes": 0,
    "total_bytes": 0,
}


def _fmt_size(num_bytes: int) -> str:
    if num_bytes < 1024:
        return f"{num_bytes} B"
    if num_bytes < 1024 * 1024:
        return f"{num_bytes / 1024:.1f} KB"
    if num_bytes < 1024 * 1024 * 1024:
        return f"{num_bytes / (1024 * 1024):.2f} MB"
    return f"{num_bytes / (1024 * 1024 * 1024):.2f} GB"


def _run_scan_worker(folder_str: str) -> None:
    global CURRENT_PLAN, STATUS_BANNER
    try:
        target = Path(folder_str)
        stats = ENGINE.measure_folder(target)
        with SCAN_LOCK:
            SCAN_STATE.update(
                {
                    "running": True,
                    "done": False,
                    "error": "",
                    "phase": "Reading & extracting text...",
                    "current_file": "",
                    "scanned_files": 0,
                    "total_files": stats["total_files"],
                    "scanned_bytes": 0,
                    "total_bytes": stats["total_bytes"],
                }
            )

        def on_progress(s_files: int, t_files: int, s_bytes: int, t_bytes: int, phase: str, fname: str) -> None:
            if fname:
                print(f"[{phase}] {s_files}/{t_files} ({_fmt_size(s_bytes)} / {_fmt_size(t_bytes)}) - {fname}", flush=True)
            with SCAN_LOCK:
                SCAN_STATE.update(
                    {
                        "scanned_files": s_files,
                        "total_files": t_files,
                        "scanned_bytes": s_bytes,
                        "total_bytes": t_bytes,
                        "phase": phase,
                        "current_file": fname,
                    }
                )

        plan = ENGINE.scan_and_plan(target, progress_cb=on_progress)
        CURRENT_PLAN = plan
        g = ENGINE.group_plan(plan)
        STATUS_BANNER = (
            f"Scanned {len(plan)} files ({_fmt_size(stats['total_bytes'])}) in '{folder_str}' — "
            f"{g['ready_count']} ready to move, {g['review_count']} in review queue."
        )
        with SCAN_LOCK:
            SCAN_STATE["running"] = False
            SCAN_STATE["done"] = True
    except Exception as exc:
        STATUS_BANNER = f"Scan error: {exc}"
        with SCAN_LOCK:
            SCAN_STATE["running"] = False
            SCAN_STATE["done"] = True
            SCAN_STATE["error"] = str(exc)


def _render_item_row(item: PlannedItem, is_review: bool = False) -> str:
    cat_opts = "".join(
        f'<option value="{c}" {"selected" if c == item.category else ""}>{c}</option>'
        for c in sorted(VALID_CATEGORIES)
    )
    badge = (
        '<span style="background:#451a03;color:#fbbf24;border:1px solid #92400e;padding:2px 8px;border-radius:999px;font-size:12px;font-weight:600;">Needs Review</span>'
        if is_review
        else (
            '<span style="background:#172554;color:#60a5fa;border:1px solid #1d4ed8;padding:2px 8px;border-radius:999px;font-size:12px;font-weight:600;">User Fixed</span>'
            if item.user_overridden
            else '<span style="background:#052e16;color:#4ade80;border:1px solid #166534;padding:2px 8px;border-radius:999px;font-size:12px;font-weight:600;">Ready</span>'
        )
    )
    return f"""
    <tr>
      <td style="padding:9px 12px;border-bottom:1px solid #334155;font-weight:500;color:#f1f5f9;">{html.escape(item.filename)}</td>
      <td style="padding:9px 12px;border-bottom:1px solid #334155;color:#94a3b8;font-size:13px;">{_fmt_size(item.size_bytes)}</td>
      <td style="padding:9px 12px;border-bottom:1px solid #334155;"><code style="background:#0f172a;color:#38bdf8;padding:2px 6px;border-radius:4px;font-size:13px;">Organized/{html.escape(item.category)}/{html.escape(item.subcategory)}/</code></td>
      <td style="padding:9px 12px;border-bottom:1px solid #334155;color:#e2e8f0;">{item.confidence:.2f}</td>
      <td style="padding:9px 12px;border-bottom:1px solid #334155;">{badge}</td>
      <td style="padding:9px 12px;border-bottom:1px solid #334155;font-size:12px;color:#94a3b8;">{html.escape(item.matched_by)}</td>
      <td style="padding:9px 12px;border-bottom:1px solid #334155;">
        <form method="POST" action="/override" style="display:flex;gap:6px;margin:0;">
          <input type="hidden" name="item_id" value="{item.item_id}" />
          <select name="category" style="padding:4px 6px;background:#0f172a;color:#f1f5f9;border:1px solid #475569;border-radius:4px;font-size:13px;">{cat_opts}</select>
          <button type="submit" style="padding:4px 10px;background:#2563eb;color:white;border:none;border-radius:4px;cursor:pointer;font-size:13px;font-weight:500;">Apply &amp; Learn</button>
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
    total_plan_bytes = sum(x.size_bytes for x in CURRENT_PLAN)

    with SCAN_LOCK:
        is_scanning = bool(SCAN_STATE["running"])
        s_files = int(SCAN_STATE["scanned_files"])
        t_files = int(SCAN_STATE["total_files"])
        s_bytes = int(SCAN_STATE["scanned_bytes"])
        t_bytes = int(SCAN_STATE["total_bytes"])

    banner = (
        f'<div style="background:#172554;border:1px solid #1d4ed8;color:#93c5fd;padding:12px 16px;border-radius:8px;margin-bottom:16px;font-weight:500;">{html.escape(STATUS_BANNER)}</div>'
        if (STATUS_BANNER and not is_scanning)
        else ""
    )

    progress_box = f"""
    <div id="progressBox" style="display:{"block" if is_scanning else "none"};background:#1e293b;border:1px solid #3b82f6;border-radius:10px;padding:16px;margin-bottom:20px;">
      <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;font-size:14px;">
        <strong id="progPhase" style="color:#60a5fa;">Initializing scan...</strong>
        <span id="progStats" style="color:#e2e8f0;font-weight:600;">{s_files} / {t_files} files &bull; {_fmt_size(s_bytes)} / {_fmt_size(t_bytes)}</span>
      </div>
      <div style="width:100%;height:14px;background:#0f172a;border-radius:999px;overflow:hidden;border:1px solid #334155;">
        <div id="progBar" style="width:0%;height:100%;background:linear-gradient(90deg,#2563eb,#38bdf8);transition:width 0.2s ease;"></div>
      </div>
      <div style="display:flex;justify-content:space-between;margin-top:8px;font-size:12px;color:#94a3b8;">
        <span id="progFile">Waiting...</span>
        <span id="progPct">0%</span>
      </div>
    </div>
    """

    review_section = ""
    if review_items and not is_scanning:
        r_rows = "".join(_render_item_row(x, is_review=True) for x in review_items)
        review_section = f"""
        <div style="background:#1e293b;border:1px solid #b45309;border-radius:10px;margin-bottom:24px;overflow:hidden;">
          <div style="padding:12px 16px;background:#451a03;border-bottom:1px solid #b45309;display:flex;justify-content:space-between;align-items:center;">
            <strong style="color:#fbbf24;">Uncertain / Review Queue ({review_count} files — held back from automatic move)</strong>
            <span style="font-size:12px;color:#fcd34d;">Assign a category to move &amp; save to Correction Memory</span>
          </div>
          <table style="width:100%;border-collapse:collapse;text-align:left;font-size:14px;">
            <thead style="background:#0f172a;color:#cbd5e1;font-size:12px;">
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

    cat_sections = []
    if not is_scanning:
        for cat, items in ready_by_cat.items():
            cat_bytes = sum(x.size_bytes for x in items)
            rows = "".join(_render_item_row(x, is_review=False) for x in items)
            cat_sections.append(
                f"""
                <div style="background:#1e293b;border:1px solid #334155;border-radius:10px;margin-bottom:16px;overflow:hidden;box-shadow:0 2px 6px rgba(0,0,0,0.25);">
                  <div style="padding:10px 16px;background:#0f172a;border-bottom:1px solid #334155;display:flex;justify-content:space-between;align-items:center;">
                    <strong style="font-size:15px;color:#f8fafc;">{html.escape(cat)}</strong>
                    <span style="background:#334155;color:#e2e8f0;padding:2px 10px;border-radius:999px;font-size:12px;font-weight:600;">{len(items)} file(s) &bull; {_fmt_size(cat_bytes)}</span>
                  </div>
                  <table style="width:100%;border-collapse:collapse;text-align:left;font-size:14px;">
                    <thead style="background:#162032;color:#94a3b8;font-size:12px;">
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
        '<div style="background:#1e293b;border:1px dashed #475569;border-radius:10px;padding:36px;text-align:center;color:#94a3b8;">Enter a local folder path above and click <strong style="color:#f1f5f9;">Scan &amp; Preview</strong> to inspect files offline.</div>'
        if (not CURRENT_PLAN and not is_scanning)
        else ""
    )

    return f"""<!DOCTYPE html>
<html style="color-scheme:dark;">
<head>
  <meta charset="utf-8" />
  <title>Local AI File Organizer (v1 — 100% Offline)</title>
</head>
<body style="font-family:system-ui,-apple-system,sans-serif;max-width:1260px;margin:28px auto;padding:0 20px;color:#f1f5f9;background:#0f172a;">
  <div style="display:flex;justify-content:space-between;align-items:baseline;flex-wrap:wrap;margin-bottom:8px;">
    <h1 style="margin:0;font-size:24px;color:#f8fafc;">Local AI File Organizer <span style="font-size:13px;background:#052e16;color:#4ade80;border:1px solid #166534;padding:3px 10px;border-radius:999px;vertical-align:middle;">100% Offline</span></h1>
    <div style="font-size:13px;color:#94a3b8;">Correction Memory: <strong style="color:#f8fafc;">{mem_count}</strong> learned examples</div>
  </div>
  <p style="color:#94a3b8;margin-top:0;margin-bottom:18px;font-size:14px;">
    Hybrid Cascade: Local Rules + <code style="background:#1e293b;color:#38bdf8;padding:2px 6px;border-radius:4px;">multilingual-e5-small</code> &rarr; Local Ollama <code style="background:#1e293b;color:#38bdf8;padding:2px 6px;border-radius:4px;">qwen3.5:4b</code> (+ optional Vision VLM)
  </p>

  {banner}
  {progress_box}

  <div style="background:#1e293b;padding:16px;border-radius:10px;border:1px solid #334155;box-shadow:0 2px 6px rgba(0,0,0,0.25);margin-bottom:20px;">
    <form id="scanForm" method="POST" action="/scan" onsubmit="startAsyncScan(event)" style="display:flex;gap:10px;align-items:center;flex-wrap:wrap;">
      <label style="font-weight:600;font-size:14px;color:#e2e8f0;">Folder:</label>
      <input type="text" name="folder" value="{html.escape(TARGET_FOLDER)}" style="flex:1;min-width:340px;padding:8px 12px;background:#0f172a;color:#f8fafc;border:1px solid #475569;border-radius:6px;font-size:14px;" />
      <label style="display:flex;align-items:center;gap:5px;font-size:13px;color:#cbd5e1;cursor:pointer;">
        <input type="checkbox" name="vision" value="1" {"checked" if ENGINE.clf.use_vision_for_sparse_images else ""} /> Vision VLM on sparse images
      </label>
      <label style="display:flex;align-items:center;gap:5px;font-size:13px;color:#cbd5e1;cursor:pointer;">
        <input type="checkbox" name="fast_only" value="1" {"checked" if ENGINE.fast_only else ""} /> Fast Mode (Skip LLM, &lt;1s)
      </label>
      <button id="scanBtn" type="submit" {"disabled" if is_scanning else ""} style="padding:8px 18px;background:#3b82f6;color:white;border:none;border-radius:6px;cursor:pointer;font-weight:600;font-size:14px;">{"Scanning..." if is_scanning else "Scan & Preview"}</button>
    </form>

    <div style="display:flex;gap:12px;margin-top:14px;padding-top:12px;border-top:1px solid #334155;align-items:center;flex-wrap:wrap;">
      <form method="POST" action="/confirm_move" style="margin:0;" onsubmit="return confirm('Move {ready_count} ready file(s) into Organized/<Category>/<Subcategory>/?');">
        <button type="submit" {"disabled" if (ready_count == 0 or is_scanning) else ""} style="padding:8px 18px;background:{"#16a34a" if (ready_count > 0 and not is_scanning) else "#334155"};color:{"white" if (ready_count > 0 and not is_scanning) else "#64748b"};border:none;border-radius:6px;cursor:{"pointer" if (ready_count > 0 and not is_scanning) else "not-allowed"};font-weight:600;font-size:14px;">
          Confirm &amp; Move Ready Files ({ready_count})
        </button>
      </form>
      <form method="POST" action="/undo" style="margin:0;">
        <button type="submit" {"disabled" if is_scanning else ""} style="padding:8px 16px;background:#dc2626;color:white;border:none;border-radius:6px;cursor:pointer;font-weight:600;font-size:14px;">
          Undo Last Move
        </button>
      </form>
      <span style="font-size:13px;color:#94a3b8;">
        Total Folder Scanned: <strong style="color:#38bdf8;">{_fmt_size(total_plan_bytes)}</strong> |
        Ready: <strong style="color:#4ade80;">{ready_count}</strong> |
        Needs Review: <strong style="color:#fbbf24;">{review_count}</strong>
      </span>
    </div>
  </div>

  {review_section}
  {"".join(cat_sections)}
  {empty_state}

  <script>
    let pollTimer = null;
    function fmtBytes(b) {{
      if (b < 1024) return b + " B";
      if (b < 1048576) return (b / 1024).toFixed(1) + " KB";
      if (b < 1073741824) return (b / 1048576).toFixed(2) + " MB";
      return (b / 1073741824).toFixed(2) + " GB";
    }}

    function startPolling() {{
      document.getElementById('progressBox').style.display = 'block';
      document.getElementById('scanBtn').disabled = true;
      document.getElementById('scanBtn').innerText = 'Scanning...';
      if (pollTimer) clearInterval(pollTimer);
      pollTimer = setInterval(async () => {{
        try {{
          const r = await fetch('/progress?t=' + Date.now(), {{cache: 'no-store'}});
          const d = await r.json();
          const pct = d.total_bytes > 0
            ? Math.min(100, Math.round((d.scanned_bytes / d.total_bytes) * 100))
            : (d.total_files > 0 ? Math.min(100, Math.round((d.scanned_files / d.total_files) * 100)) : 0);
          document.getElementById('progBar').style.width = pct + '%';
          document.getElementById('progPct').innerText = pct + '%';
          document.getElementById('progPhase').innerText = d.phase || 'Scanning...';
          document.getElementById('progStats').innerText =
            d.scanned_files + ' / ' + d.total_files + ' files \u2022 ' + fmtBytes(d.scanned_bytes) + ' / ' + fmtBytes(d.total_bytes);
          document.getElementById('progFile').innerText = d.current_file ? ('Current: ' + d.current_file) : 'Processing...';
          if (!d.running && d.done) {{
            clearInterval(pollTimer);
            window.location.href = '/';
          }}
        }} catch (e) {{}}
      }}, 250);
    }}

    async function startAsyncScan(ev) {{
      ev.preventDefault();
      const formEl = document.getElementById('scanForm');
      const body = new URLSearchParams(new FormData(formEl));
      document.getElementById('progPhase').innerText = 'Starting scan...';
      startPolling();
      await fetch('/scan', {{
        method: 'POST',
        headers: {{'Content-Type': 'application/x-www-form-urlencoded'}},
        body: body.toString()
      }});
    }}

    const activeScan = {"true" if is_scanning else "false"};
    if (activeScan) {{ startPolling(); }}
  </script>
</body>
</html>"""


class OrganizerHTTPHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args) -> None:
        return

    def _redirect(self, msg: str = "") -> None:
        global STATUS_BANNER
        if msg:
            STATUS_BANNER = msg
        self.send_response(303)
        self.send_header("Location", "/")
        self.end_headers()

    def do_GET(self) -> None:
        if self.path.startswith("/progress"):
            with SCAN_LOCK:
                payload = json.dumps(SCAN_STATE).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            return

        body = render_html().encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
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
            ENGINE.fast_only = "fast_only" in form
            try:
                stats = ENGINE.measure_folder(Path(folder))
            except Exception as exc:
                self._redirect(f"Folder error: {exc}")
                return
            if stats["total_files"] == 0:
                org_dir = Path(folder) / "Organized"
                hint = " (Files were already moved into Organized/ — click Undo Last Move or pick another folder.)" if org_dir.exists() else ""
                self._redirect(f"0 top-level files found in '{folder}'.{hint}")
                return
            with SCAN_LOCK:
                if SCAN_STATE["running"]:
                    self._redirect()
                    return
                SCAN_STATE.update(
                    {
                        "running": True,
                        "done": False,
                        "error": "",
                        "phase": "Starting scan...",
                        "current_file": "",
                        "scanned_files": 0,
                        "total_files": stats["total_files"],
                        "scanned_bytes": 0,
                        "total_bytes": stats["total_bytes"],
                    }
                )
            print(f"[WebUI] Starting scan of {stats['total_files']} files ({_fmt_size(stats['total_bytes'])}) in {folder}", flush=True)
            threading.Thread(target=_run_scan_worker, args=(folder,), daemon=True).start()
            self._redirect()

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
    server = ThreadingHTTPServer((host, port), OrganizerHTTPHandler)
    print(f"Local AI File Organizer (v1 Offline + Live Progress Bar) running at http://{host}:{port}")
    print("Press Ctrl+C to stop.")
    server.serve_forever()


if __name__ == "__main__":
    main()
