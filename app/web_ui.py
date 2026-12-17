from __future__ import annotations

import html
import secrets
import json
import threading
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Dict, List

from app.organizer_engine import LocalFileOrganizerEngine, PlannedItem
import importlib

_cc = importlib.import_module("strategies.05_hybrid_cascade.cascade_classifier")
DEFAULT_SUBCATEGORY = _cc.DEFAULT_SUBCATEGORY
TAXONOMY_SUBCATEGORY_RULES = _cc.TAXONOMY_SUBCATEGORY_RULES
VALID_CATEGORIES = _cc.VALID_CATEGORIES

ENGINE = LocalFileOrganizerEngine(use_vision=False, fast_only=False)
TARGET_FOLDER: str = str((Path.home() / "Downloads").resolve())
CURRENT_PLAN: List[PlannedItem] = []
STATUS_BANNER: str = ""
CSRF_TOKEN: str = secrets.token_urlsafe(32)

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


def _build_subcategory_map() -> Dict[str, List[str]]:
    mapping: Dict[str, List[str]] = {}
    for cat in sorted(VALID_CATEGORIES):
        subs: List[str] = []
        rules = TAXONOMY_SUBCATEGORY_RULES.get(cat, [])
        if isinstance(rules, dict):
            subs.extend(str(k) for k in rules.keys())
        elif isinstance(rules, (list, tuple)):
            for entry in rules:
                if isinstance(entry, dict) and "subcategory" in entry:
                    subs.append(str(entry["subcategory"]))
                elif isinstance(entry, (list, tuple)) and len(entry) >= 2:
                    subs.append(str(entry[1]))
                elif isinstance(entry, str):
                    subs.append(entry)
        default_sub = DEFAULT_SUBCATEGORY.get(cat, "General")
        if default_sub and default_sub not in subs:
            subs.append(default_sub)
        if "General" not in subs:
            subs.append("General")
        seen = set()
        deduped = []
        for s in subs:
            if s and s not in seen:
                seen.add(s)
                deduped.append(s)
        mapping[cat] = deduped
    return mapping


CATEGORY_SUBCATEGORIES: Dict[str, List[str]] = _build_subcategory_map()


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
        offline_hits = sum(1 for it in plan if getattr(it, "matched_by", "") == "05_cascade_ollama_fallback")
        offline_note = (
            f" Warning: Ollama was unreachable for {offline_hits} file(s) — held in Review Queue."
            if offline_hits
            else ""
        )
        STATUS_BANNER = (
            f"Scanned {len(plan)} files ({_fmt_size(stats['total_bytes'])}) in '{folder_str}' — "
            f"{g['ready_count']} ready to move, {g['review_count']} queued for review.{offline_note}"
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
    sorted_cats = sorted(VALID_CATEGORIES)
    cat_options = []
    for c in sorted_cats:
        sel = " selected" if c == item.category else ""
        cat_options.append(f'<option value="{html.escape(c)}"{sel}>{html.escape(c)}</option>')

    sub_list = list(CATEGORY_SUBCATEGORIES.get(item.category, ["General"]))
    if item.subcategory and item.subcategory not in sub_list:
        sub_list.insert(0, item.subcategory)

    sub_options = []
    for s in sub_list:
        sel = " selected" if s == item.subcategory else ""
        sub_options.append(f'<option value="{html.escape(s)}"{sel}>{html.escape(s)}</option>')

    conf_pct = f"{item.confidence * 100:.0f}%"
    badge_cls = "badge-warn" if is_review else "badge-ok"
    row_id = f"row-{item.item_id}"
    dest_preview = f"Organized/{item.category}/{item.subcategory}/"

    return f"""
    <tr id="{row_id}">
      <td class="col-file">
        <div class="file-name" title="{html.escape(item.filename)}">{html.escape(item.filename)}</div>
        <div class="file-meta" style="font-size:12px;color:#93c5fd;margin-top:3px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;" title="{html.escape(item.explanation or item.matched_by)}">{html.escape(item.explanation or item.matched_by)}</div>
      </td>
      <td class="col-conf">
        <span class="badge {badge_cls}">{conf_pct}</span>
        <div class="stage-tag">{html.escape(str(getattr(item, 'stage', '') or ''))}</div>
      </td>
      <td class="col-dest">
        <code class="dest-code" title="{html.escape(dest_preview)}">{html.escape(dest_preview)}</code>
      </td>
      <td class="col-action">
        <form method="post" action="/override" class="override-form"><input type="hidden" name="csrf_token" value="{CSRF_TOKEN}" />
          <input type="hidden" name="item_id" value="{item.item_id}" />
          <select name="category" class="select-input cat-select" data-row="{item.item_id}" onchange="syncSubcategories(this)" aria-label="Category">
            {''.join(cat_options)}
          </select>
          <select name="subcategory" id="sub-{item.item_id}" class="select-input sub-select" aria-label="Subcategory">
            {''.join(sub_options)}
          </select>
          <button type="submit" class="btn btn-secondary btn-sm">Apply</button>
        </form>
      </td>
    </tr>
    """


def render_html() -> str:
    g = ENGINE.group_plan(CURRENT_PLAN)
    ready_items: List[PlannedItem] = [it for it in CURRENT_PLAN if not getattr(it, "needs_review", False)]
    review_items: List[PlannedItem] = [it for it in CURRENT_PLAN if getattr(it, "needs_review", False)]
    cat_counts: Dict[str, int] = {}
    for it in CURRENT_PLAN:
        cat_counts[it.category] = cat_counts.get(it.category, 0) + 1

    with SCAN_LOCK:
        is_running = bool(SCAN_STATE["running"])
        s_files = int(SCAN_STATE["scanned_files"])
        t_files = int(SCAN_STATE["total_files"])
        s_bytes = int(SCAN_STATE["scanned_bytes"])
        t_bytes = int(SCAN_STATE["total_bytes"])
        phase = str(SCAN_STATE["phase"])
        cur_file = str(SCAN_STATE["current_file"])

    pct = int((s_bytes / t_bytes) * 100) if t_bytes > 0 else (int((s_files / t_files) * 100) if t_files > 0 else 0)
    pct = max(0, min(100, pct))
    mem_count = len(ENGINE.clf.correction_mem.entries)

    banner_html = ""
    if STATUS_BANNER:
        banner_html = f"""
        <div class="status-banner" role="status">
          <span class="status-dot"></span>
          <span>{html.escape(STATUS_BANNER)}</span>
        </div>
        """

    progress_display = "block" if is_running else "none"
    progress_html = f"""
    <div id="progressCard" class="card progress-card" style="display:{progress_display};">
      <div class="progress-top">
        <div>
          <div class="eyebrow">ACTIVE PIPELINE</div>
          <div id="progPhase" class="progress-title">{html.escape(phase or 'Scanning directory...')}</div>
        </div>
        <div id="progStats" class="progress-stats">{s_files} / {t_files} files ({_fmt_size(s_bytes)} / {_fmt_size(t_bytes)})</div>
      </div>
      <div class="progress-track">
        <div id="progFill" class="progress-fill" style="width:{pct}%;"></div>
      </div>
      <div id="progFile" class="progress-file">{html.escape(cur_file)}</div>
    </div>
    """

    pills_html = ""
    if cat_counts:
        pills = [
            f'<span class="cat-pill"><span class="cat-pill-name">{html.escape(k)}</span><span class="cat-pill-num">{v}</span></span>'
            for k, v in sorted(cat_counts.items())
        ]
        pills_html = f'<div class="pill-strip">{"".join(pills)}</div>'

    review_section = ""
    if review_items:
        rows = "".join(_render_item_row(it, is_review=True) for it in review_items)
        review_section = f"""
        <section class="card table-card">
          <div class="section-head">
            <div>
              <div class="eyebrow">02 &mdash; HUMAN-IN-THE-LOOP REVIEW</div>
              <h2 class="section-title">Uncertain files held back ({len(review_items)})</h2>
              <p class="section-sub">Adjust category or subcategory below. Every override updates Correction Memory immediately.</p>
            </div>
            <span class="badge badge-warn">Held from auto-move</span>
          </div>
          <div class="table-wrap">
            <table class="data-table">
              <thead>
                <tr>
                  <th class="col-file">File &amp; Signal</th>
                  <th class="col-conf">Confidence</th>
                  <th class="col-dest">Destination Path</th>
                  <th class="col-action">Category &amp; Subcategory</th>
                </tr>
              </thead>
              <tbody>{rows}</tbody>
            </table>
          </div>
        </section>
        """

    corr_entries = ENGINE.clf.correction_mem.entries
    suppressed_rules = {r: cnt for r, cnt in getattr(ENGINE.clf.correction_mem, "rule_strikes", {}).items() if cnt >= 2}
    corr_rows = []
    for idx_c, entry in enumerate(corr_entries):
        c_name = html.escape(str(entry.get("name", "unknown")))
        c_cat = html.escape(str(entry.get("category", "")))
        c_sub = html.escape(str(entry.get("subcategory", "")))
        corr_rows.append(
            f'<tr>'
            f'<td style="padding:8px 12px;font-weight:500;">{c_name}</td>'
            f'<td style="padding:8px 12px;"><span class="badge badge-ok">{c_cat} / {c_sub}</span></td>'
            f'<td style="padding:8px 12px;text-align:right;">'
            f'<form method="post" action="/delete_correction" style="margin:0;display:inline;">'
            f'<input type="hidden" name="csrf_token" value="{CSRF_TOKEN}" />'
            f'<input type="hidden" name="corr_idx" value="{idx_c}" />'
            f'<button type="submit" class="btn btn-secondary btn-sm">Remove</button>'
            f'</form></td></tr>'
        )
    suppressed_html = ""
    if suppressed_rules:
        rule_badges = " ".join(
            f'<span class="badge badge-warn" style="display:inline-flex;align-items:center;gap:8px;">'
            f'{html.escape(r)} (off after {cnt} category fixes)'
            f'<form method="post" action="/reenable_rule" style="margin:0;display:inline;">'
            f'<input type="hidden" name="csrf_token" value="{CSRF_TOKEN}" />'
            f'<input type="hidden" name="rule_id" value="{html.escape(r)}" />'
            f'<button type="submit" class="btn btn-secondary btn-sm" style="padding:2px 8px;font-size:11px;">Turn back on</button>'
            f'</form></span>'
            for r, cnt in sorted(suppressed_rules.items())
        )
        suppressed_html = f'<div style="padding:14px 22px 0;font-size:13px;color:var(--muted);display:flex;flex-wrap:wrap;align-items:center;gap:8px;"><span>Auto-disabled rules:</span>{rule_badges}</div>'

    corrections_section = f"""
    <section class="card table-card">
      <div class="section-head">
        <div>
          <div class="eyebrow">04 &mdash; LEARNED USER PREFERENCES</div>
          <h2 class="section-title">Correction Memory ({len(corr_entries)})</h2>
          <p class="section-sub">Stored locally in %LOCALAPPDATA% (never in Git). Remove any entry below if you want the model to re-evaluate it.</p>
        </div>
      </div>
      {suppressed_html}
      {
        '<div class="table-wrap"><table class="data-table"><thead><tr><th>Learned Example File</th><th>Target Folder</th><th style="text-align:right;">Action</th></tr></thead><tbody>'
        + ''.join(corr_rows)
        + '</tbody></table></div>'
        if corr_rows else '<p class="section-sub" style="padding:14px 22px 20px;margin:0;">No manual corrections saved yet. Override any file above to teach the organizer.</p>'
      }
    </section>
    """

    ready_section = ""
    if ready_items:
        rows = "".join(_render_item_row(it, is_review=False) for it in ready_items)
        ready_section = f"""
        <section class="card table-card">
          <div class="section-head">
            <div>
              <div class="eyebrow">03 &mdash; VERIFIED CLASSIFICATION PLAN</div>
              <h2 class="section-title">Ready to organize ({len(ready_items)})</h2>
              <p class="section-sub">High-confidence items routed via Strategy 05-Vision hybrid cascade.</p>
            </div>
            <span class="badge badge-ok">Ready</span>
          </div>
          <div class="table-wrap">
            <table class="data-table">
              <thead>
                <tr>
                  <th class="col-file">File &amp; Signal</th>
                  <th class="col-conf">Confidence</th>
                  <th class="col-dest">Destination Path</th>
                  <th class="col-action">Category &amp; Subcategory</th>
                </tr>
              </thead>
              <tbody>{rows}</tbody>
            </table>
          </div>
        </section>
        """

    empty_state = ""
    if not CURRENT_PLAN and not is_running:
        empty_state = """
        <section class="card empty-card">
          <div class="eyebrow">DRY-RUN PREVIEW</div>
          <h2 class="section-title">No files queued in preview yet.</h2>
          <p class="section-sub">Enter a local directory path above and run <strong>Scan &amp; Preview</strong> to inspect proposed folders before moving anything on disk.</p>
        </section>
        """

    vision_checked = " checked" if getattr(ENGINE.clf, "use_vision_for_sparse_images", False) else ""
    fast_checked = " checked" if ENGINE.fast_only else ""
    subcat_json = json.dumps(CATEGORY_SUBCATEGORIES)

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>FileOrganizer &mdash; Local AI Cascade</title>
  <style>
    :root {{
      --bg: #0b0c0e;
      --surface: #121417;
      --surface-2: #171a1f;
      --border: #22262c;
      --border-hover: #323842;
      --text: #f3f4f6;
      --text-muted: #9ca3af;
      --text-dim: #6b7280;
      --accent: #2f81f7;
      --accent-hover: #3b8bfd;
      --ok-bg: rgba(34, 197, 94, 0.10);
      --ok-text: #4ade80;
      --ok-border: rgba(34, 197, 94, 0.24);
      --warn-bg: rgba(245, 158, 11, 0.10);
      --warn-text: #fbbf24;
      --warn-border: rgba(245, 158, 11, 0.24);
    }}

    *, *::before, *::after {{
      box-sizing: border-box;
    }}

    html, body {{
      margin: 0;
      padding: 0;
      background: var(--bg);
      color: var(--text);
      font-family: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", Roboto, sans-serif;
      font-size: 14px;
      line-height: 1.5;
      -webkit-font-smoothing: antialiased;
    }}

    .topbar {{
      position: sticky;
      top: 0;
      z-index: 20;
      background: rgba(11, 12, 14, 0.88);
      backdrop-filter: blur(10px);
      border-bottom: 1px solid var(--border);
    }}

    .topbar-inner {{
      max-width: 1240px;
      margin: 0 auto;
      padding: 14px 24px;
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 16px;
      flex-wrap: wrap;
    }}

    .brand {{
      display: flex;
      align-items: center;
      gap: 10px;
      font-weight: 600;
      font-size: 15px;
      letter-spacing: -0.01em;
    }}

    .brand-icon {{
      width: 24px;
      height: 24px;
      border-radius: 6px;
      background: var(--surface-2);
      border: 1px solid var(--border);
      display: inline-flex;
      align-items: center;
      justify-content: center;
    }}

    .brand-dot {{
      width: 7px;
      height: 7px;
      border-radius: 50%;
      background: var(--accent);
    }}

    .top-meta {{
      display: flex;
      align-items: center;
      gap: 12px;
      flex-wrap: wrap;
      font-size: 12px;
      color: var(--text-muted);
    }}

    .meta-chip {{
      padding: 4px 10px;
      border-radius: 999px;
      background: var(--surface);
      border: 1px solid var(--border);
      font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
      font-size: 11px;
      color: var(--text-muted);
    }}

    .container {{
      max-width: 1240px;
      margin: 0 auto;
      padding: 28px 24px 64px;
      display: flex;
      flex-direction: column;
      gap: 20px;
    }}

    .hero-grid {{
      display: grid;
      grid-template-columns: minmax(0, 1.35fr) minmax(0, 1fr);
      gap: 20px;
      align-items: stretch;
    }}

    @media (max-width: 960px) {{
      .hero-grid {{
        grid-template-columns: 1fr;
      }}
    }}

    .card {{
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 14px;
      padding: 22px;
      min-width: 0;
    }}

    .eyebrow {{
      font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
      font-size: 11px;
      letter-spacing: 0.08em;
      text-transform: uppercase;
      color: var(--text-dim);
      margin-bottom: 8px;
    }}

    .hero-title {{
      margin: 0 0 8px;
      font-size: 26px;
      font-weight: 650;
      letter-spacing: -0.025em;
      line-height: 1.2;
    }}

    .hero-title span {{
      color: var(--accent);
      font-style: italic;
      font-weight: 600;
    }}

    .hero-desc {{
      margin: 0 0 18px;
      color: var(--text-muted);
      font-size: 13.5px;
      max-width: 58ch;
    }}

    .scan-form {{
      display: flex;
      flex-direction: column;
      gap: 12px;
    }}

    .input-row {{
      display: flex;
      gap: 10px;
      flex-wrap: wrap;
    }}

    .folder-input {{
      flex: 1 1 320px;
      min-width: 0;
      height: 40px;
      padding: 0 14px;
      border-radius: 8px;
      border: 1px solid var(--border);
      background: var(--bg);
      color: var(--text);
      font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
      font-size: 13px;
      outline: none;
      transition: border-color 0.15s;
    }}

    .folder-input:focus {{
      border-color: var(--accent);
    }}

    .options-row {{
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      flex-wrap: wrap;
    }}

    .checks {{
      display: flex;
      align-items: center;
      gap: 16px;
      flex-wrap: wrap;
    }}

    .check-label {{
      display: inline-flex;
      align-items: center;
      gap: 7px;
      font-size: 12.5px;
      color: var(--text-muted);
      cursor: pointer;
      user-select: none;
    }}

    .check-label input {{
      accent-color: var(--accent);
      width: 14px;
      height: 14px;
      margin: 0;
    }}

    .btn {{
      display: inline-flex;
      align-items: center;
      justify-content: center;
      gap: 6px;
      height: 40px;
      padding: 0 16px;
      border-radius: 8px;
      font-size: 13px;
      font-weight: 550;
      cursor: pointer;
      border: 1px solid transparent;
      white-space: nowrap;
      transition: background 0.15s, border-color 0.15s, opacity 0.15s;
    }}

    .btn:disabled {{
      opacity: 0.45;
      cursor: not-allowed;
    }}

    .btn-primary {{
      background: var(--accent);
      color: #ffffff;
    }}

    .btn-primary:hover:not(:disabled) {{
      background: var(--accent-hover);
    }}

    .btn-secondary {{
      background: var(--surface-2);
      border-color: var(--border);
      color: var(--text);
    }}

    .btn-secondary:hover:not(:disabled) {{
      border-color: var(--border-hover);
      background: #1d2128;
    }}

    .btn-sm {{
      height: 32px;
      padding: 0 11px;
      font-size: 12px;
      border-radius: 6px;
    }}

    .stats-panel {{
      display: flex;
      flex-direction: column;
      justify-content: space-between;
      gap: 16px;
    }}

    .metrics-grid {{
      display: grid;
      grid-template-columns: repeat(3, minmax(0, 1fr));
      gap: 10px;
    }}

    .metric-box {{
      background: var(--bg);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 12px 14px;
      min-width: 0;
    }}

    .metric-label {{
      font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
      font-size: 10.5px;
      text-transform: uppercase;
      letter-spacing: 0.06em;
      color: var(--text-dim);
      margin-bottom: 4px;
    }}

    .metric-val {{
      font-size: 22px;
      font-weight: 650;
      letter-spacing: -0.02em;
      color: var(--text);
    }}

    .exec-bar {{
      display: flex;
      align-items: center;
      gap: 10px;
      flex-wrap: wrap;
      padding-top: 4px;
      border-top: 1px solid var(--border);
    }}

    .status-banner {{
      display: flex;
      align-items: center;
      gap: 10px;
      padding: 12px 16px;
      border-radius: 10px;
      background: var(--surface);
      border: 1px solid var(--border);
      color: var(--text-muted);
      font-size: 13px;
    }}

    .status-dot {{
      width: 7px;
      height: 7px;
      border-radius: 50%;
      background: var(--accent);
      flex-shrink: 0;
    }}

    .progress-card {{
      border-color: rgba(47, 129, 247, 0.35);
    }}

    .progress-top {{
      display: flex;
      justify-content: space-between;
      align-items: flex-end;
      gap: 12px;
      flex-wrap: wrap;
      margin-bottom: 10px;
    }}

    .progress-title {{
      font-weight: 600;
      font-size: 14px;
    }}

    .progress-stats {{
      font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
      font-size: 12px;
      color: var(--text-muted);
    }}

    .progress-track {{
      width: 100%;
      height: 6px;
      background: var(--bg);
      border-radius: 999px;
      overflow: hidden;
      border: 1px solid var(--border);
    }}

    .progress-fill {{
      height: 100%;
      background: var(--accent);
      transition: width 0.25s ease;
    }}

    .progress-file {{
      margin-top: 8px;
      font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
      font-size: 11.5px;
      color: var(--text-dim);
      white-space: nowrap;
      overflow: hidden;
      text-overflow: ellipsis;
    }}

    .pill-strip {{
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
    }}

    .cat-pill {{
      display: inline-flex;
      align-items: center;
      gap: 8px;
      padding: 5px 10px;
      border-radius: 8px;
      background: var(--surface);
      border: 1px solid var(--border);
      font-size: 12px;
      color: var(--text-muted);
    }}

    .cat-pill-num {{
      font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
      font-size: 11px;
      color: var(--text);
      background: var(--surface-2);
      padding: 1px 6px;
      border-radius: 4px;
    }}

    .table-card {{
      padding: 0;
      overflow: hidden;
    }}

    .section-head {{
      padding: 20px 22px;
      border-bottom: 1px solid var(--border);
      display: flex;
      align-items: flex-start;
      justify-content: space-between;
      gap: 16px;
      flex-wrap: wrap;
    }}

    .section-title {{
      margin: 0 0 4px;
      font-size: 16px;
      font-weight: 600;
      letter-spacing: -0.01em;
    }}

    .section-sub {{
      margin: 0;
      font-size: 13px;
      color: var(--text-muted);
    }}

    .table-wrap {{
      width: 100%;
      overflow-x: auto;
    }}

    .data-table {{
      width: 100%;
      min-width: 860px;
      border-collapse: collapse;
      table-layout: fixed;
    }}

    .data-table th {{
      text-align: left;
      padding: 10px 16px;
      font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
      font-size: 11px;
      font-weight: 500;
      text-transform: uppercase;
      letter-spacing: 0.06em;
      color: var(--text-dim);
      background: var(--bg);
      border-bottom: 1px solid var(--border);
    }}

    .data-table td {{
      padding: 12px 16px;
      border-bottom: 1px solid var(--border);
      vertical-align: middle;
    }}

    .data-table tbody tr:last-child td {{
      border-bottom: none;
    }}

    .data-table tbody tr:hover {{
      background: rgba(255, 255, 255, 0.015);
    }}

    .col-file {{ width: 31%; }}
    .col-conf {{ width: 11%; }}
    .col-dest {{ width: 25%; }}
    .col-action {{ width: 33%; }}

    .file-name {{
      font-weight: 550;
      color: var(--text);
      white-space: nowrap;
      overflow: hidden;
      text-overflow: ellipsis;
    }}

    .file-meta {{
      font-size: 12px;
      color: var(--text-dim);
      white-space: nowrap;
      overflow: hidden;
      text-overflow: ellipsis;
      margin-top: 2px;
    }}

    .badge {{
      display: inline-flex;
      align-items: center;
      padding: 2px 8px;
      border-radius: 6px;
      font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
      font-size: 11.5px;
      font-weight: 550;
      border: 1px solid transparent;
    }}

    .badge-ok {{
      background: var(--ok-bg);
      color: var(--ok-text);
      border-color: var(--ok-border);
    }}

    .badge-warn {{
      background: var(--warn-bg);
      color: var(--warn-text);
      border-color: var(--warn-border);
    }}

    .stage-tag {{
      font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
      font-size: 10.5px;
      color: var(--text-dim);
      margin-top: 4px;
      white-space: nowrap;
      overflow: hidden;
      text-overflow: ellipsis;
    }}

    .dest-code {{
      display: block;
      width: 100%;
      padding: 5px 8px;
      border-radius: 6px;
      background: var(--bg);
      border: 1px solid var(--border);
      color: var(--text-muted);
      font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
      font-size: 11.5px;
      white-space: nowrap;
      overflow: hidden;
      text-overflow: ellipsis;
    }}

    .override-form {{
      display: flex;
      align-items: center;
      gap: 6px;
      width: 100%;
    }}

    .select-input {{
      height: 32px;
      padding: 0 8px;
      border-radius: 6px;
      border: 1px solid var(--border);
      background: var(--bg);
      color: var(--text);
      font-size: 12px;
      min-width: 0;
      outline: none;
    }}

    .select-input:focus {{
      border-color: var(--accent);
    }}

    .cat-select {{
      flex: 1 1 44%;
    }}

    .sub-select {{
      flex: 1 1 44%;
    }}

    .empty-card {{
      text-align: center;
      padding: 44px 24px;
    }}
  </style>
</head>
<body>
  <header class="topbar">
    <div class="topbar-inner">
      <div class="brand">
        <span class="brand-icon"><span class="brand-dot"></span></span>
        <span>FileOrganizer</span>
      </div>
      <div class="top-meta">
        <span class="meta-chip">STRATEGY 05-VISION</span>
        <span class="meta-chip">100% OFFLINE</span>
        <span class="meta-chip">MEMORY: {mem_count} RULES</span>
      </div>
    </div>
  </header>

  <main class="container">
    <div class="hero-grid">
      <section class="card">
        <div class="eyebrow">01 &mdash; WORKSPACE SCANNER</div>
        <h1 class="hero-title">Organize local folders with <span>zero cloud leaks.</span></h1>
        <p class="hero-desc">
          Runs a local hybrid cascade (E5-small embeddings + Qwen3.5-4B) to preview file routing before touching disk.
        </p>
        <form method="post" action="/scan" class="scan-form"><input type="hidden" name="csrf_token" value="{CSRF_TOKEN}" />
          <div class="input-row">
            <input type="text" name="folder" value="{html.escape(TARGET_FOLDER)}" class="folder-input" placeholder="C:\\Users\\<username>\\Downloads" required />
            <button type="submit" class="btn btn-primary" {"disabled" if is_running else ""}>Scan &amp; Preview</button>
          </div>
          <div class="options-row">
            <div class="checks">
              <label class="check-label">
                <input type="checkbox" name="fast_only"{fast_checked} />
                <span>Fast Mode (&lt;1s embeddings only)</span>
              </label>
              <label class="check-label">
                <input type="checkbox" name="vision"{vision_checked} />
                <span>Enable Vision VLM for sparse images</span>
              </label>
            </div>
          </div>
        </form>
      </section>

      <section class="card stats-panel">
        <div>
          <div class="eyebrow">SESSION SUMMARY</div>
          <div class="metrics-grid">
            <div class="metric-box">
              <div class="metric-label">Scanned</div>
              <div class="metric-val">{len(CURRENT_PLAN)}</div>
            </div>
            <div class="metric-box">
              <div class="metric-label">Ready</div>
              <div class="metric-val">{len(ready_items)}</div>
            </div>
            <div class="metric-box">
              <div class="metric-label">Review</div>
              <div class="metric-val">{len(review_items)}</div>
            </div>
          </div>
        </div>

        <div class="exec-bar">
          <form method="post" action="/confirm_move" style="margin:0;" onsubmit="return confirm('Move {len(ready_items)} ready file(s) into Organized/?');"><input type="hidden" name="csrf_token" value="{CSRF_TOKEN}" />
            <button type="submit" class="btn btn-primary" {"disabled" if (is_running or not ready_items) else ""}>
              Confirm &amp; Move ({len(ready_items)})
            </button>
          </form>
          <form method="post" action="/undo" style="margin:0;"><input type="hidden" name="csrf_token" value="{CSRF_TOKEN}" />
            <button type="submit" class="btn btn-secondary" {"disabled" if is_running else ""}>
              Undo Last Move
            </button>
          </form>
        </div>
      </section>
    </div>

    {banner_html}
    {progress_html}
    {pills_html}
    {review_section}
    {ready_section}
    {corrections_section}
    {empty_state}
  </main>

  <script>
    const SUBCAT_MAP = {subcat_json};

    function syncSubcategories(catSelect) {{
      const rowId = catSelect.getAttribute("data-row");
      const subSelect = document.getElementById("sub-" + rowId);
      if (!subSelect) return;
      const chosenCat = catSelect.value;
      const options = SUBCAT_MAP[chosenCat] || ["General"];
      subSelect.innerHTML = "";
      for (const sub of options) {{
        const opt = document.createElement("option");
        opt.value = sub;
        opt.textContent = sub;
        subSelect.appendChild(opt);
      }}
    }}

    (function pollProgress() {{
      const running = {str(is_running).lower()};
      if (!running) return;
      const timer = setInterval(async () => {{
        try {{
          const res = await fetch("/progress", {{ cache: "no-store" }});
          const data = await res.json();
          if (!data.running) {{
            clearInterval(timer);
            window.location.reload();
            return;
          }}
          const pct = data.total_bytes > 0
            ? Math.min(100, Math.round((data.scanned_bytes / data.total_bytes) * 100))
            : (data.total_files > 0 ? Math.min(100, Math.round((data.scanned_files / data.total_files) * 100)) : 0);
          const fill = document.getElementById("progFill");
          const phase = document.getElementById("progPhase");
          const stats = document.getElementById("progStats");
          const file = document.getElementById("progFile");
          if (fill) fill.style.width = pct + "%";
          if (phase && data.phase) phase.textContent = data.phase;
          if (stats) stats.textContent = `${{data.scanned_files}} / ${{data.total_files}} files (${{pct}}%)`;
          if (file && data.current_file) file.textContent = data.current_file;
        }} catch (e) {{}}
      }}, 700);
    }})();
  </script>
</body>
</html>
"""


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
        origin = self.headers.get("Origin", "")
        if origin and not (origin.startswith("http://127.0.0.1") or origin.startswith("http://localhost")):
            self.send_error(403, "Forbidden cross-origin POST")
            return
        length = int(self.headers.get("Content-Length", "0"))
        form = urllib.parse.parse_qs(self.rfile.read(length).decode("utf-8"))
        token = form.get("csrf_token", [""])[0]
        if not secrets.compare_digest(token, CSRF_TOKEN):
            self.send_error(403, "Invalid or missing CSRF token")
            return

        if self.path == "/scan":
            folder = form.get("folder", [TARGET_FOLDER])[0].strip()
            if not folder:
                self._redirect("Folder error: Please enter a valid directory path.")
                return
            try:
                resolved_folder = str(Path(folder).resolve())
                stats = ENGINE.measure_folder(Path(resolved_folder))
            except Exception as exc:
                self._redirect(f"Folder error (kept '{TARGET_FOLDER}'): {exc}")
                return
            TARGET_FOLDER = resolved_folder
            folder = resolved_folder
            ENGINE.clf.use_vision_for_sparse_images = "vision" in form
            ENGINE.fast_only = "fast_only" in form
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
            new_subcat = form.get("subcategory", [""])[0].strip() or None
            try:
                updated = ENGINE.override_item_category(
                    CURRENT_PLAN,
                    item_id,
                    new_cat,
                    new_subcategory=new_subcat,
                )
                self._redirect(
                    f"Updated '{updated.filename}' -> {updated.category}/{updated.subcategory} and saved to Correction Memory ({len(ENGINE.clf.correction_mem.entries)} total)."
                )
            except Exception as exc:
                self._redirect(f"Override error: {exc}")

        elif self.path == "/delete_correction":
            idx_c = int(form.get("corr_idx", ["-1"])[0])
            if ENGINE.clf.correction_mem.delete_correction(idx_c):
                self._redirect("Removed correction entry from local memory.")
            else:
                self._redirect("Correction entry not found.")

        elif self.path == "/reenable_rule":
            rule_id = form.get("rule_id", [""])[0].strip()
            if rule_id:
                ENGINE.clf.correction_mem.reset_rule_strikes(rule_id)
                self._redirect(f"Turned rule '{rule_id}' back on.")
            else:
                self._redirect("Rule identifier missing.")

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
    print(f"Local AI File Organizer (Strategy 05-Vision Offline UI) running at http://{host}:{port}")
    print("Press Ctrl+C to stop.")
    server.serve_forever()


if __name__ == "__main__":
    main()
