from __future__ import annotations

import http.client
import json
import sys
import threading
import time
import urllib.parse
from pathlib import Path

import pymupdf

REPO_ROOT = Path(__file__).resolve().parents[1]
for p in (
    REPO_ROOT,
    REPO_ROOT / "app",
    REPO_ROOT / "strategies" / "05_hybrid_cascade",
    REPO_ROOT / "strategies" / "04_local_llm",
    REPO_ROOT / "strategies" / "03_dense_embeddings",
):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from cascade_classifier import (
    HybridCascadeClassifier,
    UserCorrectionMemory,
    normalize_filename_tokens,
    predict_taxonomy_subcategory_with_reason,
)
from shared.models import ClassificationResult, FileRecord
from app.organizer_engine import LocalFileOrganizerEngine
import app.web_ui as web_ui


def _rec(name: str, text: str = "", ext: str = "", status: str = "OK", size: int = 1024) -> FileRecord:
    p = Path("C:/tmp_test") / name
    return FileRecord(
        path=str(p),
        name=name,
        stem=p.stem,
        extension=ext or p.suffix.lower(),
        size_bytes=size,
        created_at="2026-01-01T00:00:00Z",
        modified_at="2026-01-01T00:00:00Z",
        sha256=f"hash_{name}",
        extracted_text=text,
        extraction_status=status,
    )


def _make_pdf(path: Path, text: str) -> None:
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), text)
    doc.save(str(path))
    doc.close()


def test_filename_tokenization_and_whole_word_boundaries():
    assert normalize_filename_tokens("Payslip_Oct_2025.pdf") == "Payslip Oct 2025 pdf"
    assert normalize_filename_tokens("Form16_FY2025.pdf") == "Form 16 FY 2025 pdf"
    assert normalize_filename_tokens("CoverLetter_Backend.docx") == "Cover Letter Backend docx"

    sub1, _, _ = predict_taxonomy_subcategory_with_reason("Finance_Money", _rec("Payslip_Oct_2025.pdf"))
    assert sub1 == "Salary_Slip"

    sub2, _, _ = predict_taxonomy_subcategory_with_reason("Finance_Money", _rec("Form16_FY2025.pdf"))
    assert sub2 == "Tax_Document"

    sub3, _, _ = predict_taxonomy_subcategory_with_reason("Career_Jobs", _rec("CoverLetter_Backend.docx"))
    assert sub3 == "Cover_Letter"

    sub4, _, _ = predict_taxonomy_subcategory_with_reason("Career_Jobs", _rec("JD_SeniorEngineer.pdf"))
    assert sub4 == "Job_Description"

    sub_taxi, _, _ = predict_taxonomy_subcategory_with_reason("Finance_Money", _rec("taxi_fare.pdf", "Uber taxi ride"))
    assert sub_taxi != "Tax_Document"

    sub_ex, _, _ = predict_taxonomy_subcategory_with_reason("Study_Learning", _rec("Example_Guide.pdf", "Worked example"))
    assert sub_ex != "Exam_Paper"


def test_other_ensemble_rescue_and_extension_guard_and_fault_isolation(tmp_path: Path):
    clf = HybridCascadeClassifier(
        use_vision_for_sparse_images=False,
        correction_store_path=tmp_path / "corr.joblib",
    )

    r_rescue = _rec("Payslip_Nov_2025.pdf", "Monthly salary slip")
    r_bad_jpg = _rec("meeting_whiteboard.jpg", "Detailed architecture notes and action items from sync call")
    r_crash = _rec("broken_item.pdf", "Trigger internal error")

    def fake_fast_batch(recs):
        out = []
        for r in recs:
            if r.name == "Payslip_Nov_2025.pdf":
                out.append(ClassificationResult(r.path, "Finance_Money", 0.58, ["subproto:Salary_Slip"], "03d", False))
            elif r.name == "meeting_whiteboard.jpg":
                out.append(ClassificationResult(r.path, "Other", 0.40, [], "03d", True))
            else:
                out.append(ClassificationResult(r.path, "Work_Professional", 0.50, [], "03d", True))
        return out

    def fake_llm_classify(r):
        if r.name == "Payslip_Nov_2025.pdf":
            return ClassificationResult(r.path, "Other", 0.60, [], "04a", True)
        if r.name == "meeting_whiteboard.jpg":
            return ClassificationResult(
                r.path,
                "Media_Audio_Video",
                0.88,
                ["subcategory:Voice_Recording", "reason:Decided by Qwen3.5 AI"],
                "04a",
                False,
            )
        raise RuntimeError("Simulated unexpected parser crash")

    clf.fast_clf.classify_batch = fake_fast_batch  # type: ignore[method-assign]
    clf.llm_clf.classify = fake_llm_classify  # type: ignore[method-assign]
    clf._ollama_warmed = True

    res_list = clf.classify_batch([r_rescue, r_bad_jpg, r_crash])
    assert len(res_list) == 3

    assert res_list[0].category == "Finance_Money"
    assert "subcategory:Salary_Slip" in res_list[0].tags

    assert res_list[1].category == "Media_Images"
    assert "subcategory:Voice_Recording" not in res_list[1].tags

    # Directly verify hard extension sanity guard blocks Qwen from routing .jpg -> Media_Audio_Video/Voice_Recording
    bad_qwen = ClassificationResult(
        r_bad_jpg.path,
        "Media_Audio_Video",
        0.92,
        ["subcategory:Voice_Recording", "reason:Decided by Qwen3.5 AI"],
        "04a",
        False,
    )
    guarded = clf._enforce_extension_sanity(r_bad_jpg, bad_qwen)
    assert guarded.category == "Media_Images"
    assert "subcategory:Voice_Recording" not in guarded.tags
    assert guarded.needs_review is True

    assert res_list[2].category == "Work_Professional"
    assert res_list[2].needs_review is True


def test_per_file_qwen_cache_flush(tmp_path: Path):
    from llm_classifier import LocalLLMClassifier

    llm = LocalLLMClassifier(backend="ollama", model_name="qwen3.5:4b-8k")
    llm.cache_path = tmp_path / "llm_cache.joblib"
    llm.cache = {}
    llm._call_llm = lambda prompt: {  # type: ignore[method-assign]
        "category": "Finance_Money",
        "subcategory": "Invoice_Bill",
        "confidence": 0.95,
        "secondary_category": "Work_Professional",
        "needs_review": False,
    }
    llm.classify(_rec("single_invoice.pdf", "GST Invoice #101 total amount Rs 5000"))
    assert llm.cache_path.exists()


def test_end_to_end_live_http_ui_workflow(tmp_path: Path):
    dl_dir = tmp_path / "Downloads"
    dl_dir.mkdir()
    _make_pdf(dl_dir / "Payslip_Oct_2025.pdf", "Employee Monthly Salary Slip Payslip October 2025 Net Pay Rs 85000 HRA PF")
    _make_pdf(dl_dir / "Form16_FY25.pdf", "Form 16 Certificate under section 203 of the Income Tax Act TDS Assessment Year")
    (dl_dir / "track_song.mp3").write_bytes(b"ID3fake_mp3_bytes")
    (dl_dir / "project_src.zip").write_bytes(b"PK\x03\x04fake_zip")
    (dl_dir / "setup_app.exe").write_bytes(b"MZfake_exe")
    (dl_dir / "corrupt_broken.pdf").write_bytes(b"%PDF-CORRUPT-GARBAGE-BYTES")

    eng = LocalFileOrganizerEngine(use_vision=False, fast_only=True)
    eng.clf.correction_mem = UserCorrectionMemory(tmp_path / "test_corrections.joblib")
    web_ui.ENGINE = eng
    web_ui.TARGET_FOLDER = str(dl_dir)
    web_ui.CURRENT_PLAN = []
    web_ui.STATUS_BANNER = ""

    server = web_ui.ThreadingHTTPServer(("127.0.0.1", 0), web_ui.OrganizerHTTPHandler)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()

    def post(path: str, data: dict):
        data["csrf_token"] = web_ui.CSRF_TOKEN
        body = urllib.parse.urlencode(data).encode("utf-8")
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        conn.request("POST", path, body=body, headers={"Content-Type": "application/x-www-form-urlencoded"})
        resp = conn.getresponse()
        resp.read()
        conn.close()
        return resp.status

    def get(path: str):
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        conn.request("GET", path)
        resp = conn.getresponse()
        txt = resp.read().decode("utf-8")
        conn.close()
        return resp.status, txt

    try:
        assert post("/scan", {"folder": str(tmp_path / "DoesNotExist_Typo")}) == 303
        assert web_ui.TARGET_FOLDER == str(dl_dir)
        assert "Folder error" in web_ui.STATUS_BANNER

        assert post("/scan", {"folder": str(dl_dir), "fast_only": "on"}) == 303
        for _ in range(300):
            _, prog_raw = get("/progress")
            if not json.loads(prog_raw)["running"]:
                break
            time.sleep(0.1)

        assert "Scan error" not in web_ui.STATUS_BANNER
        assert len(web_ui.CURRENT_PLAN) == 6

        by_name = {it.filename: it for it in web_ui.CURRENT_PLAN}
        assert by_name["Payslip_Oct_2025.pdf"].category == "Finance_Money"
        assert by_name["Payslip_Oct_2025.pdf"].subcategory == "Salary_Slip"
        assert by_name["Form16_FY25.pdf"].category == "Finance_Money"
        assert by_name["Form16_FY25.pdf"].subcategory == "Tax_Document"
        assert "AI" not in by_name["track_song.mp3"].explanation
        assert "AI" not in by_name["project_src.zip"].explanation

        target_item = by_name["Payslip_Oct_2025.pdf"]
        target_item.rule_id = "kw:Finance_Money:Salary_Slip"
        assert post("/override", {
            "item_id": str(target_item.item_id),
            "category": target_item.category,
            "subcategory": "Receipt_Payment",
        }) == 303
        assert eng.clf.correction_mem.rule_strikes.get("kw:Finance_Money:Salary_Slip", 0) == 0

        eng.clf.correction_mem.record_rule_strike("guardrail:screenshot")
        eng.clf.correction_mem.record_rule_strike("guardrail:screenshot")
        assert eng.clf.correction_mem.is_rule_suppressed("guardrail:screenshot") is True
        _, html_page = get("/")
        assert "Turn back on" in html_page

        assert post("/reenable_rule", {"rule_id": "guardrail:screenshot"}) == 303
        assert eng.clf.correction_mem.is_rule_suppressed("guardrail:screenshot") is False

        assert post("/confirm_move", {}) == 303
        assert (dl_dir / "Organized" / "Finance_Money" / "Receipt_Payment" / "Payslip_Oct_2025.pdf").exists()

        assert post("/undo", {}) == 303
        assert (dl_dir / "Payslip_Oct_2025.pdf").exists()
    finally:
        server.shutdown()