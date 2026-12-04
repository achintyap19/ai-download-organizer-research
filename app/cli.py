from __future__ import annotations

import argparse
from pathlib import Path
from app.organizer_engine import LocalFileOrganizerEngine


def _print_grouped_preview(engine: LocalFileOrganizerEngine, plan) -> None:
    grouped = engine.group_plan(plan)
    print(f"\n=== PREVIEW: {grouped['ready_count']} Ready | {grouped['review_count']} Needs Review ===")
    for cat, items in grouped["ready_by_category"].items():
        print(f"\n[{cat}] ({len(items)} file(s))")
        for it in items:
            tag = "USER-FIXED" if it.user_overridden else it.matched_by
            print(f"  #{it.item_id:<3} {it.filename:<38} -> Organized/{it.category}/{it.subcategory}/  (conf={it.confidence:.2f}, {tag})")

    if grouped["review_items"]:
        print(f"\n[NEEDS REVIEW — Held Back] ({len(grouped['review_items'])} file(s))")
        for it in grouped["review_items"]:
            print(f"  #{it.item_id:<3} {it.filename:<38} -> Suggested: {it.category}/{it.subcategory} (conf={it.confidence:.2f}, {it.matched_by})")


def main() -> None:
    ap = argparse.ArgumentParser(description="Local AI File Organizer (v1 — 100% Offline)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_run = sub.add_parser("run", help="Interactive scan -> preview -> override -> confirm workflow")
    p_run.add_argument("folder", nargs="?", default=str(Path.home() / "Downloads"), help="Target folder (default: Downloads)")
    p_run.add_argument("--vision", action="store_true", help="Enable local Ollama Vision VLM on sparse images")

    p_prev = sub.add_parser("preview", help="Non-destructive dry-run preview grouped by category")
    p_prev.add_argument("folder", nargs="?", default=str(Path.home() / "Downloads"), help="Target folder")
    p_prev.add_argument("--vision", action="store_true", help="Enable local Ollama Vision VLM on sparse images")

    p_undo = sub.add_parser("undo", help="Undo the last organize batch in a folder")
    p_undo.add_argument("folder", nargs="?", default=str(Path.home() / "Downloads"), help="Target folder")

    args = ap.parse_args()
    target = Path(args.folder)

    if args.cmd == "undo":
        engine = LocalFileOrganizerEngine()
        print(engine.undo_last_batch(target))
        return

    engine = LocalFileOrganizerEngine(use_vision=args.vision)
    plan = engine.scan_and_plan(target)
    _print_grouped_preview(engine, plan)

    if args.cmd == "preview":
        return

    # Interactive override + confirmation loop
    while True:
        choice = input("\nEnter '<id> <Category>' to fix a file, 'move' to confirm moves, or 'quit' to exit: ").strip()
        if not choice or choice.lower() in {"q", "quit", "exit"}:
            print("Exited without moving any files.")
            return
        if choice.lower() == "move":
            res = engine.execute_moves(target, plan, include_review=False)
            print(f"Done: moved {res['moved_count']} files into {res['dest_root']}. Held back {res['skipped_review_count']} review files.")
            return
        parts = choice.split()
        if len(parts) >= 2 and parts[0].isdigit():
            try:
                updated = engine.override_item_category(plan, int(parts[0]), parts[1])
                print(f"Learned override: #{updated.item_id} {updated.filename} -> {updated.category}/{updated.subcategory}")
                _print_grouped_preview(engine, plan)
            except Exception as exc:
                print(f"Error: {exc}")
        else:
            print("Format: '<id> <Category>' (e.g., '3 Finance_Money'), 'move', or 'quit'.")


if __name__ == "__main__":
    main()
