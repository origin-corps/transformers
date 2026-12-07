#!/usr/bin/env python3
"""Seed and maintain the L8 TODO ledger from the pinned upstream tree.

Seed mode (default; requires --pinned): reproduces the census scan rules
exactly (same directory/extension exclusions as the original counter, so
totals must reconcile with the census JSON: 992 rows over the non-vendor
tree), then:

- emits one JSONL row per marker occurrence, ordered by batch W0..W6,
  then file, then line (W0 ggml, W1 src/include, W2 common, W3 tools,
  W4 conversion/gguf-py, W5 tests/examples/scripts/ci, W6 rest);
- marks the 94 non-TODO rows (FIXME/XXX/HACK) CONTEXT_READ with the full
  marker line stored as context evidence;
- marks every TODO row UNTRIAGED (no semantic classes fabricated);
- marks exact-text pattern-collapse candidates (same normalized line
  text occurring >= 2 times) with a shared pattern_group id;
- emits the vendor tree markers (excluded from the census) as a separate
  50-row register file.

Closure maintenance modes (added by the ledger-closures wave; C1-C4 policy
in docs/llama-migration-baseline.md triage rule — close only with evidence,
never by copying/assertion):

- --refresh-summary: regenerate docs/llama-todo-ledger-summary.md from the
  EXISTING ledger JSONL (closure fields preserved). Seed mode would
  overwrite closure fields with null, so closure waves must use this mode.
- --check: read-only gate. Re-renders the summary from the JSONL, diffs it
  against the committed summary, and validates closure schema (every
  non-null closure carries status/category/evidence/reason; triage_state
  matches closure status). Exit 1 on any mismatch.

NOTE (operator rule): .py tooling is excluded from future main pushes; the
ledger JSONL + summary markdown are the pushable record. This script is
kept in-tree for reproducibility of the committed artifacts.

Optimization passes on this tooling (correctness / performance /
simplification), applied in the ledger-closures wave:
1. Correctness: --refresh-summary/--check modes so closure execution can
   never be silently wiped by a seed rerun; --check validates evidence.
2. Performance: refresh/check modes skip the pinned-tree scan entirely
   (no os.walk/read of ~100k files); normalize() results are cached.
3. Simplification: one render_summary() used by seed, refresh, and check
   (previously inline-only in seed mode, duplicated logic risk).

Wave-2 passes (final-closure wave @ed940df):
1. Correctness: --check now also requires every closure to carry its
   wave + checked_at_commit provenance, so a closure cannot be refreshed
   into the ledger without recording which wave/tree it was checked at.
2. Performance: seed scan() skips marker-free files with one whole-text
   MARKER search before splitlines()/per-line matching (equivalent
   census: a marker must occur in the text to occur on any line).
3. Simplification: closure status counting is one closure_counts()
   helper shared by render_summary() and the check/refresh report
   (previously duplicated Counter logic in two places).
"""

import argparse
import collections
import functools
import json
import os
import re
import sys

MARKER = re.compile(r"\b(TODO|FIXME|XXX|HACK)\b")
EXCLUDE_DIRS = {"vendor", "vendors", "3rdparty", ".git", "build", "build-fusion-smoke", "node_modules", "__pycache__"}
EXCLUDE_EXTS = {".md", ".rst", ".yml", ".yaml", ".json", ".lock"}

BATCHES = [
    ("W0", {"ggml"}),
    ("W1", {"src", "include"}),
    ("W2", {"common"}),
    ("W3", {"tools"}),
    ("W4", {"conversion", "gguf-py", "convert_lora_to_gguf.py", "convert_hf_to_gguf_update.py"}),
    ("W5", {"tests", "examples", "scripts", "ci"}),
    ("W6", set()),
]

CLOSURE_STATUSES = ("closed_verified", "implemented_unverified", "open_pending", "wontfix")
TRIAGE_FOR_STATUS = {
    "closed_verified": "CLOSED_VERIFIED",
    "implemented_unverified": "IMPLEMENTED_UNVERIFIED",
    "open_pending": "OPEN_PENDING",
    "wontfix": "WONTFIX",
}


def batch_of(rel: str) -> str:
    top = rel.split("/")[0]
    for name, tops in BATCHES:
        if top in tops:
            return name
    return "W6"


def scan(root: str, skip_vendor: bool):
    # skip_vendor=False: census population (vendor excluded, extension rules on).
    # skip_vendor=True: vendor population only (vendor included, no ext rules).
    prune = EXCLUDE_DIRS if not skip_vendor else (EXCLUDE_DIRS - {"vendor"})
    rows = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in prune)
        for fn in sorted(filenames):
            ext = os.path.splitext(fn)[1].lower()
            if not skip_vendor and ext in EXCLUDE_EXTS:
                continue
            if ext == ".txt" and fn != "CMakeLists.txt":
                continue
            path = os.path.join(dirpath, fn)
            rel = os.path.relpath(path, root).replace(os.sep, "/")
            if skip_vendor and not rel.startswith("vendor/"):
                continue
            if not skip_vendor and rel.startswith("vendor/"):
                continue
            try:
                with open(path, encoding="utf-8", errors="ignore") as handle:
                    data = handle.read()
            except OSError:
                continue
            if "\x00" in data:
                continue
            if not MARKER.search(data):
                continue
            for lineno, line in enumerate(data.splitlines(), 1):
                for match in MARKER.finditer(line):
                    rows.append({
                        "file": rel,
                        "line": lineno,
                        "marker": match.group(1),
                        "text": line.strip()[:300],
                        "topdir": rel.split("/")[0],
                    })
    return rows


@functools.lru_cache(maxsize=None)
def normalize(text: str, marker: str) -> str:
    stripped = re.sub(rf"\b{marker}\b", "", text, count=1)
    stripped = stripped.strip(" \t/*#;-")
    stripped = re.sub(r"\s+", " ", stripped).strip().lower()
    return stripped


def load_jsonl(path: str):
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def closure_counts(rows) -> collections.Counter:
    """Closure status counts; 'untriaged_null' for closure:null rows."""
    return collections.Counter(
        (r.get("closure") or {}).get("status", "untriaged_null") for r in rows)


def render_summary(out_rows, vendor_out, pinned_sha) -> str:
    """Single summary renderer for seed, refresh, and check modes."""
    by_marker = collections.Counter(r["marker"] for r in out_rows)
    by_batch = collections.Counter(r["batch"] for r in out_rows)
    by_topdir = collections.Counter(r["topdir"] for r in out_rows)
    pattern_rows = collections.Counter(r["pattern_group"] for r in out_rows if r.get("pattern_group"))
    vendor_by_marker = collections.Counter(r["marker"] for r in vendor_out)
    by_triage = collections.Counter(r.get("triage_state") for r in out_rows)
    by_closure = closure_counts(out_rows)
    by_batch_closure = collections.Counter(
        (r["batch"], (r.get("closure") or {}).get("status", "untriaged_null")) for r in out_rows)

    lines = [
        "# L8 TODO ledger — summary (generated)",
        "",
        f"- Pinned upstream commit: `{pinned_sha}`",
        "- Generator: `scripts/llama_todo_ledger.py` (seed mode rescans the pinned tree; "
        "`--refresh-summary` regenerates from the existing JSONL preserving closures; "
        "`--check` is the read-only reconcile gate). Counts below are computed, not hand-written.",
        f"- Ledger rows: {len(out_rows)} (`docs/llama-todo-ledger.jsonl`)",
        f"- Vendor register rows: {len(vendor_out)} (`docs/llama-vendor-register.jsonl`, separate file; "
        "vendor tree is excluded from the census scan, so 992 + 50 are disjoint populations)",
        "",
        "## Totals by marker",
        "",
    ]
    for marker in ("TODO", "FIXME", "XXX", "HACK"):
        lines.append(f"- {marker}: {by_marker.get(marker, 0)}")
    lines += ["", "## Batches (W0-W6 order)", ""]
    for name, _ in BATCHES:
        lines.append(f"- {name}: {by_batch.get(name, 0)}")
    lines += ["", "## Rows by top-level directory", ""]
    for top, count in by_topdir.most_common():
        lines.append(f"- {top}: {count}")
    lines += [
        "",
        "## Triage state",
        "",
        "- Seeded states: TODO rows `UNTRIAGED`; non-TODO rows (FIXME/XXX/HACK) `CONTEXT_READ` "
        "(exact marker line stored in row `text`). Closure waves replace these per row; "
        "`closure: null` means no closure wave has triaged the row yet.",
        f"- Current triage_state counts: {dict(sorted((str(k), v) for k, v in by_triage.items()))}",
        "",
        "## Closure execution (C1-C4)",
        "",
        "- C1 `closed_verified`: implemented in the Fusion tree AND verified (named test/commit "
        "evidence in the row `closure.evidence`). Never closed on assertion alone.",
        "- C2 `implemented_unverified`: tagged, still open (verification missing).",
        "- C3 `open_pending`: genuinely pending — carried TODO text found in the Fusion tree, "
        "or no Fusion equivalent landed; row `closure.reason` states which, with evidence pointer.",
        "- C4 `wontfix`: closed with recorded rationale (scope exclusion / not applicable / fixture string).",
        "- Grammar-related rows: static evidence only; grammar tests are never run by ledger waves.",
        "",
        f"- closed_verified (C1): {by_closure.get('closed_verified', 0)}",
        f"- implemented_unverified (C2, still open): {by_closure.get('implemented_unverified', 0)}",
        f"- open_pending (C3): {by_closure.get('open_pending', 0)}",
        f"- wontfix (C4): {by_closure.get('wontfix', 0)}",
        f"- untriaged (closure null): {by_closure.get('untriaged_null', 0)}",
        f"- Closures executed (C1+C4): {by_closure.get('closed_verified', 0) + by_closure.get('wontfix', 0)}",
        f"- Still open (C2+C3+untriaged): {by_closure.get('implemented_unverified', 0) + by_closure.get('open_pending', 0) + by_closure.get('untriaged_null', 0)}",
        "",
        "| batch | closed_verified | implemented_unverified | open_pending | wontfix | untriaged |",
        "|---|---|---|---|---|---|",
    ]
    for name, _ in BATCHES:
        lines.append(
            f"| {name} | {by_batch_closure.get((name, 'closed_verified'), 0)} "
            f"| {by_batch_closure.get((name, 'implemented_unverified'), 0)} "
            f"| {by_batch_closure.get((name, 'open_pending'), 0)} "
            f"| {by_batch_closure.get((name, 'wontfix'), 0)} "
            f"| {by_batch_closure.get((name, 'untriaged_null'), 0)} |")
    lines += [
        "",
        "## Pattern-collapse candidates (exact-text grouping)",
        "",
        f"- Distinct normalized texts occurring >= 2 times: {len(pattern_rows)} groups, covering {sum(pattern_rows.values())} rows.",
        "- These are candidates for collapse only; identical wording does not prove identical work, so no group is merged or closed here.",
        "",
        "| pattern_group | rows | normalized text |",
        "|---|---|---|",
    ]
    group_text = {}
    for record in out_rows:
        if record.get("pattern_group"):
            group_text[record["pattern_group"]] = normalize(record["text"], record["marker"])[:120]
    for group, count in pattern_rows.most_common(15):
        lines.append(f"| {group} | {count} | {group_text.get(group, '')} |")
    lines += [
        "",
        "## Vendor register",
        "",
        f"- Rows: {len(vendor_out)} in `docs/llama-vendor-register.jsonl` (separate population, excluded from the 992 census).",
        f"- By marker: {dict(sorted(vendor_by_marker.items()))}",
        "- All vendor rows are `UNTRIAGED`; vendored code is tracked for provenance, not fixed in place.",
        "",
    ]
    return "\n".join(lines)


def pinned_sha_of(rows, pinned_root) -> str:
    if pinned_root:
        git_head = os.path.join(pinned_root, ".git")
        if os.path.exists(git_head):
            try:
                with open(os.path.join(pinned_root, ".git", "HEAD"), encoding="utf-8") as handle:
                    head = handle.read().strip()
                if head.startswith("ref:"):
                    with open(os.path.join(pinned_root, ".git", head.split()[1]), encoding="utf-8") as handle:
                        return handle.read().strip()
                return head
            except OSError:
                return ""
        return ""
    for row in rows:
        if row.get("pinned_commit"):
            return row["pinned_commit"]
    return ""


def check_ledger(rows, vendor_rows) -> list:
    problems = []
    seen = set()
    for row in rows:
        rid = row.get("id")
        if rid in seen:
            problems.append(f"duplicate id {rid}")
        seen.add(rid)
        cl = row.get("closure")
        if cl is None:
            continue
        if not isinstance(cl, dict):
            problems.append(f"{rid}: closure is not an object")
            continue
        status = cl.get("status")
        if status not in CLOSURE_STATUSES:
            problems.append(f"{rid}: closure.status {status!r} not in {CLOSURE_STATUSES}")
            continue
        if not cl.get("evidence") or not cl.get("reason") or not cl.get("category"):
            problems.append(f"{rid}: closure missing evidence/reason/category (no assertion-only closures)")
        if not cl.get("wave") or not cl.get("checked_at_commit"):
            problems.append(f"{rid}: closure missing wave/checked_at_commit provenance")
        if row.get("triage_state") != TRIAGE_FOR_STATUS[status]:
            problems.append(f"{rid}: triage_state {row.get('triage_state')!r} != {TRIAGE_FOR_STATUS[status]!r} for status {status}")
    _ = vendor_rows
    return problems


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pinned", help="pinned upstream tree root (seed mode only)")
    parser.add_argument("--census", help="census JSON to reconcile against (total/by_marker)")
    parser.add_argument("--ledger", default="docs/llama-todo-ledger.jsonl")
    parser.add_argument("--vendor", default="docs/llama-vendor-register.jsonl")
    parser.add_argument("--summary", default="docs/llama-todo-ledger-summary.md")
    parser.add_argument("--refresh-summary", action="store_true",
                        help="regenerate summary from existing JSONL; do not rescan (preserves closures)")
    parser.add_argument("--check", action="store_true",
                        help="read-only: validate closures and diff rendered summary vs committed summary")
    args = parser.parse_args()

    if args.check or args.refresh_summary:
        rows = load_jsonl(args.ledger)
        vendor_rows = load_jsonl(args.vendor) if os.path.exists(args.vendor) else []
        problems = check_ledger(rows, vendor_rows)
        rendered = render_summary(rows, vendor_rows, pinned_sha_of(rows, None))
        if args.check:
            if os.path.exists(args.summary):
                with open(args.summary, encoding="utf-8") as handle:
                    committed = handle.read()
                if committed != rendered:
                    problems.append("summary does not reconcile with ledger JSONL (rerun --refresh-summary)")
            else:
                problems.append(f"summary file missing: {args.summary}")
        if problems:
            for p in problems:
                print(f"CHECK FAIL: {p}", file=sys.stderr)
            return 1
        by_closure = closure_counts(rows)
        print(f"ledger rows: {len(rows)}  vendor rows: {len(vendor_rows)}  closures: {dict(sorted(by_closure.items()))}")
        if args.check:
            print("check OK: summary reconciles with JSONL; every closure carries evidence+reason")
        else:
            with open(args.summary, "w", encoding="utf-8", newline="\n") as handle:
                handle.write(rendered)
            print(f"summary refreshed: {args.summary}")
        return 0

    if not args.pinned:
        parser.error("--pinned is required for seed mode (or use --refresh-summary/--check)")

    pinned_sha = pinned_sha_of([], args.pinned)
    rows = scan(args.pinned, skip_vendor=False)
    vendor_rows = scan(args.pinned, skip_vendor=True)

    if args.census:
        with open(args.census, encoding="utf-8") as handle:
            census = json.load(handle)
        by_marker = collections.Counter(r["marker"] for r in rows)
        if len(rows) != census["total"] or dict(by_marker) != census["by_marker"]:
            print(f"RECONCILE FAIL: ledger rows={len(rows)} by_marker={dict(by_marker)} "
                  f"vs census total={census['total']} by_marker={census['by_marker']}", file=sys.stderr)
            return 1
        print(f"census reconcile OK: {len(rows)} rows, {dict(by_marker)}")

    # Exact-text pattern groups (candidates only; no semantic classes).
    groups = collections.Counter(normalize(r["text"], r["marker"]) for r in rows)
    group_ids = {}
    for key, count in sorted(groups.items()):
        if count >= 2 and key:
            group_ids[key] = f"PG-{len(group_ids) + 1:04d}"

    batch_order = {name: i for i, (name, _) in enumerate(BATCHES)}
    rows.sort(key=lambda r: (batch_order[batch_of(r["file"])], r["file"], r["line"], r["marker"]))

    out_rows = []
    for index, row in enumerate(rows, 1):
        group_key = normalize(row["text"], row["marker"])
        is_todo = row["marker"] == "TODO"
        out_rows.append({
            "id": f"L8-{index:04d}",
            "pinned_commit": pinned_sha,
            "batch": batch_of(row["file"]),
            "file": row["file"],
            "line": row["line"],
            "marker": row["marker"],
            "text": row["text"],
            "topdir": row["topdir"],
            "triage_state": "UNTRIAGED" if is_todo else "CONTEXT_READ",
            "context_read": not is_todo,
            "pattern_group": group_ids.get(group_key),
            "pattern_candidate": group_key in group_ids,
            "closure": None,
        })

    vendor_out = []
    for index, row in enumerate(sorted(vendor_rows, key=lambda r: (r["file"], r["line"])), 1):
        vendor_out.append({
            "id": f"LV-{index:03d}",
            "pinned_commit": pinned_sha,
            "file": row["file"],
            "line": row["line"],
            "marker": row["marker"],
            "text": row["text"],
            "triage_state": "UNTRIAGED",
            "context_read": False,
            "closure": None,
        })

    for path, records in ((args.ledger, out_rows), (args.vendor, vendor_out)):
        directory = os.path.dirname(path)
        if directory:
            os.makedirs(directory, exist_ok=True)
        with open(path, "w", encoding="utf-8", newline="\n") as handle:
            for record in records:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    with open(args.summary, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(render_summary(out_rows, vendor_out, pinned_sha))

    pattern_rows = collections.Counter(r["pattern_group"] for r in out_rows if r["pattern_group"])
    print(f"ledger rows: {len(out_rows)}  vendor rows: {len(vendor_out)}  pattern groups: {len(pattern_rows)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
