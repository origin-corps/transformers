#!/usr/bin/env python3
"""Seed the L8 TODO ledger from the pinned upstream tree.

Reproduces the census scan rules exactly (same directory/extension
exclusions as the original counter, so totals must reconcile with the
census JSON: 992 rows over the non-vendor tree), then:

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

No row claims closure: there is deliberately no closed/done field.
"""

import argparse
import collections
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


def normalize(text: str, marker: str) -> str:
    stripped = re.sub(rf"\b{marker}\b", "", text, count=1)
    stripped = stripped.strip(" \t/*#;-")
    stripped = re.sub(r"\s+", " ", stripped).strip().lower()
    return stripped


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pinned", required=True, help="pinned upstream tree root")
    parser.add_argument("--census", help="census JSON to reconcile against (total/by_marker)")
    parser.add_argument("--ledger", default="docs/llama-todo-ledger.jsonl")
    parser.add_argument("--vendor", default="docs/llama-vendor-register.jsonl")
    parser.add_argument("--summary", default="docs/llama-todo-ledger-summary.md")
    args = parser.parse_args()

    pinned_sha = ""
    git_head = os.path.join(args.pinned, ".git")
    if os.path.exists(git_head):
        try:
            with open(os.path.join(args.pinned, ".git", "HEAD"), encoding="utf-8") as handle:
                head = handle.read().strip()
            if head.startswith("ref:"):
                with open(os.path.join(args.pinned, ".git", head.split()[1]), encoding="utf-8") as handle:
                    pinned_sha = handle.read().strip()
            else:
                pinned_sha = head
        except OSError:
            pinned_sha = ""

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

    by_marker = collections.Counter(r["marker"] for r in out_rows)
    by_batch = collections.Counter(r["batch"] for r in out_rows)
    by_topdir = collections.Counter(r["topdir"] for r in out_rows)
    pattern_rows = collections.Counter(r["pattern_group"] for r in out_rows if r["pattern_group"])
    vendor_by_marker = collections.Counter(r["marker"] for r in vendor_out)

    lines = [
        "# L8 TODO ledger — summary (generated)",
        "",
        f"- Pinned upstream commit: `{pinned_sha}`",
        "- Generator: `scripts/llama_todo_ledger.py` (rerun to regenerate; counts below are computed, not hand-written).",
        f"- Ledger rows: {len(out_rows)} (`docs/llama-todo-ledger.jsonl`)",
        f"- Vendor register rows: {len(vendor_out)} (`docs/llama-vendor-register.jsonl`, separate file; vendor tree is excluded from the census scan, so 992 + 50 are disjoint populations)",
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
        "- Non-TODO rows (FIXME/XXX/HACK): `CONTEXT_READ` — the exact marker line is stored in the row `text` field as context evidence.",
        "- TODO rows: `UNTRIAGED` — no semantic class is claimed in this slice; class totals beyond the marker counts would be fabricated.",
        "- No row carries a closure claim (`closure: null` everywhere); closure requires evidence references added by later slices.",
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
        if record["pattern_group"]:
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
    with open(args.summary, "w", encoding="utf-8", newline="\n") as handle:
        handle.write("\n".join(lines))

    print(f"ledger rows: {len(out_rows)}  vendor rows: {len(vendor_out)}  pattern groups: {len(pattern_rows)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
