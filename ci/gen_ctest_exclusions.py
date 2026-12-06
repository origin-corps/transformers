#!/usr/bin/env python3
"""Generate per-profile CTest label/exclude commands from ctest-exclusions.tsv.

Single-sourced: ci/ctest-exclusions.tsv is the only hand-edited table.
Snapshots under ci/snapshots/<profile>.txt are generated from it and pinned
by `--check` (registered as the CTest test `test_ctest_exclusions_snapshot`).

Profiles and their label selections mirror the reference workflow set:
  debug-main, release-main  -> ctest -L main          (build-cpu style)
  low-perf                  -> ctest -L main          (heavies dropped)
  model                     -> ctest -L model         (models-check style)
  behavior                  -> ctest -L behavior      (behavior-check style)
  apple-main                -> ctest -L main          (build-apple style)
  vulkan-main               -> ctest -L "main backend"
  openvino-main             -> ctest -L main
  hrx                       -> ctest -L backend       (self-hosted HRX style)
  sanitize                  -> ctest -L main          (build-sanitize style)

Usage:
  gen_ctest_exclusions.py --list
  gen_ctest_exclusions.py --profile <name>          # print snapshot text
  gen_ctest_exclusions.py --write-snapshots         # regenerate ci/snapshots/
  gen_ctest_exclusions.py --check                   # fail if snapshots drift
"""
import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TABLE = HERE / "ctest-exclusions.tsv"
SNAPSHOT_DIR = HERE / "snapshots"

# profile -> CTest label expression printed after -L (verbatim tokens).
PROFILES = {
    "debug-main": "main",
    "release-main": "main",
    "low-perf": "main",
    "model": "model",
    "behavior": "behavior",
    "apple-main": "main",
    "vulkan-main": "main backend",
    "openvino-main": "main",
    "hrx": "backend",
    "sanitize": "main",
}


def load_table(path):
    """Return {profile: [(pattern, reason), ...]} preserving file order."""
    rows = {}
    for lineno, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split("\t")
        if len(parts) != 3:
            raise SystemExit(f"{path}:{lineno}: expected 3 tab-separated columns")
        profile, pattern, reason = (p.strip() for p in parts)
        if profile not in PROFILES:
            raise SystemExit(f"{path}:{lineno}: unknown profile {profile!r}")
        rows.setdefault(profile, []).append((pattern, reason))
    return rows


def render(profile, rows):
    pats = sorted({p for p, _ in rows})
    regex = "|".join(pats) if pats else "(none)"
    labels = PROFILES[profile]
    if pats:
        command = f'ctest -L "{labels}" -E "{regex}" --output-on-failure'
    else:
        command = f'ctest -L "{labels}" --output-on-failure'
    lines = [
        f"profile: {profile}",
        f"labels: {labels}",
        f"exclude-regex: {regex}",
        f"command: {command}",
        "exclusions:",
    ]
    if rows:
        lines += [f"  - {p} :: {r}" for p, r in rows]
    else:
        lines.append("  - (none)")
    return "\n".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--list", action="store_true", help="list profiles")
    group.add_argument("--profile", help="print generated text for one profile")
    group.add_argument("--write-snapshots", action="store_true", help="rewrite ci/snapshots/")
    group.add_argument("--check", action="store_true", help="verify snapshots match the table")
    args = ap.parse_args(argv)

    table = load_table(TABLE)
    if args.list:
        for name in PROFILES:
            print(name)
        return 0
    if args.profile:
        if args.profile not in PROFILES:
            raise SystemExit(f"unknown profile {args.profile!r}")
        sys.stdout.write(render(args.profile, table.get(args.profile, [])))
        return 0
    if args.write_snapshots:
        SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)
        for name in PROFILES:
            (SNAPSHOT_DIR / f"{name}.txt").write_text(
                render(name, table.get(name, [])), encoding="utf-8"
            )
        print(f"wrote {len(PROFILES)} snapshots to {SNAPSHOT_DIR}")
        return 0
    # --check
    failures = []
    for name in PROFILES:
        snap = SNAPSHOT_DIR / f"{name}.txt"
        expected = render(name, table.get(name, []))
        if not snap.exists():
            failures.append(f"{name}: snapshot missing (run --write-snapshots)")
        elif snap.read_text(encoding="utf-8") != expected:
            failures.append(f"{name}: snapshot drift (run --write-snapshots)")
    extra = sorted(p.name for p in SNAPSHOT_DIR.glob("*.txt")) if SNAPSHOT_DIR.exists() else []
    known = {f"{n}.txt" for n in PROFILES}
    for name in extra:
        if name not in known:
            failures.append(f"{name}: unexpected snapshot file")
    if failures:
        for f in failures:
            print(f"FAIL {f}", file=sys.stderr)
        return 1
    print(f"ctest-exclusions snapshots OK ({len(PROFILES)} profiles)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
