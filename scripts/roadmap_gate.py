#!/usr/bin/env python3
"""Release gate: fail if any roadmap item in docs/roadmap.md is still open.

Every roadmap item is priority P0 and a release blocker (see docs/roadmap.md §1.3),
so the v1.0.0 release requires zero unchecked checkboxes.
"""

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ROADMAP = ROOT / "docs" / "roadmap.md"


def main() -> int:
    text = ROADMAP.read_text(encoding="utf-8")
    open_items = []
    for lineno, line in enumerate(text.splitlines(), 1):
        m = re.match(r"^\s*-\s*\[ \]\s*\*\*([^*]+)\*\*", line)
        if m:
            open_items.append((lineno, m.group(1).strip(), line.strip()))
    print(f"roadmap_gate: {len(open_items)} open item(s)")
    for lineno, ident, line in open_items:
        print(f"  {lineno}: {ident}  -- {line[:100]}")
    if open_items:
        print("FAIL: all roadmap items are P0 release blockers; none may remain open.")
        return 1
    print("PASS: every roadmap item is complete.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
PY
chmod +x /home/rsd/REPOS/quarrel-rs/scripts/roadmap_gate.py