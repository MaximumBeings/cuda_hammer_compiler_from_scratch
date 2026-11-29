#!/usr/bin/env python3
"""Keep the Part 8 chapter listings byte-identical to docs/part8/code/*.

Each chapter marks where a source file belongs with a begin/end comment pair:

    <!-- listing:111_bench_cuda.cu:begin -->
    ```cuda
    ...copied from the file...
    ```
    <!-- listing:111_bench_cuda.cu:end -->

  python3 tools/embed_part8_listings.py          # rewrite every listing from its source file
  python3 tools/embed_part8_listings.py --check  # exit 1 if any listing is stale (used by tools/verify_part8.py)

tools/verify_book.py requires every file under docs/*/code/ to appear verbatim in a fenced block of its own
part; this script is how Part 8 satisfies that without anyone retyping 2,500 lines.
"""
from pathlib import Path
import re, sys

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs/part8"
LANG = {".cc": "cpp", ".cpp": "cpp", ".hpp": "cpp", ".cu": "cuda", ".cuh": "cuda", ".py": "python", ".sh": "bash"}
PAIR = re.compile(r"<!-- listing:(?P<name>[^:]+):begin -->\n.*?<!-- listing:(?P=name):end -->", re.S)


def render(name):
    src = (DOCS / "code" / name).read_text().strip("\n")
    return "<!-- listing:%s:begin -->\n```%s\n%s\n```\n<!-- listing:%s:end -->" % (name, LANG[Path(name).suffix], src, name)


def main(check):
    stale, seen = [], {}
    for page in sorted(DOCS.glob("*.md")):
        text = page.read_text()
        def sub(m):
            name = m.group("name")
            seen.setdefault(name, []).append(page.name)
            return render(name)
        new = PAIR.sub(sub, text)
        if new != text:
            stale.append(page.name)
            if not check:
                page.write_text(new)
    files = sorted(p.name for p in (DOCS / "code").iterdir() if p.is_file())
    missing = [f for f in files if f not in seen]
    dup = {k: v for k, v in seen.items() if len(v) > 1}
    if missing or dup:
        print("listing coverage problem: not embedded=%s embedded more than once=%s" % (missing, dup))
        return 1
    if check and stale:
        print("stale listings in: " + ", ".join(stale) + " (run tools/embed_part8_listings.py)")
        return 1
    print("%s: %d listings, %d pages %s" % ("checked" if check else "updated", len(seen), len(set(p for v in seen.values() for p in v)), "(stale: %s)" % stale if stale and not check else "in sync"))
    return 0


if __name__ == "__main__":
    sys.exit(main("--check" in sys.argv))
