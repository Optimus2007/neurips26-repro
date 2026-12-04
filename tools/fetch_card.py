"""Save a paper's claim card from the hackathon claim list.

Usage: python tools/fetch_card.py <arxiv_id> [out_dir]
Writes <out_dir>/claim_card.json (default out_dir: projects/<arxiv_id>).
"""
import json
import sys
import urllib.request
from pathlib import Path

URL = "https://neurips-2026-mlintern-repro-papers.static.hf.space/data/p/{}.json"


def main():
    arxiv_id = sys.argv[1]
    out = Path(sys.argv[2] if len(sys.argv) > 2 else f"projects/{arxiv_id}")
    out.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(URL.format(arxiv_id), timeout=30) as r:
        card = json.load(r)
    (out / "claim_card.json").write_text(json.dumps(card, indent=1, ensure_ascii=False) + "\n")
    print(f"{card['title']}\nClaim: {card['claim']}\nSource: {card.get('source')}")
    for k, v in card.get("details", []):
        print(f"- {k}: {v}")


if __name__ == "__main__":
    main()
