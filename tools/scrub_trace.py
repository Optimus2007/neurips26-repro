"""Scrub secrets and personal data from a Claude Code session transcript (.jsonl) before publishing.

Usage: python tools/scrub_trace.py <in.jsonl> <out.jsonl>
Replaces tokens/keys, email addresses and home-folder paths, then reports what it replaced.
Always skim the output by hand too: no regex list is complete.
"""
import re
import sys
from collections import Counter

PATTERNS = [
    ("hf_token", re.compile(r"hf_[A-Za-z0-9]{20,}")),
    ("github_token", re.compile(r"gh[opusr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}")),
    ("anthropic_key", re.compile(r"sk-ant-[A-Za-z0-9\-_]{20,}")),
    ("openai_key", re.compile(r"sk-(?:proj-)?[A-Za-z0-9\-_]{20,}")),
    ("modal_token", re.compile(r"\b(?:ak|as)-[A-Za-z0-9]{16,}\b")),
    ("aws_key", re.compile(r"AKIA[0-9A-Z]{16}")),
    ("email", re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}")),
    ("home_path", re.compile(r"/Users/[^/\s\"']+|/home/[^/\s\"']+")),
    ("volume_path", re.compile(r"/Volumes/[^/\s\"']+")),
]
REPLACE = {"home_path": "/Users/USER", "volume_path": "/Volumes/DRIVE"}


def scrub(text, counts):
    for name, pat in PATTERNS:
        text, n = pat.subn(REPLACE.get(name, f"<REDACTED_{name.upper()}>"), text)
        counts[name] += n
    return text


def main():
    src, dst = sys.argv[1], sys.argv[2]
    counts = Counter()
    with open(src, encoding="utf-8") as fi, open(dst, "w", encoding="utf-8") as fo:
        for line in fi:
            fo.write(scrub(line, counts))
    print("Replacements:", dict(counts))


if __name__ == "__main__":
    main()
