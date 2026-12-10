"""Split the Gutenberg text of The Adventures of Sherlock Holmes into passages.

A passage is one or more consecutive paragraphs from a single story, merged
until it reaches roughly TARGET_CHARS characters, so a citation points at a
unit a person can find and read. Ids look like "s01-004": story number, then
passage number within that story.

Source: Project Gutenberg ebook 1661, public domain in the United States.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

RAW = Path("data/raw/sherlock.txt")
OUT = Path("data/chunks.jsonl")
TARGET_CHARS = 700
MIN_CHARS = 200

HEADING = re.compile(r"^([IVX]+)\. (.+)$")
PART_MARK = re.compile(r"^[IVX]+\.$")
SMALL_WORDS = {"a", "an", "the", "of", "in", "on", "and", "to", "for", "with"}


def title_case(heading: str) -> str:
    words = heading.lower().split()
    return " ".join(
        w if (i and w in SMALL_WORDS) else w.capitalize() for i, w in enumerate(words)
    )


def read_body() -> str:
    text = RAW.read_text(encoding="utf-8")
    start = text.index("\nI. A SCANDAL IN BOHEMIA")
    text = text[start:]
    for marker in ("*** END OF THE PROJECT GUTENBERG", "End of the Project Gutenberg"):
        if marker in text:
            text = text[: text.index(marker)]
    return text


def split_stories(body: str) -> list[tuple[str, list[str]]]:
    stories: list[tuple[str, list[str]]] = []
    current_title = None
    current_lines: list[str] = []
    for line in body.splitlines():
        match = HEADING.match(line)
        if match and match.group(2).strip().isupper():
            if current_title is not None:
                stories.append((current_title, current_lines))
            current_title = title_case(match.group(2).strip())
            current_lines = []
            continue
        current_lines.append(line)
    if current_title is not None:
        stories.append((current_title, current_lines))
    return stories


def paragraphs(lines: list[str]) -> list[str]:
    text = "\n".join(lines)
    out = []
    for block in re.split(r"\n\s*\n", text):
        clean = " ".join(block.split())
        if not clean or PART_MARK.match(clean):
            continue
        out.append(clean)
    return out


def build() -> list[dict]:
    chunks = []
    for story_no, (title, lines) in enumerate(split_stories(read_body()), start=1):
        buffer: list[str] = []
        size = 0
        index = 0

        def flush() -> None:
            nonlocal buffer, size, index
            if not buffer:
                return
            index += 1
            chunks.append(
                {
                    "id": f"s{story_no:02d}-{index:03d}",
                    "story": title,
                    "text": " ".join(buffer),
                }
            )
            buffer = []
            size = 0

        for para in paragraphs(lines):
            buffer.append(para)
            size += len(para)
            if size >= TARGET_CHARS:
                flush()
        if buffer and size >= MIN_CHARS:
            flush()
        elif buffer and chunks:
            last = chunks[-1]
            if last["story"] == title:
                last["text"] = last["text"] + " " + " ".join(buffer)
            else:
                flush()
    return chunks


if __name__ == "__main__":
    chunks = build()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", encoding="utf-8") as handle:
        for chunk in chunks:
            handle.write(json.dumps(chunk, ensure_ascii=False) + "\n")
    stories = {c["story"] for c in chunks}
    print(f"{len(chunks)} passages across {len(stories)} stories")
    print(f"characters per passage: min {min(len(c['text']) for c in chunks)}, "
          f"median {sorted(len(c['text']) for c in chunks)[len(chunks)//2]}, "
          f"max {max(len(c['text']) for c in chunks)}")
