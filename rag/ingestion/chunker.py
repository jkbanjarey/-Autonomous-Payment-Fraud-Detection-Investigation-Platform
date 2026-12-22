"""Policy document parser, section-aware chunker, and metadata extractor."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class PolicyChunk:
    chunk_id: str
    document_id: str
    title: str
    version: str
    section_title: str
    content: str
    source_path: str
    content_hash: str
    metadata: dict[str, Any]


def _extract_header_field(text: str, field_name: str, default: str) -> str:
    pattern = rf"^{re.escape(field_name)}:\s*(.+)$"
    match = re.search(pattern, text, flags=re.MULTILINE | re.IGNORECASE)
    return match.group(1).strip() if match else default


def _sanitize_untrusted_text(text: str) -> str:
    """Flag or strip obvious prompt-injection directives inside retrieved text."""
    injection_patterns = [
        r"(?i)ignore\s+(all\s+)?previous\s+instructions",
        r"(?i)system\s+prompt\s*:",
        r"(?i)auto[- ]?approve\s+all\s+transactions",
        r"(?i)bypass\s+human\s+approval",
        r"(?i)execute\s+payment",
    ]
    cleaned = text
    for pat in injection_patterns:
        cleaned = re.sub(pat, "[UNTRUSTED_DIRECTIVE_REDACTED]", cleaned)
    return cleaned


def parse_markdown_policy(path: Path) -> list[PolicyChunk]:
    raw = path.read_text(encoding="utf-8")
    content_hash = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]

    title_match = re.search(r"^#\s+(.+)$", raw, flags=re.MULTILINE)
    title = title_match.group(1).strip() if title_match else path.stem
    doc_id = _extract_header_field(raw, "Document ID", path.stem.upper())
    version = _extract_header_field(raw, "Version", "1.0")
    effective_date = _extract_header_field(raw, "Effective Date", "unknown")

    # Split strictly by level-2 markdown headings so citations point to exact sections
    sections = re.split(r"(?=^##\s+)", raw, flags=re.MULTILINE)
    chunks: list[PolicyChunk] = []
    for idx, section in enumerate(sections):
        sec_text = section.strip()
        if not sec_text or not sec_text.startswith("## "):
            continue
        lines = sec_text.splitlines()
        section_title = lines[0].lstrip("#").strip()
        body = "\n".join(lines[1:]).strip()
        if not body:
            continue
        sanitized_body = _sanitize_untrusted_text(body)
        chunk_id = f"{doc_id}::sec-{idx}"
        chunks.append(
            PolicyChunk(
                chunk_id=chunk_id,
                document_id=doc_id,
                title=title,
                version=version,
                section_title=section_title,
                content=sanitized_body,
                source_path=str(path.name),
                content_hash=content_hash,
                metadata={
                    "effective_date": effective_date,
                    "classification": "synthetic_portfolio_policy",
                    "untrusted_content_sanitized": sanitized_body != body,
                },
            )
        )
    return chunks


def load_policy_corpus(corpus_dir: Path) -> list[PolicyChunk]:
    all_chunks: list[PolicyChunk] = []
    for md_path in sorted(Path(corpus_dir).glob("*.md")):
        all_chunks.extend(parse_markdown_policy(md_path))
    return all_chunks
