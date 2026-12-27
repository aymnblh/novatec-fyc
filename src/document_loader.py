"""Chargement et découpage (chunking) intelligent du corpus documentaire NOVATEC."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Document:
    """Représente un document interne complet du corpus."""

    doc_id: str
    source: str
    title: str
    content: str
    path: Path


@dataclass
class Chunk:
    """Représente un segment textuel indexé par le RAG ou analysé par GraphRAG."""

    chunk_id: str
    doc_id: str
    source: str
    title: str
    section: str
    text: str


def _extract_title(text: str, fallback: str) -> str:
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("# "):
            return stripped[2:].strip()
    return fallback


def load_documents(data_dir: Path) -> list[Document]:
    """Charge tous les fichiers Markdown numérotés du corpus NOVATEC (exclut README.md)."""
    if not data_dir.exists():
        raise FileNotFoundError(f"Répertoire corpus introuvable : {data_dir}")

    docs: list[Document] = []
    for path in sorted(data_dir.glob("*.md")):
        if path.name.lower() == "readme.md":
            continue
        content = path.read_text(encoding="utf-8").strip()
        if not content:
            continue
        doc_id = path.stem
        title = _extract_title(content, fallback=doc_id)
        docs.append(
            Document(
                doc_id=doc_id,
                source=path.name,
                title=title,
                content=content,
                path=path,
            )
        )
    return docs


def _split_markdown_sections(content: str) -> list[tuple[str, str]]:
    """Découpe un document Markdown en sections (en-tête ##, contenu)."""
    lines = content.splitlines()
    sections: list[tuple[str, list[str]]] = []
    current_section = "En-tête & Métadonnées"
    current_lines: list[str] = []

    for line in lines:
        if re.match(r"^#{2,3}\s+", line):
            if current_lines:
                sections.append((current_section, current_lines))
            current_section = re.sub(r"^#{2,3}\s+", "", line).strip()
            current_lines = [line]
        else:
            current_lines.append(line)

    if current_lines:
        sections.append((current_section, current_lines))

    return [(sec, "\n".join(buf).strip()) for sec, buf in sections if "\n".join(buf).strip()]


def chunk_documents(
    documents: list[Document],
    chunk_size: int = 520,
    chunk_overlap: int = 80,
) -> list[Chunk]:
    """Découpe les documents en chunks sémantiques respectant les sections et paragraphes."""
    chunks: list[Chunk] = []

    for doc in documents:
        sections = _split_markdown_sections(doc.content)
        local_idx = 0

        for section_name, section_text in sections:
            if len(section_text) <= chunk_size:
                local_idx += 1
                chunks.append(
                    Chunk(
                        chunk_id=f"{doc.doc_id}__c{local_idx:02d}",
                        doc_id=doc.doc_id,
                        source=doc.source,
                        title=doc.title,
                        section=section_name,
                        text=f"[{doc.title} — {section_name}]\n{section_text}",
                    )
                )
                continue

            # Découpage par paragraphes puis fenêtre glissante si nécessaire
            paragraphs = [p.strip() for p in re.split(r"\n\s*\n", section_text) if p.strip()]
            buffer = ""
            for para in paragraphs:
                candidate = f"{buffer}\n\n{para}".strip() if buffer else para
                if len(candidate) <= chunk_size:
                    buffer = candidate
                else:
                    if buffer:
                        local_idx += 1
                        chunks.append(
                            Chunk(
                                chunk_id=f"{doc.doc_id}__c{local_idx:02d}",
                                doc_id=doc.doc_id,
                                source=doc.source,
                                title=doc.title,
                                section=section_name,
                                text=f"[{doc.title} — {section_name}]\n{buffer}",
                            )
                        )
                        overlap_tail = buffer[-chunk_overlap:] if chunk_overlap > 0 else ""
                        buffer = f"{overlap_tail}\n{para}".strip() if overlap_tail else para
                    else:
                        # Paragraphe unique plus long que chunk_size
                        start = 0
                        while start < len(para):
                            end = min(start + chunk_size, len(para))
                            piece = para[start:end].strip()
                            local_idx += 1
                            chunks.append(
                                Chunk(
                                    chunk_id=f"{doc.doc_id}__c{local_idx:02d}",
                                    doc_id=doc.doc_id,
                                    source=doc.source,
                                    title=doc.title,
                                    section=section_name,
                                    text=f"[{doc.title} — {section_name}]\n{piece}",
                                )
                            )
                            if end >= len(para):
                                break
                            start = max(end - chunk_overlap, start + 1)
                        buffer = ""

            if buffer:
                local_idx += 1
                chunks.append(
                    Chunk(
                        chunk_id=f"{doc.doc_id}__c{local_idx:02d}",
                        doc_id=doc.doc_id,
                        source=doc.source,
                        title=doc.title,
                        section=section_name,
                        text=f"[{doc.title} — {section_name}]\n{buffer}",
                    )
                )

    return chunks
