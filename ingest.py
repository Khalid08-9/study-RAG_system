import argparse
import hashlib
import os
import re
from collections import Counter
from pathlib import Path
from typing import Any

import chromadb
import fitz  
from dotenv import load_dotenv
from google import genai
from google.genai import types
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

CHROMA_DIR = "./chroma_db"
DATA_DIR = "./data"
COLLECTION_NAME = "study_companion"
EMBEDDING_MODEL = "gemini-embedding-001"
EMBED_BATCH_SIZE = 50

# Matches common academic/textbook headings (numbered, Roman numerals, or standard sections)
HEADING_REGEX = re.compile(
    r"^(?:"
    r"(?:chapter|section|part|appendix|module|lecture)\s+[0-9ivxlcdmA-Z]+|"
    r"\d+(?:\.\d+)*\.?\s+[A-Z][^\n]{1,90}|"
    r"[IVXLC]+\.\s+[A-Z][^\n]{1,90}|"
    r"(?:abstract|introduction|background|related work|methodology|methods|"
    r"experiments|results|discussion|conclusion|conclusions|references|summary)"
    r")$",
    re.IGNORECASE,
)


def get_genai_client() -> genai.Client:
    """Initialize the Google GenAI client using GEMINI_API_KEY from environment."""
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "GEMINI_API_KEY is not set. Add it to your .env file before running."
        )
    return genai.Client(api_key=api_key)


def get_chroma_collection() -> chromadb.Collection:
    """Return (or create) the persistent ChromaDB collection configured with cosine distance."""
    Path(CHROMA_DIR).mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=CHROMA_DIR)
    return client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )


def compute_file_hash(file_path: Path) -> str:
    """Compute SHA-256 hash of a file to detect duplicate or modified uploads."""
    hasher = hashlib.sha256()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def _estimate_body_font_size(doc: fitz.Document) -> float:
    """Determine the modal (most frequent by character count) font size in the PDF."""
    size_counts: Counter[float] = Counter()
    for page in doc:
        page_dict = page.get_text("dict", flags=fitz.TEXTFLAGS_TEXT)
        for block in page_dict.get("blocks", []):
            if block.get("type") != 0:
                continue
            for line in block.get("lines", []):
                for span in line.get("spans", []):
                    text = span.get("text", "").strip()
                    if text:
                        rounded_size = round(float(span.get("size", 11.0)), 1)
                        size_counts[rounded_size] += len(text)

    if not size_counts:
        return 11.0
    return size_counts.most_common(1)[0][0]


def _is_section_heading(
    line_text: str,
    line_size: float,
    is_bold: bool,
    body_font_size: float,
) -> bool:
    """Determine whether a text line is a section heading via font heuristics and regex."""
    cleaned = re.sub(r"\s+", " ", line_text).strip()
    if len(cleaned) < 3 or len(cleaned) > 120:
        return False

    # Ignore pure page numbers, punctuation, or body sentences ending in terminal punctuation
    if cleaned.isdigit() or cleaned.endswith((",", ";", ".", "?", "!")):
        return False

    larger_than_body = line_size >= body_font_size * 1.15
    matches_pattern = bool(HEADING_REGEX.match(cleaned))

    if larger_than_body and not cleaned.islower():
        return True
    if is_bold and line_size >= body_font_size * 0.98 and matches_pattern:
        return True
    if matches_pattern and len(cleaned) <= 75:
        return True

    return False


def parse_pdf_with_sections(pdf_path: Path) -> list[dict[str, Any]]:
    """
    Extract text page-by-page (1-indexed) while tracking section headings across pages.
    Returns a list of section-contiguous segments with {source, page, section, text}.
    """
    segments: list[dict[str, Any]] = []
    current_section = "Introduction / Front Matter"

    with fitz.open(pdf_path) as doc:
        body_font_size = _estimate_body_font_size(doc)

        for page_num, page in enumerate(doc, start=1):
            page_dict = page.get_text("dict", flags=fitz.TEXTFLAGS_TEXT)
            current_lines: list[str] = []

            for block in page_dict.get("blocks", []):
                if block.get("type") != 0:
                    continue

                for line in block.get("lines", []):
                    spans = line.get("spans", [])
                    if not spans:
                        continue

                    raw_line = "".join(span.get("text", "") for span in spans)
                    cleaned_line = re.sub(r"\s+", " ", raw_line).strip()
                    if not cleaned_line:
                        continue

                    max_size = max(float(span.get("size", 0.0)) for span in spans)
                    # Bit 4 (value 16) in PyMuPDF span flags denotes bold text
                    is_bold = any(bool(int(span.get("flags", 0)) & 16) for span in spans)

                    if _is_section_heading(cleaned_line, max_size, is_bold, body_font_size):
                        if current_lines:
                            segments.append(
                                {
                                    "source": pdf_path.name,
                                    "page": page_num,
                                    "section": current_section,
                                    "text": "\n".join(current_lines),
                                }
                            )
                            current_lines = []
                        current_section = cleaned_line
                    else:
                        current_lines.append(cleaned_line)

            if current_lines:
                segments.append(
                    {
                        "source": pdf_path.name,
                        "page": page_num,
                        "section": current_section,
                        "text": "\n".join(current_lines),
                    }
                )

    return segments


def embed_documents(texts: list[str], client: genai.Client) -> list[list[float]]:
    """Generate document retrieval embeddings in batches using gemini-embedding-001."""
    all_embeddings: list[list[float]] = []
    for start in range(0, len(texts), EMBED_BATCH_SIZE):
        batch = texts[start : start + EMBED_BATCH_SIZE]
        response = client.models.embed_content(
            model=EMBEDDING_MODEL,
            contents=batch,
            config=types.EmbedContentConfig(task_type="RETRIEVAL_DOCUMENT"),
        )
        all_embeddings.extend([emb.values for emb in response.embeddings])
    return all_embeddings


def ingest_pdf(file_path: str | Path, force_reindex: bool = False) -> dict[str, Any]:
    """
    Parse, chunk, embed, and store a single PDF in ChromaDB.
    Skips ingestion if the exact file hash is already indexed unless force_reindex=True.
    """
    pdf_path = Path(file_path)
    if not pdf_path.exists() or pdf_path.suffix.lower() != ".pdf":
        raise FileNotFoundError(f"Valid PDF file not found: {pdf_path}")

    collection = get_chroma_collection()
    file_hash = compute_file_hash(pdf_path)

    existing = collection.get(where={"source": pdf_path.name}, include=["metadatas"])
    if existing["ids"]:
        existing_hashes = {
            meta.get("file_hash") for meta in (existing["metadatas"] or []) if meta
        }
        if not force_reindex and file_hash in existing_hashes:
            return {
                "file": pdf_path.name,
                "status": "skipped",
                "chunks": len(existing["ids"]),
                "reason": "Already indexed with identical content.",
            }
        # Remove stale chunks before re-indexing modified or forced files
        collection.delete(where={"source": pdf_path.name})

    segments = parse_pdf_with_sections(pdf_path)
    if not segments:
        return {
            "file": pdf_path.name,
            "status": "empty",
            "chunks": 0,
            "reason": "No extractable text found (PDF may be scanned images).",
        }

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=600,
        chunk_overlap=100,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    chunk_texts: list[str] = []
    chunk_metadatas: list[dict[str, Any]] = []
    chunk_ids: list[str] = []

    chunk_counter = 0
    for segment in segments:
        splits = splitter.split_text(segment["text"])
        for split_text in splits:
            cleaned_chunk = split_text.strip()
            if not cleaned_chunk:
                continue
            chunk_ids.append(f"{pdf_path.name}::p{segment['page']}::c{chunk_counter}")
            chunk_texts.append(cleaned_chunk)
            chunk_metadatas.append(
                {
                    "source": segment["source"],
                    "page": int(segment["page"]),
                    "section": str(segment["section"]),
                    "file_hash": file_hash,
                }
            )
            chunk_counter += 1

    if not chunk_texts:
        return {
            "file": pdf_path.name,
            "status": "empty",
            "chunks": 0,
            "reason": "Document produced zero non-empty text chunks.",
        }

    client = get_genai_client()
    embeddings = embed_documents(chunk_texts, client)

    collection.add(
        ids=chunk_ids,
        documents=chunk_texts,
        metadatas=chunk_metadatas,
        embeddings=embeddings,
    )

    return {
        "file": pdf_path.name,
        "status": "indexed",
        "chunks": len(chunk_texts),
    }


def ingest_directory(
    data_dir: str | Path = DATA_DIR,
    force_reindex: bool = False,
) -> list[dict[str, Any]]:
    """Ingest all PDF files located in data_dir."""
    directory = Path(data_dir)
    directory.mkdir(parents=True, exist_ok=True)
    pdf_files = sorted(directory.glob("*.pdf"))
    return [ingest_pdf(pdf_file, force_reindex=force_reindex) for pdf_file in pdf_files]


def get_indexed_sources() -> list[str]:
    """Return a sorted list of unique PDF filenames currently stored in ChromaDB."""
    collection = get_chroma_collection()
    records = collection.get(include=["metadatas"])
    sources = {
        meta["source"]
        for meta in (records.get("metadatas") or [])
        if meta and "source" in meta
    }
    return sorted(sources)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Ingest PDF lecture notes and papers into local ChromaDB."
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default=DATA_DIR,
        help="Directory containing PDF files (default: ./data)",
    )
    parser.add_argument(
        "--reindex",
        action="store_true",
        help="Force re-indexing of already ingested PDFs.",
    )
    args = parser.parse_args()

    results = ingest_directory(data_dir=args.data_dir, force_reindex=args.reindex)
    if not results:
        print(f"No PDF files found in '{args.data_dir}'.")
    else:
        for res in results:
            print(f"[{res['status'].upper()}] {res['file']} ({res['chunks']} chunks)")