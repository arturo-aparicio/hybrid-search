"""Step 2: Chunk Markdown docs by heading, embed locally, and load into pgvector + Postgres FTS."""

import argparse
import re
import time
from pathlib import Path

import psycopg
from pgvector.psycopg import register_vector
from sentence_transformers import SentenceTransformer

import config

HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
ANCHOR_RE = re.compile(r"\s*\{[^}]*\}\s*$")
INCLUDE_RE = re.compile(r"^\{\*.*\*\}\s*$")
ADMONITION_RE = re.compile(r"^///.*$")


def clean_markdown(text: str) -> str:
    """Remove MkDocs include directives and admonition fences, keeping prose and code."""
    lines = []
    for line in text.splitlines():
        if INCLUDE_RE.match(line.strip()):
            continue
        if ADMONITION_RE.match(line.strip()):
            continue
        lines.append(line)
    cleaned = "\n".join(lines)
    return re.sub(r"\n{3,}", "\n\n", cleaned).strip()


def split_by_headings(md_text: str, max_level: int) -> list[dict]:
    """Split a Markdown document into sections at headings up to max_level (ignoring code fences)."""
    sections: list[dict] = []
    heading_stack: list[tuple[int, str]] = []
    page_title = ""
    buf: list[str] = []
    in_code_fence = False

    def flush() -> None:
        body = "\n".join(buf).strip()
        if not body:
            return
        breadcrumb = " > ".join(title for _, title in heading_stack) or page_title or "Untitled"
        sections.append(
            {
                "page_title": page_title or breadcrumb.split(" > ")[0],
                "heading_path": breadcrumb,
                "body": body,
            }
        )

    for line in md_text.splitlines():
        stripped = line.strip()
        if stripped.startswith("```"):
            in_code_fence = not in_code_fence
            buf.append(line)
            continue

        if not in_code_fence:
            m = HEADING_RE.match(line)
            if m:
                level = len(m.group(1))
                title = ANCHOR_RE.sub("", m.group(2)).strip()
                if level == 1 and not page_title:
                    page_title = title
                if level <= max_level:
                    flush()
                    buf = []
                    heading_stack = [(lvl, t) for lvl, t in heading_stack if lvl < level]
                    heading_stack.append((level, title))
                    continue

        buf.append(line)

    flush()
    return sections


def subsplit_section(text: str, max_chars: int, overlap: int) -> list[str]:
    """If a section exceeds max_chars, split by paragraphs with character overlap."""
    if len(text) <= max_chars:
        return [text]

    paragraphs = [p.strip() for p in re.split(r"\n\n+", text) if p.strip()]
    chunks: list[str] = []
    current = ""

    for para in paragraphs:
        # Handle a single oversized paragraph by slicing with overlap
        if len(para) > max_chars:
            if current:
                chunks.append(current.strip())
                current = ""
            step = max(1, max_chars - overlap)
            for start in range(0, len(para), step):
                piece = para[start : start + max_chars].strip()
                if piece:
                    chunks.append(piece)
            continue

        candidate = f"{current}\n\n{para}".strip() if current else para
        if len(candidate) <= max_chars:
            current = candidate
        else:
            if current:
                chunks.append(current.strip())
            tail = current[-overlap:].strip() if overlap > 0 and current else ""
            current = f"{tail}\n\n{para}".strip() if tail and len(tail) + len(para) + 2 <= max_chars else para

    if current:
        chunks.append(current.strip())
    return chunks


def chunk_file(path: Path, docs_root: Path) -> list[dict]:
    """Read one Markdown file and return a list of chunk dicts ready for embedding."""
    raw = path.read_text(encoding="utf-8")
    cleaned = clean_markdown(raw)
    source_path = path.relative_to(docs_root).as_posix()
    sections = split_by_headings(cleaned, max_level=config.SPLIT_HEADING_LEVEL)

    chunks: list[dict] = []
    idx = 0
    for sec in sections:
        pieces = subsplit_section(sec["body"], config.MAX_CHUNK_CHARS, config.CHUNK_OVERLAP_CHARS)
        for piece in pieces:
            if len(piece) < config.MIN_CHUNK_CHARS:
                continue
            if config.PREPEND_CONTEXT:
                content = f"Page: {sec['page_title']}\nSection: {sec['heading_path']}\n\n{piece}"
            else:
                content = piece
            chunks.append(
                {
                    "source_path": source_path,
                    "page_title": sec["page_title"],
                    "heading_path": sec["heading_path"],
                    "chunk_index": idx,
                    "content": content,
                }
            )
            idx += 1
    return chunks


def recreate_table(conn: psycopg.Connection) -> None:
    """Recreate the chunks table using current config.EMBED_DIM and config.FTS_LANGUAGE."""
    with conn.cursor() as cur:
        cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
        cur.execute("DROP TABLE IF EXISTS chunks;")
        cur.execute(
            f"""
            CREATE TABLE chunks (
                id BIGSERIAL PRIMARY KEY,
                source_path TEXT NOT NULL,
                page_title TEXT NOT NULL,
                heading_path TEXT NOT NULL,
                chunk_index INT NOT NULL,
                content TEXT NOT NULL,
                embedding VECTOR({config.EMBED_DIM}) NOT NULL,
                fts TSVECTOR GENERATED ALWAYS AS (
                    setweight(to_tsvector('{config.FTS_LANGUAGE}', coalesce(page_title, '')), 'A') ||
                    setweight(to_tsvector('{config.FTS_LANGUAGE}', coalesce(heading_path, '')), 'B') ||
                    setweight(to_tsvector('{config.FTS_LANGUAGE}', coalesce(content, '')), 'C')
                ) STORED
            );
            CREATE INDEX idx_chunks_embedding_hnsw
                ON chunks USING hnsw (embedding vector_cosine_ops);
            CREATE INDEX idx_chunks_fts_gin
                ON chunks USING gin (fts);
            CREATE INDEX idx_chunks_source_path
                ON chunks (source_path);
            """
        )
    conn.commit()


def ingest(reset: bool = True) -> None:
    t0 = time.perf_counter()
    md_files = sorted(config.DOCS_DIR.rglob("*.md"))
    if not md_files:
        raise FileNotFoundError(f"No .md files found in {config.DOCS_DIR}. Run fetch_docs.py first.")

    all_chunks: list[dict] = []
    for path in md_files:
        all_chunks.extend(chunk_file(path, config.DOCS_DIR))

    lengths = [len(c["content"]) for c in all_chunks]
    print(
        f"Chunked {len(md_files)} files -> {len(all_chunks)} chunks "
        f"(chars: min={min(lengths)}, avg={sum(lengths)//len(lengths)}, max={max(lengths)})"
    )
    print(
        f"Knobs: SPLIT_HEADING_LEVEL={config.SPLIT_HEADING_LEVEL}, "
        f"MAX_CHUNK_CHARS={config.MAX_CHUNK_CHARS}, OVERLAP={config.CHUNK_OVERLAP_CHARS}, "
        f"PREPEND_CONTEXT={config.PREPEND_CONTEXT}"
    )

    print(f"Loading embedding model {config.EMBED_MODEL} ...")
    model = SentenceTransformer(config.EMBED_MODEL)
    texts = [c["content"] for c in all_chunks]
    embeddings = model.encode(texts, batch_size=64, normalize_embeddings=True, show_progress_bar=True)

    if embeddings.shape[1] != config.EMBED_DIM:
        raise ValueError(
            f"Model {config.EMBED_MODEL} produced dim={embeddings.shape[1]}, "
            f"but config.EMBED_DIM={config.EMBED_DIM}. Update EMBED_DIM to match."
        )

    with psycopg.connect(config.DATABASE_URL) as conn:
        if reset:
            recreate_table(conn)
        register_vector(conn)

        with conn.cursor() as cur:
            rows = [
                (
                    c["source_path"],
                    c["page_title"],
                    c["heading_path"],
                    c["chunk_index"],
                    c["content"],
                    emb.tolist(),
                )
                for c, emb in zip(all_chunks, embeddings)
            ]
            cur.executemany(
                """
                INSERT INTO chunks (source_path, page_title, heading_path, chunk_index, content, embedding)
                VALUES (%s, %s, %s, %s, %s, %s)
                """,
                rows,
            )
        conn.commit()

    elapsed = time.perf_counter() - t0
    print(f"Inserted {len(all_chunks)} chunks into Postgres in {elapsed:.1f}s.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Chunk and ingest Markdown docs into pgvector + FTS.")
    parser.add_argument("--no-reset", action="store_true", help="Append without dropping existing chunks table.")
    args = parser.parse_args()
    ingest(reset=not args.no_reset)
