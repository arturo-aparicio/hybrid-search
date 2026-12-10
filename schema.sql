CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS chunks (
    id BIGSERIAL PRIMARY KEY,
    source_path TEXT NOT NULL,        -- e.g. "tutorial/dependencies/index.md"
    page_title TEXT NOT NULL,         -- H1 title of the page
    heading_path TEXT NOT NULL,       -- breadcrumb e.g. "Dependencies > Create a dependency"
    chunk_index INT NOT NULL,         -- order within the document
    content TEXT NOT NULL,            -- raw chunk text (plus optional context header)
    embedding VECTOR(384) NOT NULL,   -- matches config.EMBED_DIM (384 for bge-small-en-v1.5)
    fts TSVECTOR GENERATED ALWAYS AS (
        setweight(to_tsvector('english', coalesce(page_title, '')), 'A') ||
        setweight(to_tsvector('english', coalesce(heading_path, '')), 'B') ||
        setweight(to_tsvector('english', coalesce(content, '')), 'C')
    ) STORED
);

-- Vector similarity index (HNSW with cosine distance)
CREATE INDEX IF NOT EXISTS idx_chunks_embedding_hnsw
    ON chunks USING hnsw (embedding vector_cosine_ops);

-- Full-text keyword search index (GIN on weighted tsvector)
CREATE INDEX IF NOT EXISTS idx_chunks_fts_gin
    ON chunks USING gin (fts);

-- Fast lookup / cleanup by source file
CREATE INDEX IF NOT EXISTS idx_chunks_source_path
    ON chunks (source_path);
