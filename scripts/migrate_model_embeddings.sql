-- Add the embedding column for 3072-dimensional vectors to models table
ALTER TABLE models ADD COLUMN IF NOT EXISTS embedding vector(3072);

-- Note: We don't need a strict HNSW index immediately unless scale demands it,
-- but the exact same vector ops will now work on this table.
