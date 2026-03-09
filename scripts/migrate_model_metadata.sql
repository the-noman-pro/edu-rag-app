-- Add license and languages columns to the models table

ALTER TABLE models ADD COLUMN IF NOT EXISTS license VARCHAR;
ALTER TABLE models ADD COLUMN IF NOT EXISTS languages TEXT;
