-- SQL statements to add new columns to the `models` table

ALTER TABLE models ADD COLUMN downloads INTEGER DEFAULT 0;
ALTER TABLE models ADD COLUMN likes INTEGER DEFAULT 0;
ALTER TABLE models ADD COLUMN library_name VARCHAR;
ALTER TABLE models ADD COLUMN tags TEXT;
ALTER TABLE models ADD COLUMN pipeline_tag VARCHAR;
ALTER TABLE models ADD COLUMN created_at TIMESTAMP WITH TIME ZONE;
ALTER TABLE models ADD COLUMN gated BOOLEAN DEFAULT FALSE;
ALTER TABLE models ADD COLUMN profile_data JSONB;

-- Note: In models.py we renamed architecture back to architecture, but in lineage_fetcher it passes pipeline_tag for both.
-- The previous schema already had `architecture`. `pipeline_tag` is the new column.
