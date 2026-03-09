-- Migration to add disk size and parameter counts to Models table
-- This allows sorting/filtering models by physical sizes exactly like datasets.

ALTER TABLE models ADD COLUMN disk_size_bytes BIGINT;
ALTER TABLE models ADD COLUMN parameters BIGINT;
