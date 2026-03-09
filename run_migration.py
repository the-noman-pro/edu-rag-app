"""Database migration — flatten profile_data JSONB into individual columns.

Adds new columns for both datasets and models tables, migrates existing
JSONB data into the new columns, then drops the old profile_data columns.
"""

from core.logger import get_logger
from infrastructure.database.connection import engine
from sqlalchemy import text

logger = get_logger("migration")

with engine.connect() as conn:
    try:
        # --- Dataset table: add flattened profile columns ---
        conn.execute(text("ALTER TABLE datasets ADD COLUMN IF NOT EXISTS homepage_url VARCHAR;"))
        conn.execute(text("ALTER TABLE datasets ADD COLUMN IF NOT EXISTS repository_url VARCHAR;"))
        conn.execute(text("ALTER TABLE datasets ADD COLUMN IF NOT EXISTS paper_url VARCHAR;"))
        conn.execute(text("ALTER TABLE datasets ADD COLUMN IF NOT EXISTS data_splits TEXT;"))
        conn.execute(text("ALTER TABLE datasets ADD COLUMN IF NOT EXISTS data_fields TEXT;"))
        conn.execute(text("ALTER TABLE datasets ADD COLUMN IF NOT EXISTS token_count VARCHAR;"))
        conn.execute(text("ALTER TABLE datasets ADD COLUMN IF NOT EXISTS number_of_instances VARCHAR;"))
        conn.execute(text("ALTER TABLE datasets ADD COLUMN IF NOT EXISTS source_data TEXT;"))
        conn.execute(text("ALTER TABLE datasets ADD COLUMN IF NOT EXISTS processing_steps TEXT;"))
        conn.execute(text("ALTER TABLE datasets ADD COLUMN IF NOT EXISTS has_human_annotations BOOLEAN;"))
        conn.execute(text("ALTER TABLE datasets ADD COLUMN IF NOT EXISTS personal_and_sensitive_info TEXT;"))
        conn.execute(text("ALTER TABLE datasets ADD COLUMN IF NOT EXISTS biases_and_limitations TEXT;"))
        conn.execute(text("ALTER TABLE datasets ADD COLUMN IF NOT EXISTS citation TEXT;"))

        # --- Model table: add flattened profile columns ---
        conn.execute(text("ALTER TABLE models ADD COLUMN IF NOT EXISTS summary TEXT;"))
        conn.execute(text("ALTER TABLE models ADD COLUMN IF NOT EXISTS intended_uses TEXT;"))
        conn.execute(text("ALTER TABLE models ADD COLUMN IF NOT EXISTS limitations TEXT;"))
        conn.execute(text("ALTER TABLE models ADD COLUMN IF NOT EXISTS training_parameters TEXT;"))
        conn.execute(text("ALTER TABLE models ADD COLUMN IF NOT EXISTS evaluation_results TEXT;"))
        # Previous migration columns (idempotent)
        conn.execute(text("ALTER TABLE models ADD COLUMN IF NOT EXISTS disk_size_bytes BIGINT;"))
        conn.execute(text("ALTER TABLE models ADD COLUMN IF NOT EXISTS parameters BIGINT;"))
        conn.execute(text("ALTER TABLE models ADD COLUMN IF NOT EXISTS license VARCHAR;"))
        conn.execute(text("ALTER TABLE models ADD COLUMN IF NOT EXISTS languages TEXT;"))
        # New model metadata columns
        conn.execute(text("ALTER TABLE models ADD COLUMN IF NOT EXISTS model_type VARCHAR;"))
        conn.execute(text("ALTER TABLE models ADD COLUMN IF NOT EXISTS datasets TEXT;"))

        # --- Migrate existing JSONB data (only if profile_data column exists) ---
        has_profile_col = conn.execute(text("""
            SELECT EXISTS (
                SELECT 1 FROM information_schema.columns
                WHERE table_name = 'datasets' AND column_name = 'profile_data'
            );
        """)).scalar()

        if has_profile_col:
            logger.info("Found profile_data column — migrating JSONB data into flat columns")
            conn.execute(text("""
                UPDATE datasets SET
                    homepage_url = profile_data->'urls'->>'homepage_url',
                    repository_url = profile_data->'urls'->>'repository_url',
                    paper_url = profile_data->'urls'->>'paper_url',
                    data_splits = profile_data->'dataset_structure'->'data_splits'::text,
                    data_fields = profile_data->'dataset_structure'->'data_fields'::text,
                    token_count = profile_data->'statistics'->>'token_count',
                    number_of_instances = profile_data->'statistics'->>'number_of_instances',
                    source_data = profile_data->'creation_and_curation'->'source_data'::text,
                    processing_steps = profile_data->'creation_and_curation'->'processing_steps'::text,
                    has_human_annotations = (profile_data->'creation_and_curation'->>'has_human_annotations')::boolean,
                    personal_and_sensitive_info = profile_data->'considerations'->>'personal_and_sensitive_info',
                    biases_and_limitations = profile_data->'considerations'->>'biases_and_limitations',
                    citation = profile_data->>'citation'
                WHERE profile_data IS NOT NULL;
            """))

            conn.execute(text("""
                UPDATE models SET
                    summary = profile_data->>'description',
                    intended_uses = profile_data->'intended_uses'::text,
                    limitations = profile_data->'limitations'::text,
                    training_parameters = profile_data->>'training_parameters',
                    evaluation_results = profile_data->>'evaluation_results'
                WHERE profile_data IS NOT NULL;
            """))

            # --- Drop old JSONB columns ---
            conn.execute(text("ALTER TABLE datasets DROP COLUMN IF EXISTS profile_data;"))
            conn.execute(text("ALTER TABLE models DROP COLUMN IF EXISTS profile_data;"))
        else:
            logger.info("No profile_data column found — skipping JSONB migration (already flat)")

        conn.commit()
        logger.info("Migration successful: profile_data flattened into individual columns")
    except Exception as e:
        logger.error(f"Migration failed: {e}")
