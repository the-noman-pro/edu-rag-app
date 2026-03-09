import asyncio
import os
from dotenv import load_dotenv

load_dotenv()

from workflow import get_app

async def test_ingestion():
    app = get_app()
    # Ingest a single dataset that we know has downstream models
    dataset_ids = ["databricks/databricks-dolly-15k"]

    print(f"Triggering ingestion for: {dataset_ids}")
    result = await app.ainvoke(
        {"dataset_ids": dataset_ids},
        config={"configurable": {"thread_id": "manual-test-run"}}
    )
    print("Ingestion complete. Extracted model lineages:")
    for d_id, models in result.get("model_links", {}).items():
        print(f"Dataset: {d_id}")
        for m in models:
            summary = m.get("summary", "")
            print(f" - Model: {m['model_id']} | Summary: {summary[:80] if summary else 'NO SUMMARY'}")

if __name__ == "__main__":
    asyncio.run(test_ingestion())
