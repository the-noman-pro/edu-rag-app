import json
import os
import time
from huggingface_hub import HfApi, DatasetCard
from typing import List, Dict

TARGET_DATASETS = 100
BATCH_SIZE = 20

def main():
    client = HfApi()
    output_dir = os.path.dirname(os.path.abspath(__file__))
    output_file = os.path.join(output_dir, "hf_100_readmes.json")
    
    print(f"Fetching list of top {TARGET_DATASETS} datasets by downloads...")
    
    # 1. Fetch the list of datasets first
    datasets = list(client.list_datasets(sort="downloads", direction=-1, limit=TARGET_DATASETS))
    dataset_ids = [d.id for d in datasets]
    
    print(f"Discovered {len(dataset_ids)} dataset IDs. Beginning batch fetch...")
    
    results: List[Dict[str, str]] = []
    
    # Process in batches to avoid overwhelming the API
    for i in range(0, len(dataset_ids), BATCH_SIZE):
        batch = dataset_ids[i:i + BATCH_SIZE]
        print(f"\nProcessing batch {i//BATCH_SIZE + 1}/{(len(dataset_ids)-1)//BATCH_SIZE + 1} ({len(batch)} datasets)...")
        
        for ds_id in batch:
            try:
                card = DatasetCard.load(ds_id)
                results.append({
                    "id": ds_id,
                    "readme": card.text
                })
                print(f"  ✓ {ds_id}")
            except Exception as e:
                print(f"  ✗ Failed to fetch README for {ds_id}: {str(e)}")
                results.append({
                    "id": ds_id,
                    "readme": None
                })
                
        # Small sleep between batches to respect rate limits (especially unauthenticated)
        if i + BATCH_SIZE < len(dataset_ids):
            print("  Sleeping for 2 seconds to respect API rate limits...")
            time.sleep(2)
            
    print(f"\nSuccessfully processed {len(results)} datasets.")
    
    # Save the huge array
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
        
    print(f"✅ Saved all READMEs to {output_file}")

if __name__ == "__main__":
    main()
