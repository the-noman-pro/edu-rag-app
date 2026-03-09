import json
import os
from huggingface_hub import HfApi


def main():
    client = HfApi()
    output_dir = os.path.dirname(os.path.abspath(__file__))

    print("Fetching list of top datasets...")
    # 1. Fetch list of top 10 downloaded datasets
    datasets = client.list_datasets(sort="downloads", direction=-1, limit=10)

    datasets_list = [d.__dict__ for d in datasets]

    with open(os.path.join(output_dir, "hf_datasets_list.json"), "w") as f:
        json.dump(datasets_list, f, indent=2, default=str)
    print("✅ Saved hf_datasets_list.json")

    # Pick a specific dataset to deep-dive into
    target_dataset = "bigcode/commitpackft"
    print(f"\nFetching detailed info for dataset: {target_dataset}...")

    # 2. Details of specific dataset
    ds_info = client.dataset_info(target_dataset)

    with open(os.path.join(output_dir, "hf_dataset_details.json"), "w") as f:
        # Fetch the dataset card text which acts as the main description
        from huggingface_hub import DatasetCard
        try:
            card = DatasetCard.load(target_dataset)
            ds_info.__dict__["readme_text"] = card.text
        except Exception as e:
            print(f"⚠️ Failed to fetch dataset README: {e}")
            ds_info.__dict__["readme_text"] = None
            
        json.dump(ds_info.__dict__, f, indent=2, default=str)
    print("✅ Saved hf_dataset_details.json")

    print(
        f"\nFetching detailed Viewer configuration & split sizes for {target_dataset}..."
    )
    import requests

    # 2.5 Fetch datasets-server detailed info (row counts, file sizes, configurations)
    try:
        res = requests.get(
            f"https://datasets-server.huggingface.co/info?dataset={target_dataset}"
        )
        if res.status_code == 200:
            dataset_server_info = res.json()
            with open(
                os.path.join(output_dir, "hf_dataset_viewer_metrics.json"), "w"
            ) as f:
                json.dump(dataset_server_info, f, indent=2, default=str)
            print("✅ Saved hf_dataset_viewer_metrics.json")
        else:
            print(
                f"⚠️ Failed to fetch viewer metrics HTTP {res.status_code}: {res.text}"
            )
    except Exception as e:
        print(f"⚠️ Failed to fetch viewer metrics: {e}")

    print(f"\nFetching models fine-tuned on {target_dataset}...")
    # 3. List of models fine-tuned on the dataset
    models = client.list_models(filter=f"dataset:{target_dataset}")

    models_list = [m.__dict__ for m in models]
    print(len(models_list))

    with open(os.path.join(output_dir, "hf_models_list.json"), "w") as f:
        json.dump(models_list, f, indent=2, default=str)
    print("✅ Saved hf_models_list.json")

    print("\nAll tasks completed successfully!")


if __name__ == "__main__":
    main()
