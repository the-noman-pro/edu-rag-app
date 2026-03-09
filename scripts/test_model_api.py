import os
import json
from huggingface_hub import HfApi


def test_model_api():
    api = HfApi()

    # Fetch 10 models trained on a known dataset, sorted by downloads
    dataset_id = "squad"
    raw_models = list(
        api.list_models(
            filter=f"dataset:{dataset_id}",
            limit=10,
            sort="downloads",
            direction=-1,
        )
    )

    results = []
    for rm in raw_models:
        model_id = getattr(rm, "id", "")
        if not model_id:
            continue

        # Get detailed model info
        info = api.model_info(model_id, files_metadata=True)

        # Try fetching the README
        try:
            readme = api.hf_hub_download(repo_id=model_id, filename="README.md")
            with open(readme, "r") as f:
                readme_content = f.read()
        except Exception as e:
            readme_content = f"Failed to fetch README: {e}"

        data = info.__dict__.copy()
        data["readme_length"] = len(readme_content)
        data["readme_preview"] = readme_content[:500] if len(readme_content) > 0 else ""
        results.append(data)

        print(f"Fetched {model_id}")

    with open("scripts/test_model_output.json", "w") as f:
        json.dump(results, f, indent=2, default=str)

    print(f"\nSaved {len(results)} models to scripts/test_model_output.json")


if __name__ == "__main__":
    test_model_api()
