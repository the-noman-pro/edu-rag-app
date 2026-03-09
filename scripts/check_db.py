import sys
from infrastructure.database.connection import get_session
from infrastructure.database.models import Dataset

def check_db():
    session = next(get_session())
    print("--- Database Records ---")
    datasets = session.query(Dataset).all()
    print(f"Total datasets in DB: {len(datasets)}\n")
    for ds in datasets:
        print(f"ID: {ds.id} | HF_ID: {ds.hf_id}")
        print(f"  Summary: {ds.summary}")
        print(f"  Homepage: {ds.homepage_url}")
        print(f"  Token count: {ds.token_count}")
        print(f"  Instances: {ds.number_of_instances}")
        print(f"  Citation: {ds.citation[:80] if ds.citation else None}")
        print("-" * 50)

if __name__ == "__main__":
    check_db()
