import os
from huggingface_hub import HfApi, login, CommitOperationDelete, CommitOperationAdd
from pathlib import Path

def final_sync(repo_id, token, local_dir="datasets"):
    # os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
    login(token=token)
    api = HfApi()
    
    print(f"Starting final sync for {repo_id}...")
    
    try:
        # 1. Get remaining files to delete
        files = api.list_repo_files(repo_id=repo_id, repo_type="dataset")
        files_to_delete = [f for f in files if f.startswith("verify_physics/")]
        
        operations = [CommitOperationDelete(path_in_repo=f) for f in files_to_delete]
        
        # 2. Add new files
        local_path = Path(local_dir)
        for f in local_path.glob("*.tar.gz"):
            operations.append(
                CommitOperationAdd(
                    path_in_repo=f.name,
                    path_or_fileobj=str(f)
                )
            )
        
        print(f"Executing single commit with {len(operations)} operations...")
        api.create_commit(
            repo_id=repo_id,
            operations=operations,
            commit_message="Clean old data and upload new multi-volume datasets",
            repo_type="dataset"
        )
        print("Sync successful!")
        
    except Exception as e:
        print(f"Sync failed: {e}")

if __name__ == "__main__":
    final_sync("jack925/Newtons_rings", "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")
