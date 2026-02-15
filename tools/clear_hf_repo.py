
from huggingface_hub import HfApi, list_repo_files, CommitOperationDelete
import os

token = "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"
repo_id = "jack925/Newtons_rings"
repo_type = "dataset"

api = HfApi(token=token)

print(f"Fetching file list for {repo_id}...")
files = list_repo_files(repo_id=repo_id, repo_type=repo_type)

# Preserve important metadata files
preserve = [".gitattributes", "README.md", ".gitignore"]
to_delete = [f for f in files if f not in preserve and not f.startswith(".git/")]

if not to_delete:
    print("No files to delete (repository is already clean or only contains metadata).")
else:
    print(f"Found {len(to_delete)} files to delete.")
    
    operations = [CommitOperationDelete(path_in_repo=f) for f in to_delete]
    
    # Perform deletion in a single commit
    try:
        api.create_commit(
            repo_id=repo_id,
            repo_type=repo_type,
            operations=operations,
            commit_message="Clear existing data files before uploading split packages"
        )
        print("Successfully cleared the repository.")
    except Exception as e:
        print(f"Error during deletion: {e}")
