import os
from huggingface_hub import HfApi, login
from pathlib import Path
import argparse

def upload_to_hf(repo_id, token, local_dir="datasets", mirror=True):
    if mirror:
        os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
    
    print(f"Logging into Hugging Face...")
    login(token=token)
    
    api = HfApi()
    
    # 1. List current files
    print(f"Checking repository {repo_id}...")
    try:
        files = api.list_repo_files(repo_id=repo_id, repo_type="dataset")
        print(f"Found {len(files)} files in repository.")
        
        # 2. Delete old files in a single commit
        from huggingface_hub import CommitOperationDelete
        files_to_delete = [f for f in files if f not in ["README.md", ".gitattributes"]]
        if files_to_delete:
            print(f"Deleting {len(files_to_delete)} old files in one commit...")
            operations = [CommitOperationDelete(path_in_repo=f) for f in files_to_delete]
            api.create_commit(
                repo_id=repo_id,
                operations=operations,
                commit_message="Clear old dataset files",
                repo_type="dataset"
            )
            print("Old files cleared.")
    except Exception as e:
        print(f"Error checking/clearing repository: {e}")
        # If it's a rate limit, we might still want to try uploading if the user cleared it manually
        # but here we'll stop to be safe.
        return

    # 3. Upload new files using upload_folder for efficiency
    local_path = Path(local_dir)
    if not local_path.exists():
        print(f"Error: Local directory {local_dir} does not exist.")
        return

    print(f"Uploading files from {local_dir} to {repo_id}...")
    api.upload_folder(
        folder_path=local_dir,
        repo_id=repo_id,
        repo_type="dataset",
        commit_message="Upload new multi-volume dataset packages"
    )
    
    print("\nSuccessfully uploaded all datasets to Hugging Face!")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Upload datasets to Hugging Face")
    parser.add_argument("--repo", default="jack925/Newtons_rings", help="HF Repo ID")
    parser.add_argument("--token", required=True, help="HF Access Token")
    parser.add_argument("--dir", default="datasets", help="Local directory with tar.gz files")
    parser.add_argument("--no-mirror", action="store_false", dest="mirror", help="Disable hf-mirror.com")
    
    args = parser.parse_args()
    upload_to_hf(args.repo, args.token, args.dir, args.mirror)
