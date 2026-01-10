import os
from huggingface_hub import HfApi, login
from pathlib import Path

def force_upload(repo_id, token, local_dir="datasets"):
    os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
    login(token=token)
    api = HfApi()
    
    print(f"Uploading folder {local_dir} to {repo_id}...")
    try:
        api.upload_folder(
            folder_path=local_dir,
            repo_id=repo_id,
            repo_type="dataset",
            commit_message="Upload new dataset packages"
        )
        print("Upload successful!")
    except Exception as e:
        print(f"Upload failed: {e}")

if __name__ == "__main__":
    force_upload("jack925/Newtons_rings", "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")
