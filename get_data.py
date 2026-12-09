from pathlib import Path
import shutil
import kagglehub

DATASET_HANDLE = "masoudnickparvar/brain-tumor-mri-dataset"


def download_dataset() -> Path:
    # Anchor paths to the folder where get_data.py lives (Project_Proposal/)
    project_root = Path(__file__).resolve().parent
    data_dir = project_root / "data"

    # Skip download if Training and Testing folders already exist
    if (data_dir / "Training").exists() and (data_dir / "Testing").exists():
        print(f"Dataset already present at: {data_dir}")
        return data_dir

    print(f"Downloading '{DATASET_HANDLE}' from Kaggle...")
    cached_path = Path(kagglehub.dataset_download(DATASET_HANDLE))

    data_dir.mkdir(parents=True, exist_ok=True)

    # Copy extracted Training/ and Testing/ folders into Project_Proposal/data/
    for item in cached_path.iterdir():
        dest = data_dir / item.name
        if item.is_dir():
            if dest.exists():
                shutil.rmtree(dest)
            shutil.copytree(item, dest)
        else:
            shutil.copy2(item, dest)

    print(f"Done! Dataset ready at: {data_dir}")
    return data_dir


if __name__ == "__main__":
    download_dataset()