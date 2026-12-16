
from pathlib import Path
import zipfile
import shutil

ROOT = Path(__file__).resolve().parent
ARCHIVE = ROOT / "archive.zip"
DATASET_DIR = ROOT / "dataset"
TARGET = DATASET_DIR / "lfw_funneled"

def main():
    if not ARCHIVE.exists():
        print("archive.zip not found!")
        return

    DATASET_DIR.mkdir(exist_ok=True)

    print("Extracting LFW dataset...")

    with zipfile.ZipFile(ARCHIVE, "r") as z:
        folder = next(
            (n for n in z.namelist()
             if n.endswith("lfw_funneled/")),
            None
        )

        if folder is None:
            print("lfw_funneled folder not found!")
            return

        prefix = folder

        for name in z.namelist():
            if name.startswith(prefix) and name.lower().endswith(".jpg"):
                relative = name[len(prefix):]
                destination = TARGET / relative

                destination.parent.mkdir(
                    parents=True, exist_ok=True
                )

                with z.open(name) as src:
                    with open(destination, "wb") as dst:
                        shutil.copyfileobj(src, dst)

    print("Dataset extracted successfully!")
    print("Location:", TARGET)

if __name__ == "__main__":
    main()
