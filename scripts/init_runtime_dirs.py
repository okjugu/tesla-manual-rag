from pathlib import Path
import os


project_root = Path(os.getenv("PROJECT_ROOT", Path(__file__).resolve().parents[1]))
runtime_root = Path(os.getenv("RUNTIME_ROOT", project_root / "runtime"))

dirs = [
    runtime_root / "data" / "processed_docs",
    runtime_root / "data" / "saved_index",
    runtime_root / "data" / "saved_images",
    runtime_root / "data" / "mongodb" / "data",
    runtime_root / "data" / "mongodb" / "log",
]

for path in dirs:
    path.mkdir(parents=True, exist_ok=True)
    print(f"created: {path}")
