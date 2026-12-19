import shutil
from pathlib import Path
import kagglehub

# Download the Full TMDB Movies Dataset (1M+ movies, all languages)
dataset_path = Path(kagglehub.dataset_download("asaniczka/tmdb-movies-dataset-2023-930k-movies"))
print("Dataset path:", dataset_path)

# See what CSV file is inside
csv_files = list(dataset_path.glob("*.csv"))
print("CSV files found:", [f.name for f in csv_files])

data_dir = Path("data")
data_dir.mkdir(exist_ok=True)

for csv_file in csv_files:
    shutil.copy2(csv_file, data_dir / csv_file.name)
    size_mb = (data_dir / csv_file.name).stat().st_size / (1024 * 1024)
    print(f"Copied {csv_file.name} ({size_mb:.1f} MB) -> data/")