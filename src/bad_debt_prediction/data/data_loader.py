from pathlib import Path
from .loader_factory import LoaderFactory


PROJECT_ROOT = Path(__file__).resolve().parents[3]

RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"


def load_all_data(raw_data_dir: Path = RAW_DATA_DIR, sheets: dict | None = None):

    datasets = {}

    if not raw_data_dir.exists():
        raise FileNotFoundError(f"Raw data directory not found: {raw_data_dir}")

    for file_path in sorted(raw_data_dir.iterdir()):

        if not file_path.is_file():
            continue

        loader = LoaderFactory.get_loader(file_path, (sheets or {}).get(file_path.stem, 0))

        dataset_name = file_path.stem

        datasets[dataset_name] = loader.load(file_path)

    return datasets

