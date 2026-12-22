import pandas as pd
from pathlib import Path

from .base_loader import BaseDataLoader


class CSVLoader(BaseDataLoader):

    def read_file(self, file_path: Path) -> pd.DataFrame:

        return pd.read_csv(file_path)