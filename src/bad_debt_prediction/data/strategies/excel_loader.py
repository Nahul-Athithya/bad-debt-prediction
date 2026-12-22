import pandas as pd
from pathlib import Path

from .base_loader import BaseDataLoader

class ExcelLoader(BaseDataLoader):

    def __init__(self, sheet_name=0):
        self.sheet_name = sheet_name

    def read_file(self, file_path: Path) -> pd.DataFrame:
        return pd.read_excel(
            file_path,
            sheet_name=self.sheet_name,
            engine="openpyxl",
        )
