from pathlib import Path

from .strategies.excel_loader import ExcelLoader
from .strategies.csv_loader import CSVLoader


class LoaderFactory:

    @staticmethod
    def get_loader(file_path: Path, sheet_name=0):

        extension = file_path.suffix.lower()

        loaders = {
            ".xlsx": ExcelLoader,
            ".xls": ExcelLoader,
            ".xlsm": ExcelLoader,
            ".csv": CSVLoader
        }

        loader_class = loaders.get(extension)

        if loader_class is None:
            raise ValueError(
                f"Unsupported file format: {extension}"
            )

        return loader_class(sheet_name=sheet_name) if loader_class is ExcelLoader else loader_class()
