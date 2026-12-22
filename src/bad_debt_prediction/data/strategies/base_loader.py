from abc import ABC, abstractmethod
from pathlib import Path
import pandas as pd


class BaseDataLoader(ABC):

    def load(self, file_path: Path) -> pd.DataFrame:
        """
        Template method defining the loading workflow.
        """

        self.validate_file(file_path)

        data = self.read_file(file_path)

        self.validate_data(data)

        return data

    def validate_file(self, file_path: Path):
        if not file_path.exists():
            raise FileNotFoundError(
                f"File not found: {file_path}"
            )

        if not file_path.is_file():
            raise ValueError(
                f"Invalid file path: {file_path}"
            )

    @abstractmethod
    def read_file(self, file_path: Path) -> pd.DataFrame:
        pass

    def validate_data(self, data: pd.DataFrame):
        if data.empty:
            raise ValueError("Loaded dataset is empty.")