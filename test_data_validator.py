from bad_debt_prediction.data.data_loader import load_all_data
from bad_debt_prediction.data.data_validation import DataValidator

from test_all import test_summary



datasets = load_all_data()

for name, dataframe in datasets.items():

    DataValidator.validate_dataframe(
        dataframe,
        name
    )

    DataValidator.validate_merge_key(
        dataframe,
        "Customer",
        name
    )

test_summary(datasets)