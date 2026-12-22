from bad_debt_prediction.data.data_validation import DataValidator
from bad_debt_prediction.data.data_merger import merge_dataset
from bad_debt_prediction.data.data_loader import load_all_data


# 1. Load datasets
datasets = load_all_data()

data = datasets["Data"]
additional_info = datasets["Additional_Info"]


# 2. Merge datasets
merged_data = merge_dataset(
    left_data=data,
    right_data=additional_info,
    key="Customer",
    how="left",
    validate=None
)


# 3. Basic validation
DataValidator.validate_dataframe(
    merged_data,
    "Merged Dataset"
)


# 4. Duplicate analysis
duplicate_report = DataValidator.generate_duplicate_report(
    merged_data,
    key="Customer"
)

print("\nDUPLICATE REPORT")
print(duplicate_report)


# 5. Missing-value analysis
missing_report = DataValidator.generate_missing_report(
    merged_data
)

print("\nMISSING VALUE REPORT")
print(missing_report)