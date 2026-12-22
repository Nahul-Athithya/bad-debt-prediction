from bad_debt_prediction.data.data_loader import load_all_data


datasets = load_all_data()

print("Return type:", type(datasets))
print("Return value:", datasets)