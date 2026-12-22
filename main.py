import argparse
from pathlib import Path

from bad_debt_prediction.features.feature_selection import run_feature_study
from bad_debt_prediction.services.model_service import PROJECT_ROOT, load_config, run_pipeline


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Bad debt model pipeline")
    parser.add_argument("--feature-study", action="store_true",
                        help="Select V2/V3 features and compare all three feature sets")
    args = parser.parse_args()
    if args.feature_study:
        config = load_config()
        result = run_feature_study(
            v1_path=PROJECT_ROOT / "data" / "versions" / "v1" / "full.csv",
            output_dir=PROJECT_ROOT / config["outputs"]["directory"],
            version_dir=PROJECT_ROOT / "data" / "versions",
            test_size=config["training"]["test_size"],
            random_state=config["training"]["random_state"],
            positive_label=config["training"]["positive_label"],
        )
        print("\nValidation-selected V3 model:", result["selected_model"])
        print("\nFeature-set test comparison:")
        print(result["comparison"].query("Result_For == 'Testing'").to_string(index=False))
        print("\nVersioned datasets generated; run DVC add for the V2 and V3 CSV files.")
    else:
        result = run_pipeline()
        print("\nModel evaluation results:")
        print(result["results"].to_string(index=False))
        print(f"\nReports and results saved to: {result['output_dir']}")
