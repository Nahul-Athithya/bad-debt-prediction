import argparse

from bad_debt_prediction.features.feature_selection import run_feature_study
from bad_debt_prediction.services.model_service import get_project_root, load_config, run_pipeline


def main(argv=None):
    parser = argparse.ArgumentParser(description="Bad debt model pipeline")
    parser.add_argument(
        "--feature-study", action="store_true",
        help="Select V2/V3 features and compare all three feature sets",
    )
    args = parser.parse_args(argv)
    if args.feature_study:
        config = load_config()
        root = get_project_root()
        result = run_feature_study(
            v1_path=root / "data" / "versions" / "v1" / "full.csv",
            output_dir=root / config["outputs"]["directory"],
            version_dir=root / "data" / "versions",
            test_size=config["training"]["test_size"],
            random_state=config["training"]["random_state"],
            positive_label=config["training"]["positive_label"],
            tracking_config=config.get("tracking", {}),
        )
        print("\nValidation-selected V3 model:", result["selected_model"])
        print("\nFeature-set test comparison:")
        print(result["comparison"].query("Result_For == 'Testing'").to_string(index=False))
        print("\nVersioned datasets generated; update them with DVC add.")
        return result

    result = run_pipeline()
    print("\nModel evaluation results:")
    print(result["results"].to_string(index=False))
    print(f"\nReports and results saved to: {result['output_dir']}")
    return result
