from bad_debt_prediction.services.model_service import run_pipeline


if __name__ == "__main__":
    result = run_pipeline()
    print("\nModel evaluation results:")
    print(result["results"].to_string(index=False))
    print(f"\nReports and results saved to: {result['output_dir']}")
