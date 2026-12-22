# Dataset versions

`feature_sets.yaml` defines the stable dataset family and the planned feature
set versions. `v1` is the complete post-cleaning dataset. `v2` and `v3` are
materialized after training-only feature selection is completed in step 3.

The version CSV files are stored in DVC, not Git. Git stores the small `.dvc`
pointer files, the schema, and the feature-set manifest. DVC currently uses its
local cache; configure a shared DVC remote before expecting another machine to
retrieve the dataset with `dvc pull`.

To refresh the V1 snapshot after running the pipeline:

```powershell
.\venv\Scripts\python.exe main.py
.\venv\Scripts\python.exe -m dvc add data/versions/v1/full.csv
git add data/versions/v1/full.csv.dvc data/versions/v1/.gitignore data/versions/v1/schema.json
git add data/versions/feature_sets.yaml
git commit -m "Refresh full feature dataset version"
```

The target column is `OUTCOME`. Feature selection must use only training data;
the fixed evaluation split is recorded in `feature_sets.yaml`.
