from pathlib import Path
import pandas as pd


# -------------------------
# Paths
# -------------------------

predictions = Path(
    r"results\degradation_evaluation\runs\full\predictions"
)

analysis_file = Path(
    r"results\analysis.parquet"
)


# -------------------------
# Columns to keep
# -------------------------

columns = [
    "sample_id",
    "condition_id",
    "model_id",
    "true_class_index",
    "true_class_name",
    "predicted_class_index",
    "predicted_class_name",
    "correct",
    "confidence",
    "prediction_margin",
    "prediction_entropy",
    "inference_time_ms",
    "degradation_time_ms",
]


# -------------------------
# Load prediction files
# -------------------------

parquet_files = sorted(
    predictions.rglob("*.parquet")
)

print("Parquet files found:", len(parquet_files))

datasets = []

for file in parquet_files:
    dataframe = pd.read_parquet(
        file,
        columns=columns,
    )

    # The folder names tell us which degradation
    # and severity this prediction file belongs to.
    relative_path = file.relative_to(predictions)

    dataframe["degradation"] = relative_path.parts[0]
    dataframe["severity"] = relative_path.parts[1]

    datasets.append(dataframe)


# -------------------------
# Build analysis dataset
# -------------------------

analysis = pd.concat(
    datasets,
    ignore_index=True,
)


# -------------------------
# Checks
# -------------------------

duplicate_rows = analysis.duplicated(
    subset=[
        "sample_id",
        "condition_id",
        "model_id",
    ]
).sum()

print("Shape:", analysis.shape)
print("Duplicate rows:", duplicate_rows)
print("Samples:", analysis["sample_id"].nunique())
print("Models:", analysis["model_id"].nunique())
print("Conditions:", analysis["condition_id"].nunique())


# -------------------------
# Save
# -------------------------

analysis.to_parquet(
    analysis_file,
    index=False,
)

print("Saved:", analysis_file)
