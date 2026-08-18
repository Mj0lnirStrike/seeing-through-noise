from pathlib import Path
import argparse
import json
import subprocess
import sys

import pyarrow.parquet as pq


# -------------------------
# Paths
# -------------------------

project = Path(__file__).resolve().parents[1]

scripts = project / "scripts"
src = project / "src"
configs = project / "configs"
data = project / "data"
models = project / "models"
results = project / "results"

evaluation_config_file = (
    configs
    / "degradation_evaluation.json"
)

parameter_config_file = (
    configs
    / "degradation_parameters.json"
)

run_folder = (
    results
    / "degradation_evaluation"
    / "runs"
    / "full"
)

predictions_folder = (
    run_folder
    / "predictions"
)

analysis_file = (
    results
    / "analysis.parquet"
)


# -------------------------
# Pipeline
# -------------------------

steps = [
    (
        "Prepare CIFAR-10 data",
        "prepare_data.py",
    ),
    (
        "Train models",
        "train_models.py",
    ),
    (
        "Evaluate robustness",
        "evaluate_robustness.py",
    ),
    (
        "Build analysis dataset",
        "build_analysis_dataset.py",
    ),
]


# -------------------------
# Helpers
# -------------------------

def passed(message):
    print(f"[OK] {message}")


def require(condition, message):
    if not condition:
        raise RuntimeError(message)

    passed(message)


def run_command(command):
    result = subprocess.run(
        command,
        cwd=project,
        capture_output=True,
        text=True,
    )

    if result.returncode != 0:
        if result.stdout:
            print(result.stdout)

        if result.stderr:
            print(result.stderr)

        raise RuntimeError(
            "Command failed:\n"
            + " ".join(
                str(part)
                for part in command
            )
        )

    return result


# -------------------------
# Python checks
# -------------------------

def check_python_files():
    python_files = [
        scripts / "prepare_data.py",
        scripts / "train_models.py",
        scripts / "evaluate_robustness.py",
        scripts / "build_analysis_dataset.py",
        scripts / "pipeline.py",
        src
        / "seeing_through_noise"
        / "__init__.py",
        src
        / "seeing_through_noise"
        / "image_degradations.py",
    ]

    for file in python_files:
        require(
            file.exists(),
            f"Found {file.relative_to(project)}",
        )

        source = file.read_text(
            encoding="utf-8"
        )

        compile(
            source,
            str(file),
            "exec",
        )

    passed(
        "All published Python files compile"
    )


def check_script_imports():
    code = (
        "import runpy, sys; "
        "runpy.run_path("
        "sys.argv[1], "
        "run_name='pipeline_check'"
        ")"
    )

    for _, script_name in steps:
        script = scripts / script_name

        run_command(
            [
                sys.executable,
                "-B",
                "-c",
                code,
                str(script),
            ]
        )

    passed(
        "All pipeline scripts import successfully"
    )


# -------------------------
# Data checks
# -------------------------

def check_raw_data():
    raw_folder = (
        data
        / "raw_batches"
        / "cifar-10-batches-py"
    )

    expected_files = [
        raw_folder / "batches.meta",
        raw_folder / "data_batch_1",
        raw_folder / "data_batch_2",
        raw_folder / "data_batch_3",
        raw_folder / "data_batch_4",
        raw_folder / "data_batch_5",
        raw_folder / "test_batch",
    ]

    missing = [
        file
        for file in expected_files
        if not file.exists()
    ]

    require(
        not missing,
        "CIFAR-10 raw batches are present",
    )


def count_images(folder):
    return sum(
        1
        for _ in folder.rglob("*.png")
    )


def check_split():
    split = data / "split"

    expected_counts = {
        "train": 48000,
        "validation": 6000,
        "test": 6000,
    }

    for name, expected in expected_counts.items():
        folder = split / name

        require(
            folder.is_dir(),
            f"Found data/split/{name}",
        )

        actual = count_images(folder)

        require(
            actual == expected,
            (
                f"data/split/{name}: "
                f"{actual:,} images"
            ),
        )


# -------------------------
# Configuration checks
# -------------------------

def load_configs():
    require(
        evaluation_config_file.exists(),
        "Found degradation_evaluation.json",
    )

    require(
        parameter_config_file.exists(),
        "Found degradation_parameters.json",
    )

    with open(
        evaluation_config_file,
        "r",
        encoding="utf-8",
    ) as file:
        evaluation_config = json.load(file)

    with open(
        parameter_config_file,
        "r",
        encoding="utf-8",
    ) as file:
        parameter_config = json.load(file)

    passed(
        "Both configuration files are valid JSON"
    )

    return (
        evaluation_config,
        parameter_config,
    )


def check_degradations(parameter_config):
    degradation_names = [
        name
        for name, settings
        in parameter_config[
            "degradations"
        ].items()
        if settings.get(
            "enabled",
            True,
        )
    ]

    require(
        len(degradation_names) == 16,
        "16 degradations are enabled",
    )

    code = (
        "import sys; "
        "sys.path.insert(0, sys.argv[1]); "
        "from seeing_through_noise "
        "import image_degradations as d; "
        "missing = ["
        "name for name in sys.argv[2:] "
        "if not callable(getattr(d, name, None))"
        "]; "
        "assert not missing, "
        "f'Missing degradation functions: {missing}'"
    )

    run_command(
        [
            sys.executable,
            "-B",
            "-c",
            code,
            str(src),
            *degradation_names,
        ]
    )

    passed(
        "All configured degradations "
        "exist in image_degradations.py"
    )

    return degradation_names


# -------------------------
# Checkpoint checks
# -------------------------

def check_checkpoints(evaluation_config):
    enabled_models = [
        model
        for model
        in evaluation_config["models"]
        if model.get(
            "enabled",
            True,
        )
    ]

    require(
        len(enabled_models) == 3,
        "3 evaluation models are enabled",
    )

    checkpoint_code = (
        "import sys, torch; "
        "checkpoint = torch.load("
        "sys.argv[1], "
        "map_location='cpu', "
        "weights_only=False"
        "); "
        "assert isinstance(checkpoint, dict); "
        "assert 'model_state_dict' in checkpoint"
    )

    for model in enabled_models:
        checkpoint = (
            project
            / model["checkpoint"]
        )

        require(
            checkpoint.is_file(),
            (
                f"Found checkpoint for "
                f"{model['model_id']}"
            ),
        )

        run_command(
            [
                sys.executable,
                "-B",
                "-c",
                checkpoint_code,
                str(checkpoint),
            ]
        )

        passed(
            (
                f"Checkpoint loads: "
                f"{model['model_id']}"
            )
        )

    return enabled_models


# -------------------------
# Evaluator check
# -------------------------

def check_evaluator():
    result = run_command(
        [
            sys.executable,
            "-B",
            str(
                scripts
                / "evaluate_robustness.py"
            ),
            "--dry-run",
        ]
    )

    require(
        (
            "Dry run complete. "
            "No inference was run."
            in result.stdout
        ),
        "Robustness evaluator dry-run succeeds",
    )

    print()
    print(result.stdout.strip())


# -------------------------
# Result checks
# -------------------------

def parquet_rows(file):
    return (
        pq.ParquetFile(file)
        .metadata
        .num_rows
    )


def check_results(
    evaluation_config,
    degradation_names,
    enabled_models,
):
    severity_count = len(
        evaluation_config[
            "conditions"
        ][
            "severity_groups"
        ]
    )

    include_clean = evaluation_config[
        "conditions"
    ].get(
        "include_clean_baseline",
        False,
    )

    condition_count = (
        len(degradation_names)
        * severity_count
    )

    if include_clean:
        condition_count += 1

    model_count = len(
        enabled_models
    )

    test_count = count_images(
        data
        / "split"
        / "test"
    )

    expected_partitions = (
        condition_count
        * model_count
    )

    expected_rows = (
        test_count
        * condition_count
        * model_count
    )

    require(
        run_folder.is_dir(),
        "Full evaluation run folder exists",
    )

    required_files = [
        run_folder
        / "conditions.parquet",
        run_folder
        / "samples.parquet",
        run_folder
        / "metrics"
        / "condition_metrics.csv",
        run_folder
        / "run_metadata.json",
        run_folder
        / "errors.csv",
        analysis_file,
    ]

    for file in required_files:
        require(
            file.is_file(),
            (
                "Found "
                + str(
                    file.relative_to(
                        project
                    )
                )
            ),
        )

    prediction_files = list(
        predictions_folder.rglob(
            "*.parquet"
        )
    )

    require(
        len(prediction_files)
        == expected_partitions,
        (
            "Prediction partitions: "
            f"{len(prediction_files):,}"
        ),
    )

    conditions_file = (
        run_folder
        / "conditions.parquet"
    )

    samples_file = (
        run_folder
        / "samples.parquet"
    )

    require(
        parquet_rows(
            conditions_file
        )
        == condition_count,
        (
            "conditions.parquet: "
            f"{condition_count:,} rows"
        ),
    )

    require(
        parquet_rows(
            samples_file
        )
        == test_count,
        (
            "samples.parquet: "
            f"{test_count:,} rows"
        ),
    )

    require(
        parquet_rows(
            analysis_file
        )
        == expected_rows,
        (
            "analysis.parquet: "
            f"{expected_rows:,} rows"
        ),
    )


# -------------------------
# Check workflow
# -------------------------

def check_workflow():
    print()
    print("-------------------------")
    print("Pipeline check")
    print("-------------------------")
    print(
        "No training or inference "
        "will be run."
    )

    check_python_files()
    check_script_imports()

    check_raw_data()
    check_split()

    (
        evaluation_config,
        parameter_config,
    ) = load_configs()

    degradation_names = (
        check_degradations(
            parameter_config
        )
    )

    enabled_models = (
        check_checkpoints(
            evaluation_config
        )
    )

    check_evaluator()

    check_results(
        evaluation_config,
        degradation_names,
        enabled_models,
    )

    print()
    print("-------------------------")
    print("Pipeline check passed")
    print("-------------------------")
    print(
        "The existing workflow inputs, "
        "checkpoints, evaluation setup, "
        "and result artifacts are consistent."
    )


# -------------------------
# Run workflow
# -------------------------

def run_step(
    number,
    name,
    script,
):
    print()
    print("-------------------------")
    print(
        f"Step {number}: {name}"
    )
    print("-------------------------")

    subprocess.run(
        [
            sys.executable,
            str(
                scripts
                / script
            ),
        ],
        cwd=project,
        check=True,
    )


def run_pipeline():
    for number, (
        name,
        script,
    ) in enumerate(
        steps,
        start=1,
    ):
        run_step(
            number,
            name,
            script,
        )

    print()
    print("-------------------------")
    print("Pipeline complete")
    print("-------------------------")
    print(
        "Open "
        "notebooks/result_analysis.ipynb "
        "to reproduce the analysis "
        "and figures."
    )


# -------------------------
# Arguments
# -------------------------

def parse_arguments():
    parser = argparse.ArgumentParser(
        description=(
            "Run or validate the "
            "Seeing Without Seeing pipeline."
        )
    )

    parser.add_argument(
        "--check",
        action="store_true",
        help=(
            "Validate the existing workflow "
            "without training or inference."
        ),
    )

    return parser.parse_args()


def main():
    arguments = parse_arguments()

    if arguments.check:
        check_workflow()
    else:
        run_pipeline()


if __name__ == "__main__":
    main()