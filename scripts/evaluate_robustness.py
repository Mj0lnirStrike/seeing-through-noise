# This script runs the complete robustness experiment.
#
# In short:
# 1. Load the clean test images and trained model checkpoints.
# 2. Build every degradation + severity condition from the config files.
# 3. Apply each degradation to the images in memory.
# 4. Send the same degraded images through every selected model.
# 5. Save one Parquet prediction file for every model/condition pair.
# 6. Calculate summary metrics after all prediction files are complete.
#
# The degraded images are not saved permanently here. They only exist long
# enough to be passed through the models.

from pathlib import Path
import argparse
import csv
import hashlib
import inspect
import json
import math
import platform
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torchvision
from PIL import Image
from sklearn.metrics import f1_score
from torchvision import models as vision_models
# -------------------------
# Paths
# -------------------------

project_path = Path(__file__).resolve().parents[1]
source_folder = project_path / 'src'
if str(source_folder) not in sys.path:
    sys.path.insert(0, str(source_folder))
from seeing_through_noise import image_degradations
config_path = project_path / 'configs' / 'degradation_evaluation.json'
supported_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff', '.webp'}

# -------------------------
# Optional command line controls
# -------------------------

# These options are mainly useful for small tests or rerunning only part
# of the experiment. Running the script with no options runs the full setup.

def parse_arguments():
    parser = argparse.ArgumentParser(
        description="Evaluate CIFAR-10 models against streamed degradations."
    )
    parser.add_argument(
        "--limit-per-class",
        type=int,
        default=None,
        help="Evaluate only the first N images from each class.",
    )
    parser.add_argument(
        "--degradation",
        action="append",
        default=None,
        help="Evaluate one degradation. May be provided more than once.",
    )
    parser.add_argument(
        "--severity",
        action="append",
        default=None,
        help="Evaluate one severity group. May be provided more than once.",
    )
    parser.add_argument(
        "--model",
        action="append",
        default=None,
        help="Evaluate one model. May be provided more than once.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace completed prediction partitions.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate inputs and show the planned experiment without running inference.",
    )
    return parser.parse_args()

# -------------------------
# Small file helpers
# -------------------------

def load_json(path):
    if not path.exists():
        raise FileNotFoundError(f'JSON file was not found: {path}')
    with open(path, 'r', encoding='utf-8') as file:
        return json.load(file)

def resolve_project_path(configured_path):
    path = Path(configured_path)
    if path.is_absolute():
        raise ValueError(f'Configuration paths must be project-relative: {configured_path}')
    return (project_path / path).resolve()

def project_relative(path):
    return str(path.resolve().relative_to(project_path.resolve()))

def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as file:
        while True:
            block = file.read(1024 * 1024)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()

# -------------------------
# Reproducible IDs and seeds
# -------------------------

# A short hash gives every source image a stable sample ID without depending
# on the order in which files happen to be read.

def stable_identifier(text, length=16):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()[:length]

# Random degradations must be repeatable. The same source image and
# degradation therefore receive the same seed every time the experiment runs.
# This also means all models see exactly the same random corruption.

def stable_seed(namespace, source_relative_path, degradation_name):
    text = f'{namespace}|{source_relative_path}|{degradation_name}'
    digest = hashlib.sha256(text.encode('utf-8')).hexdigest()
    return int(digest[:8], 16)

def get_git_commit():
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=project_path,
            check=True,
            capture_output=True,
            text=True,
        )
        return result.stdout.strip()
    except (FileNotFoundError, subprocess.CalledProcessError):
        return None

def make_run_timestamp():
    return datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')

# -------------------------
# Test images
# -------------------------

def find_class_images(input_folder):
    if not input_folder.exists():
        raise FileNotFoundError(f'Test dataset was not found:\n{input_folder}')
    class_folders = sorted(
        (
            path
            for path in input_folder.iterdir()
            if path.is_dir()
        ),
        key=lambda path: path.name.lower(),
    )
    if not class_folders:
        raise RuntimeError(f'No class folders were found in: {input_folder}')
    class_images = {}
    for class_folder in class_folders:
        images = sorted(
            (
                path
                for path in class_folder.iterdir()
                if (
                    path.is_file()
                    and path.suffix.lower() in supported_extensions
                )
            ),
            key=lambda path: path.name.lower(),
        )
        if not images:
            raise RuntimeError(f'No images were found for class: {class_folder.name}')
        class_images[class_folder.name] = images
    return class_images

def apply_limit(class_images, limit_per_class):
    if limit_per_class is None:
        return class_images
    if limit_per_class < 1:
        raise ValueError('--limit-per-class must be at least 1.')
    return {class_name: images[:limit_per_class] for class_name, images in class_images.items()}

def build_sample_records(class_images):
    class_names = sorted(class_images)
    class_to_index = {class_name: index for index, class_name in enumerate(class_names)}
    records = []
    for class_name in class_names:
        for source_path in class_images[class_name]:
            relative_path = project_relative(source_path)
            with Image.open(source_path) as image:
                width, height = image.size
            records.append({
                "sample_id": stable_identifier(relative_path),
                "source_path": relative_path,
                "source_sha256": sha256_file(source_path),
                "true_class_index": class_to_index[class_name],
                "true_class_name": class_name,
                "original_width": width,
                "original_height": height,
            })
    return (records, class_names)

# -------------------------
# Degradation severity
# -------------------------

# Severity groups store a representative fraction between the configured
# start and end points. These helpers turn that fraction into the actual
# parameters passed to each degradation function.

def interpolate_number(start, end, progress, method):
    if method == 'fixed':
        return start
    if method == 'logarithmic':
        if start <= 0 or end <= 0:
            raise ValueError('Logarithmic interpolation requires positive values.')
        value = math.exp(math.log(start) + progress * (math.log(end) - math.log(start)))
    else:
        value = start + progress * (end - start)
    if (
        isinstance(start, int)
        and not isinstance(start, bool)
        and isinstance(end, int)
        and not isinstance(end, bool)
    ):
        return int(round(value))
    return value

def interpolate_value(start, end, progress, method):
    if method == 'fixed' or start is None:
        return start
    if isinstance(start, list) and isinstance(end, list):
        return [
            interpolate_value(
                start_item,
                end_item,
                progress,
                method,
            )
            for start_item, end_item in zip(start, end)
        ]
    if isinstance(start, (int, float)) and isinstance(end, (int, float)):
        return interpolate_number(start, end, progress, method)
    return start

def parameters_at_fraction(degradation_settings, fraction):
    destruction = degradation_settings['destruction_gif']
    start_parameters = destruction['start_parameters']
    end_parameters = destruction['end_parameters']
    interpolation = destruction['interpolation']
    parameters = {}

    for parameter_name, start_value in start_parameters.items():
        parameters[parameter_name] = interpolate_value(
            start_value,
            end_parameters[parameter_name],
            fraction,
            interpolation.get(parameter_name, "linear"),
        )

    return parameters

# Before the experiment starts, make sure the parameter names in the JSON
# actually match the Python degradation function. This catches configuration
# mistakes before a long evaluation begins.

def validate_degradation(name, settings):
    if not hasattr(image_degradations, name):
        raise ValueError(f"No function named '{name}' exists.")
    function = getattr(image_degradations, name)
    function_parameters = set(inspect.signature(function).parameters)
    function_parameters.discard('img')
    function_parameters.discard('seed')
    destruction = settings['destruction_gif']
    start_parameters = set(destruction['start_parameters'])
    end_parameters = set(destruction['end_parameters'])
    interpolation = set(destruction['interpolation'])
    if start_parameters != end_parameters:
        raise ValueError(f'{name}: start and end parameters do not match.')
    if start_parameters != interpolation:
        raise ValueError(f'{name}: every parameter needs an interpolation rule.')
    unknown = start_parameters - function_parameters
    if unknown:
        raise ValueError(f'{name}: unknown parameters: {sorted(unknown)}')

def select_names(available_names, configured_selection, command_line_selection, category_name):
    if command_line_selection:
        selected = command_line_selection
    elif configured_selection == 'all':
        selected = list(available_names)
    elif isinstance(configured_selection, list):
        selected = configured_selection
    else:
        raise ValueError(f"{category_name} selection must be 'all' or a list.")
    if len(selected) != len(set(selected)):
        raise ValueError(f'Duplicate {category_name} selections.')
    missing = [name for name in selected if name not in available_names]
    if missing:
        raise ValueError(f'Unknown {category_name}: {missing}')
    return selected

# Build the clean baseline plus every selected degradation/severity pair.
# Each resulting condition contains the exact parameters that will be used.

def build_conditions(parameter_config, evaluation_config, arguments):
    condition_settings = evaluation_config['conditions']
    all_degradations = {
        name: settings
        for name, settings in parameter_config["degradations"].items()
        if settings.get("enabled", True)
    }
    selected_degradation_names = select_names(
        all_degradations.keys(),
        condition_settings.get("enabled_degradations", "all"),
        arguments.degradation,
        "degradation",
    )
    severity_groups = condition_settings['severity_groups']
    severity_by_name = {group['name']: group for group in severity_groups}
    selected_severity_names = select_names(
        severity_by_name.keys(),
        "all",
        arguments.severity,
        "severity group",
    )
    conditions = []
    if condition_settings.get('include_clean_baseline', True):
        conditions.append({
            "condition_id": "clean",
            "degradation": "clean",
            "severity_group": "clean",
            "severity_fraction": 0.0,
            "parameters": {},
            "settings": None,
        })
    for degradation_name in selected_degradation_names:
        settings = all_degradations[degradation_name]
        validate_degradation(degradation_name, settings)
        for severity_name in selected_severity_names:
            group = severity_by_name[severity_name]
            fraction = group['representative_fraction']
            parameters = parameters_at_fraction(settings, fraction)
            conditions.append({
                "condition_id": f"{degradation_name}__{severity_name}",
                "degradation": degradation_name,
                "severity_group": severity_name,
                "severity_fraction": fraction,
                "parameters": parameters,
                "settings": settings,
            })
    return conditions

# -------------------------
# Models
# -------------------------

# The architecture is rebuilt without pretrained weights here because the
# fine-tuned weights are loaded immediately afterwards from our checkpoints.

def create_model(architecture, number_of_classes):
    if architecture == 'resnet18':
        model = vision_models.resnet18(weights=None)
        model.fc = nn.Linear(model.fc.in_features, number_of_classes)
    elif architecture == 'mobilenet_v3_large':
        model = vision_models.mobilenet_v3_large(weights=None)
        model.classifier[3] = nn.Linear(model.classifier[3].in_features, number_of_classes)
    elif architecture == 'efficientnet_b0':
        model = vision_models.efficientnet_b0(weights=None)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, number_of_classes)
    else:
        raise ValueError(f'Unsupported architecture: {architecture}')
    return model

def select_model_configs(evaluation_config, arguments):
    enabled_models = {
        model["model_id"]: model
        for model in evaluation_config["models"]
        if model.get("enabled", True)
    }
    selected_ids = select_names(enabled_models.keys(), 'all', arguments.model, 'model')
    return {model_id: enabled_models[model_id] for model_id in selected_ids}

def load_models(model_configs, class_names, device):
    loaded_models = {}
    model_metadata = {}
    for model_id, model_config in model_configs.items():
        checkpoint_path = resolve_project_path(model_config['checkpoint'])
        if not checkpoint_path.exists():
            raise FileNotFoundError(f'Checkpoint was not found: {checkpoint_path}')
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
        if 'model_state_dict' not in checkpoint:
            raise ValueError(f'{model_id} checkpoint does not contain model_state_dict.')
        saved_model_name = checkpoint.get('model_name')
        if saved_model_name and saved_model_name != model_config['architecture']:
            raise ValueError(
                f"{model_id} checkpoint architecture does not "
                "match its configuration."
            )
        saved_classes = checkpoint.get('class_names')
        if saved_classes and list(saved_classes) != list(class_names):
            raise ValueError(f'{model_id} checkpoint classes do not match the dataset.')
        model = create_model(model_config['architecture'], len(class_names))
        model.load_state_dict(checkpoint['model_state_dict'])
        model = model.to(device)
        model.eval()
        loaded_models[model_id] = model
        model_metadata[model_id] = {
            "model_id": model_id,
            "architecture": model_config["architecture"],
            "checkpoint": project_relative(checkpoint_path),
            "checkpoint_sha256": sha256_file(checkpoint_path),
            "best_epoch": checkpoint.get("best_epoch"),
            "best_validation_accuracy": checkpoint.get(
                "best_validation_accuracy"
            ),
        }
        print(f'Loaded model: {model_id}')
    return (loaded_models, model_metadata)

# -------------------------
# Image preparation
# -------------------------

def select_device(configured_device):
    if configured_device == 'auto':
        return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if configured_device == 'cuda' and (not torch.cuda.is_available()):
        raise RuntimeError('CUDA was requested but is unavailable.')
    return torch.device(configured_device)

def get_resize_filter(name):
    filters = {
        "nearest": Image.Resampling.NEAREST,
        "box": Image.Resampling.BOX,
        "bilinear": Image.Resampling.BILINEAR,
        "bicubic": Image.Resampling.BICUBIC,
        "lanczos": Image.Resampling.LANCZOS,
    }
    if name not in filters:
        raise ValueError(f'Unknown resize filter: {name}')
    return filters[name]

def prepare_source_image(source_path, image_size, resize_filter):
    with Image.open(source_path) as image:
        return image.convert('RGB').resize(image_size, resize_filter)

def image_to_normalized_tensor(image, normalization_mean, normalization_std):
    array = np.asarray(image, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(array).permute(2, 0, 1)
    mean = torch.tensor(normalization_mean, dtype=torch.float32).view(3, 1, 1)
    standard_deviation = torch.tensor(normalization_std, dtype=torch.float32).view(3, 1, 1)
    return (tensor - mean) / standard_deviation

# This is where the degradation is actually applied.
# The function name comes from the configuration and is looked up inside
# image_degradations.py.

def apply_condition(source_image, source_relative_path, condition, seed_namespace):
    if condition['degradation'] == 'clean':
        return (source_image.copy(), None)
    degradation_name = condition['degradation']
    function = getattr(image_degradations, degradation_name)
    parameters = dict(condition['parameters'])
    internal_seed = stable_seed(seed_namespace, source_relative_path, degradation_name)
    if 'seed' in inspect.signature(function).parameters:
        parameters['seed'] = internal_seed
    else:
        internal_seed = None
    degraded_image = function(source_image, **parameters).convert('RGB')
    return (degraded_image, internal_seed)

# -------------------------
# Prediction records
# -------------------------

def chunk_records(records, batch_size):
    for start_index in range(0, len(records), batch_size):
        yield records[start_index:start_index + batch_size]

# Turn raw model logits into the per-image information used later in the
# analysis: prediction, confidence, margin, entropy, top-k classes and timing.

def calculate_prediction_rows(
    logits,
    sample_batch,
    condition,
    model_id,
    inference_time_ms,
    internal_seeds,
    save_top_k,
):
    probabilities = torch.softmax(logits, dim=1)
    top_count = min(save_top_k, probabilities.shape[1])
    top_probabilities, top_indices = probabilities.topk(top_count, dim=1)
    entropy = -(probabilities * torch.log(probabilities.clamp_min(1e-12))).sum(dim=1)
    if probabilities.shape[1] >= 2:
        sorted_probabilities, _ = probabilities.sort(dim=1, descending=True)
        margins = sorted_probabilities[:, 0] - sorted_probabilities[:, 1]
    else:
        margins = probabilities[:, 0]
    predicted_indices = probabilities.argmax(dim=1)
    per_sample_time = inference_time_ms / max(len(sample_batch), 1)
    rows = []
    for index, sample in enumerate(sample_batch):
        true_index = sample['true_class_index']
        predicted_index = int(predicted_indices[index].item())
        rows.append({
            "sample_id": sample["sample_id"],
            "condition_id": condition["condition_id"],
            "model_id": model_id,
            "true_class_index": true_index,
            "true_class_name": sample["true_class_name"],
            "predicted_class_index": predicted_index,
            "predicted_class_name": sample["class_names"][predicted_index],
            "correct": predicted_index == true_index,
            "confidence": float(
                top_probabilities[index, 0].item()
            ),
            "prediction_margin": float(
                margins[index].item()
            ),
            "prediction_entropy": float(
                entropy[index].item()
            ),
            "top_indices": [
                int(value)
                for value in top_indices[index].cpu().tolist()
            ],
            "top_confidences": [
                float(value)
                for value in top_probabilities[index].cpu().tolist()
            ],
            "logits": [
                float(value)
                for value in logits[index].cpu().tolist()
            ],
            "internal_seed": internal_seeds[index],
            "inference_time_ms": per_sample_time,
        })
    return rows

# -------------------------
# Saving prediction files
# -------------------------

# Every model + condition is saved separately. This makes the evaluation
# resumable and avoids losing the entire run if it stops partway through.

def prediction_partition_path(run_folder, condition, model_id):
    return (
        run_folder
        / "predictions"
        / condition["degradation"]
        / condition["severity_group"]
        / f"{model_id}.parquet"
    )

# Write to a temporary file first, confirm the row count, then replace the
# final file. A partially written Parquet file should never look complete.

def write_parquet_atomically(dataframe, output_path, compression):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.parent / (output_path.stem + '.tmp.parquet')
    if temporary_path.exists():
        temporary_path.unlink()
    dataframe.to_parquet(temporary_path, index=False, compression=compression, engine='pyarrow')
    dataframe_check = pd.read_parquet(temporary_path, columns=['sample_id'])
    if len(dataframe_check) != len(dataframe):
        temporary_path.unlink(missing_ok=True)
        raise RuntimeError(f'Parquet validation failed for: {output_path}')
    temporary_path.replace(output_path)

def expected_partition_is_complete(path, expected_rows):
    if not path.exists():
        return False
    try:
        dataframe = pd.read_parquet(path, columns=['sample_id'])
        return len(dataframe) == expected_rows
    except Exception:
        return False

# -------------------------
# Summary metrics
# -------------------------

# Expected calibration error compares average confidence with actual accuracy
# inside confidence bins. Smaller values mean confidence better matches reality.

def expected_calibration_error(
    true_indices,
    predicted_indices,
    confidences,
    bin_count=15,
):
    boundaries = np.linspace(0.0, 1.0, bin_count + 1)
    correct = predicted_indices == true_indices
    result = 0.0
    for index in range(bin_count):
        lower = boundaries[index]
        upper = boundaries[index + 1]
        if index == 0:
            mask = (confidences >= lower) & (confidences <= upper)
        else:
            mask = (confidences > lower) & (confidences <= upper)
        if not np.any(mask):
            continue
        bin_accuracy = correct[mask].mean()
        bin_confidence = confidences[mask].mean()
        result += mask.mean() * abs(bin_accuracy - bin_confidence)
    return float(result)

# Calculate the summary statistics for one saved model/condition partition.
# The detailed per-image predictions remain in Parquet; this creates the
# smaller condition-level table used for quick inspection.

def calculate_partition_metrics(dataframe, condition, model_id):
    true_indices = dataframe['true_class_index'].to_numpy(dtype=np.int64)
    predicted_indices = dataframe['predicted_class_index'].to_numpy(dtype=np.int64)
    confidences = dataframe['confidence'].to_numpy(dtype=np.float64)
    logits = np.asarray(dataframe['logits'].tolist(), dtype=np.float64)
    shifted_logits = logits - logits.max(axis=1, keepdims=True)
    exponentials = np.exp(shifted_logits)
    probabilities = exponentials / exponentials.sum(axis=1, keepdims=True)
    sample_indices = np.arange(len(true_indices))
    true_probabilities = probabilities[sample_indices, true_indices]
    one_hot = np.zeros_like(probabilities)
    one_hot[sample_indices, true_indices] = 1.0
    top_three = np.argsort(probabilities, axis=1)[:, -3:]
    top_three_correct = np.any(top_three == true_indices[:, None], axis=1)
    return {
        "condition_id": condition["condition_id"],
        "degradation": condition["degradation"],
        "severity_group": condition["severity_group"],
        "severity_fraction": condition["severity_fraction"],
        "model_id": model_id,
        "sample_count": len(dataframe),
        "accuracy": float(
            (predicted_indices == true_indices).mean()
        ),
        "macro_f1": float(
            f1_score(
                true_indices,
                predicted_indices,
                average="macro",
                zero_division=0,
            )
        ),
        "top_3_accuracy": float(
            top_three_correct.mean()
        ),
        "mean_confidence": float(
            confidences.mean()
        ),
        "mean_entropy": float(
            dataframe["prediction_entropy"].mean()
        ),
        "mean_margin": float(
            dataframe["prediction_margin"].mean()
        ),
        "negative_log_likelihood": float(
            -np.log(
                true_probabilities.clip(1e-12, 1.0)
            ).mean()
        ),
        "brier_score": float(
            np.mean(
                np.sum(
                    (probabilities - one_hot) ** 2,
                    axis=1,
                )
            )
        ),
        "expected_calibration_error": expected_calibration_error(
            true_indices,
            predicted_indices,
            confidences,
        ),
        "mean_inference_time_ms": float(
            dataframe["inference_time_ms"].mean()
        ),
    }

def save_condition_metrics(run_folder, conditions, model_ids):
    metric_rows = []
    for condition in conditions:
        for model_id in model_ids:
            partition_path = prediction_partition_path(run_folder, condition, model_id)
            if not partition_path.exists():
                continue
            dataframe = pd.read_parquet(partition_path)
            metric_rows.append(calculate_partition_metrics(dataframe, condition, model_id))
    clean_accuracy = {
        row["model_id"]: row["accuracy"]
        for row in metric_rows
        if row["condition_id"] == "clean"
    }
    for row in metric_rows:
        baseline = clean_accuracy.get(row['model_id'])
        row['clean_accuracy'] = baseline
        if baseline is None:
            row["accuracy_drop_from_clean"] = None
        else:
            row["accuracy_drop_from_clean"] = (
                baseline - row["accuracy"]
            )
    metrics_path = run_folder / 'metrics' / 'condition_metrics.csv'
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(metric_rows).to_csv(metrics_path, index=False, encoding='utf-8')
    return metrics_path

# -------------------------
# Main evaluation
# -------------------------

def main():
    # Load both configuration files first. The evaluation config controls
    # models, preprocessing and severity groups. The parameter config contains
    # the start/end values for the individual degradations.
    arguments = parse_arguments()

    evaluation_config = load_json(config_path)
    experiment = evaluation_config['experiment']
    preprocessing = evaluation_config['preprocessing']
    execution = evaluation_config['execution']
    prediction_settings = evaluation_config['predictions']
    parameter_config_path = resolve_project_path(
        experiment["parameter_configuration"]
    )

    parameter_config = load_json(
        parameter_config_path
    )

    input_folder = resolve_project_path(
        experiment["input_directory"]
    )

    output_root = resolve_project_path(
        experiment["output_directory"]
    )
    configured_limit = execution.get('limit_per_class')
    if arguments.limit_per_class is not None:
        limit_per_class = arguments.limit_per_class
    else:
        limit_per_class = configured_limit
    # Find the held-out images. A limit can be used for quick test runs
    # without changing the normal full experiment.
    class_images = find_class_images(input_folder)
    class_images = apply_limit(
        class_images,
        limit_per_class,
    )

    sample_records, class_names = build_sample_records(
        class_images
    )
    for sample in sample_records:
        sample["class_names"] = class_names

    # Create the clean condition and every selected degradation/severity pair,
    # then decide which trained models will be evaluated.
    conditions = build_conditions(
        parameter_config,
        evaluation_config,
        arguments,
    )

    model_configs = select_model_configs(
        evaluation_config,
        arguments,
    )
    sample_count = len(sample_records)

    expected_prediction_rows = (
        sample_count
        * len(conditions)
        * len(model_configs)
    )

    if limit_per_class is None:
        run_name = "full"
    else:
        run_name = f"limit_{limit_per_class}"

    run_folder = (
        output_root
        / "runs"
        / run_name
    )
    print("Samples:", sample_count)
    print("Conditions:", len(conditions))
    print("Models:", len(model_configs))
    print(
        "Expected prediction rows:",
        expected_prediction_rows,
    )
    print("Run folder:", run_folder)
    if arguments.dry_run:
        print("Dry run complete. No inference was run.")
        return

    run_folder.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Keep a copy of the exact configuration files beside the results so the
    # run can always be traced back to the settings that produced it.
    snapshot_folder = (
        run_folder
        / "configuration"
    )
    snapshot_folder.mkdir(parents=True, exist_ok=True)
    shutil.copy2(config_path, snapshot_folder / config_path.name)
    shutil.copy2(parameter_config_path, snapshot_folder / parameter_config_path.name)
    # Save the source-image records once. The temporary class_names field is
    # only needed while creating prediction rows, so it is not stored here.
    samples_for_storage = []

    for sample in sample_records:
        stored_sample = dict(sample)
        stored_sample.pop('class_names')
        samples_for_storage.append(stored_sample)
    pd.DataFrame(samples_for_storage).to_parquet(
        run_folder / "samples.parquet",
        index=False,
        compression=prediction_settings.get(
            "compression",
            "zstd",
        ),
    )
    # Save the exact parameter values for each condition. This becomes the
    # lookup table that connects condition IDs with degradation settings.
    condition_rows = []

    for condition in conditions:
        condition_rows.append({
            "condition_id": condition["condition_id"],
            "degradation": condition["degradation"],
            "severity_group": condition["severity_group"],
            "severity_fraction": condition["severity_fraction"],
            "parameters_json": json.dumps(
                condition["parameters"],
                sort_keys=True,
            ),
        })
    pd.DataFrame(condition_rows).to_parquet(
        run_folder / "conditions.parquet",
        index=False,
        compression=prediction_settings.get(
            "compression",
            "zstd",
        ),
    )
    device = select_device(
        execution.get(
            "device",
            "auto",
        )
    )

    print("Device:", device)

    # Load the fine-tuned checkpoints once and reuse them for every condition.
    loaded_models, model_metadata = load_models(
        model_configs,
        class_names,
        device,
    )
    metadata = {
        "run_name": run_name,
        "started_at_utc": make_run_timestamp(),
        "git_commit": get_git_commit(),
        "configuration_version": experiment["configuration_version"],
        "parameter_configuration_version": (
            parameter_config["configuration"]["configuration_version"]
        ),
        "evaluation_config_sha256": sha256_file(config_path),
        "parameter_config_sha256": sha256_file(parameter_config_path),
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "torchvision_version": torchvision.__version__,
        "pandas_version": pd.__version__,
        "device": str(device),
        "gpu": (
            torch.cuda.get_device_name(0)
            if torch.cuda.is_available()
            else None
        ),
        "sample_count": sample_count,
        "condition_count": len(conditions),
        "model_count": len(model_configs),
        "expected_prediction_rows": expected_prediction_rows,
        "limit_per_class": limit_per_class,
        "class_names": class_names,
        "preprocessing": preprocessing,
        "models": model_metadata,
    }
    metadata_path = (
        run_folder
        / "run_metadata.json"
    )

    with open(
        metadata_path,
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            metadata,
            file,
            indent=4,
        )

    # Errors are written immediately so a failed long run still leaves a clear
    # record of the image and condition that caused the problem.
    error_path = (
        run_folder
        / "errors.csv"
    )
    error_file = open(
        error_path,
        "w",
        encoding="utf-8-sig",
        newline="",
    )
    error_writer = csv.DictWriter(
        error_file,
        fieldnames=[
            "condition_id",
            "sample_id",
            "source_path",
            "error_type",
            "error",
        ],
    )
    error_writer.writeheader()
    # These preprocessing values match the clean evaluation transform used
    # when the models were trained.
    image_width = int(
        preprocessing["image_size"][0]
    )

    image_height = int(
        preprocessing["image_size"][1]
    )

    image_size = (
        image_width,
        image_height,
    )

    resize_filter = get_resize_filter(
        preprocessing.get(
            "resize_filter",
            "bilinear",
        )
    )

    normalization_mean = preprocessing[
        "normalization_mean"
    ]

    normalization_std = preprocessing[
        "normalization_std"
    ]

    batch_size = int(
        execution.get(
            "batch_size",
            128,
        )
    )

    resume = execution.get(
        "resume",
        True,
    )

    compression = prediction_settings.get(
        "compression",
        "zstd",
    )

    save_top_k = int(
        prediction_settings.get(
            "save_top_k",
            3,
        )
    )

    # Do not casually change this namespace for an existing experiment.
    # It is part of the deterministic seed used by random degradations.
    seed_namespace = execution.get(
        "seed_namespace",
        "seeing_without_seeing_evaluation_v1",
    )
    completed_partitions = 0
    skipped_partitions = 0
    error_count = 0

    try:
        # Work through one condition at a time. A condition means either the
        # clean baseline or one degradation at one severity.
        for condition_number, condition in enumerate(
            conditions,
            start=1,
        ):
            print()
            print("-------------------------")
            print(
                f"Condition {condition_number}/{len(conditions)}:",
                condition["condition_id"],
            )
            print("-------------------------")

            # A completed model/condition partition can be skipped when
            # resuming. This is what makes long evaluations restartable.
            pending_model_ids = []
            for model_id in loaded_models:
                partition_path = prediction_partition_path(
                    run_folder,
                    condition,
                    model_id,
                )

                complete = expected_partition_is_complete(
                    partition_path,
                    sample_count,
                )

                if (
                    complete
                    and resume
                    and not arguments.overwrite
                ):
                    print(
                        "Skipping completed partition:",
                        model_id,
                    )
                    skipped_partitions += 1
                else:
                    pending_model_ids.append(model_id)
            if not pending_model_ids:
                continue

            rows_by_model = {
                model_id: []
                for model_id in pending_model_ids
            }

            processed_samples = 0

            # Images are degraded once per batch. That same batch tensor is
            # then sent through every pending model, keeping the comparison fair.
            for sample_batch in chunk_records(
                sample_records,
                batch_size,
            ):
                tensors = []
                internal_seeds = []
                valid_samples = []
                degradation_start = time.perf_counter()

                # Open, resize, degrade and normalize every image in the batch
                # before any model sees it.
                for sample in sample_batch:
                    source_path = (
                        project_path
                        / sample["source_path"]
                    )

                    try:
                        source_image = prepare_source_image(
                            source_path,
                            image_size,
                            resize_filter,
                        )
                        evaluated_image, internal_seed = apply_condition(
                            source_image,
                            sample["source_path"],
                            condition,
                            seed_namespace,
                        )
                        tensor = image_to_normalized_tensor(
                            evaluated_image,
                            normalization_mean,
                            normalization_std,
                        )
                        tensors.append(tensor)
                        internal_seeds.append(internal_seed)
                        valid_samples.append(sample)
                    except Exception as error:
                        error_count += 1
                        error_writer.writerow({
                            "condition_id": condition["condition_id"],
                            "sample_id": sample["sample_id"],
                            "source_path": sample["source_path"],
                            "error_type": type(error).__name__,
                            "error": str(error),
                        })
                        error_file.flush()

                        if not execution.get(
                            "continue_after_error",
                            False,
                        ):
                            raise

                if not tensors:
                    continue

                batch_tensor = torch.stack(
                    tensors
                ).to(
                    device,
                    non_blocking=True,
                )

                degradation_time_ms = (
                    time.perf_counter()
                    - degradation_start
                ) * 1000
                # Every selected architecture receives the exact same
                # degraded batch tensor.
                for model_id in pending_model_ids:
                    model = loaded_models[model_id]

                    inference_start = time.perf_counter()

                    with torch.no_grad():
                        logits = model(
                            batch_tensor
                        )

                    if device.type == "cuda":
                        torch.cuda.synchronize()

                    inference_time_ms = (
                        time.perf_counter()
                        - inference_start
                    ) * 1000

                    logits = (
                        logits
                        .detach()
                        .cpu()
                    )
                    rows = calculate_prediction_rows(
                        logits,
                        valid_samples,
                        condition,
                        model_id,
                        inference_time_ms,
                        internal_seeds,
                        save_top_k,
                    )
                    per_sample_degradation = (
                        degradation_time_ms
                        / len(valid_samples)
                    )

                    for row in rows:
                        row["degradation_time_ms"] = (
                            per_sample_degradation
                        )

                    rows_by_model[model_id].extend(
                        rows
                    )

                processed_samples += len(
                    valid_samples
                )

                print(
                    f"\rProcessed samples: "
                    f"{processed_samples}/{sample_count}",
                    end="",
                )

                del batch_tensor

            print()

            # Save one complete Parquet file for each model under the current
            # condition. Incomplete row counts are treated as a failed partition.
            for model_id in pending_model_ids:
                dataframe = pd.DataFrame(rows_by_model[model_id])
                if len(dataframe) != sample_count:
                    raise RuntimeError(
                        f"{condition['condition_id']} / {model_id} produced "
                        f"{len(dataframe)} rows instead of {sample_count}."
                    )
                partition_path = prediction_partition_path(
                    run_folder,
                    condition,
                    model_id,
                )

                write_parquet_atomically(
                    dataframe,
                    partition_path,
                    compression,
                )

                completed_partitions += 1

                print(
                    "Saved:",
                    project_relative(partition_path),
                )

    finally:
        error_file.close()

    # All detailed predictions now exist, so create the smaller condition-level
    # metric table and finish the run metadata.
    metrics_path = save_condition_metrics(
        run_folder,
        conditions,
        loaded_models.keys(),
    )
    metadata['finished_at_utc'] = make_run_timestamp()
    metadata['completed_partitions_this_run'] = completed_partitions
    metadata['skipped_partitions_this_run'] = skipped_partitions
    metadata['errors'] = error_count
    metadata['condition_metrics'] = project_relative(metrics_path)
    with open(
        metadata_path,
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            metadata,
            file,
            indent=4,
        )

    print()
    print("-------------------------")
    print("Evaluation finished")
    print("-------------------------")
    print("Completed partitions:", completed_partitions)
    print("Skipped partitions:", skipped_partitions)
    print("Errors:", error_count)
    print("Metrics:", metrics_path)
    print("Run metadata:", metadata_path)


if __name__ == "__main__":
    main()