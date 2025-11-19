# EEG-AAD Standalone Training Pipeline

This repository contains standalone scripts to download data, extract features, and train models for the EEG-AAD Challenge (Task 1 and Task 2). These scripts are designed to run on a local machine or a GPU cluster, replacing the previous Modal-based infrastructure.

## Prerequisites

- Python 3.8+
- CUDA-capable GPU (recommended)
- Sufficient disk space (~50GB for datasets and features)

## Installation

1. Clone the repository (if you haven't already).
2. Install the required dependencies:

```bash
pip install -r requirements.txt
```

## 1. Data Download

Download and extract the EEG-AAD datasets.

```bash
python download_local.py --output-dir ./data
```

This will download the datasets to `./data` and extract them.
You can skip download or extraction with `--skip-download` or `--skip-extract`.

## 2. Feature Extraction

Extract enhanced features (PSD, Wavelet, PLI, Covariance) from the preprocessed data.
This script uses multiprocessing to speed up the process.

```bash
python feature_extraction_local.py --data-dir ./data --workers 8
```

- `--workers`: Number of CPU cores to use (default: all available).
- `--subjects`: Comma-separated list of subjects (e.g., "1,2,3") or "all" (default).

## 3. Task 1 Training (Subject-Independent)

Train models for Task 1 (Subject-Independent AAD).
Supported models: `DARNet`, `STANet`, `EEGTCNTransformer`, `DBPNet`.

### Basic Training (Preprocessed Data)
```bash
python train_task1.py --model_name DARNet --data_dir ./data
```

### Enhanced Training (Using PLI/Covariance Features)
```bash
python train_task1.py --model_name STANet --use_enhanced_features --use_enhanced_model --data_dir ./data
```

### Multi-GPU Training
The script automatically detects multiple GPUs and uses `torch.nn.DataParallel`.

### Arguments
- `--model_name`: Model architecture to use.
- `--val_ids`: Validation subject IDs (default: "1,2,3,6").
- `--use_enhanced_features`: Use enhanced feature set.
- `--use_enhanced_model`: Use model variant with specific branches for enhanced features.
- `--output_dir`: Directory to save models and logs.

## 4. Task 2 Training (Cross-Session)

Train models for Task 2 (Cross-Session Domain Adaptation).

```bash
python train_task2.py --model_name DARNet --subjects all --data_dir ./data
```

### Arguments
- `--model_name`: Model architecture to use.
- `--subjects`: Subjects to train on (default: "all").
- `--use_enhanced_features`: Use enhanced features.
- `--output_dir`: Directory to save models and logs.

## Cluster Execution (SLURM Example)

To run on a SLURM cluster, create a submission script like this:

```bash
#!/bin/bash
#SBATCH --job-name=eeg_train
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G

source venv/bin/activate
python train_task1.py --model_name STANet --use_enhanced_model --data_dir ./data
```
