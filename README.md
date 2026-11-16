# RING

Implementation of **Software Vulnerability Classification via Risk Weighting and Hierarchy-Based Grouping**.

## 1. Repository structure

```text
RING/
├── README.md
├── scripts/
│   ├── preprocess_datasets.py       # Dataset preprocessing
│   ├── build_sllrr_sum_weights.py   # SLLRR score construction
│   ├── train_RING.py                # Training and testing RING
│   └── data/                        # Generated dataset partitions
│       ├── bigvul/
│       │   └── sllrr_sum/
│       └── megavul/
│           ├── c_cpp/
│           │   └── sllrr_sum/
│           └── java/
│               └── sllrr_sum/
├── dataset/
│   ├── bigvul/
│   │   └── MSR_data_cleaned.json
│   └── megavul/
│       ├── c_cpp/
│       │   └── megavul.json
│       └── java/
│           └── megavul.json
├── cwe_1000/
│   └── 1000.csv                    # CWE hierarchy
├── models/
│   └── unixcoder-base-nine/
├── save_models/
└── outputs/                        # Training checkpoints and test results
```

Each `sllrr_sum/` directory contains the following files for `fold1` through `fold5`:

```text
sllrr_sum/
└── foldN/
    ├── train.jsonl                 # Training data with line-level scores
    ├── val.jsonl                   # Validation data with line-level scores
    ├── test.jsonl                  # Test data with line-level scores
    └── token_scores.json           # Token-level SLLRR scores from training data
```

## 2. Environment
Use Python with PyTorch, Transformers, NumPy, scikit-learn, and tqdm. The recommended configuration is Ubuntu 22.04, Python 3.12, PyTorch 2.8.0, and CUDA 12.8, with an NVIDIA GeForce RTX 4090 GPU (24 GB).

Install a PyTorch build appropriate for your hardware using the official PyTorch installation instructions, then install the remaining dependencies:

```bash
python -m pip install transformers numpy scikit-learn tqdm
```

## 3. Datasets and resources

Download the datasets from their official repositories:

- **BigVul:** https://github.com/ZeoVan/MSR_20_Code_vulnerability_CSV_Dataset
- **MegaVul (C/C++ and Java):** https://github.com/Icyrockton/MegaVul

Place the input data files at the following paths:

```text
dataset/bigvul/MSR_data_cleaned.json
dataset/megavul/c_cpp/megavul.json
dataset/megavul/java/megavul.json
```

Download the [CWE-1000 CSV archive](https://cwe.mitre.org/data/csv/1000.csv.zip) from the official [CWE-1000 view](https://cwe.mitre.org/data/definitions/1000.html), extract it, and place `1000.csv` in `cwe_1000/`.

Place the pretrained UniXcoder model and tokenizer files in `models/unixcoder-base-nine/`.

## 4. Data preprocessing and SLLRR score construction

Run the following commands from the repository root.

**Data preprocessing.** Filter the datasets, extract patch-modified line labels, and create five-fold training, validation, and test partitions:

```bash
python scripts/preprocess_datasets.py --dataset all
```

The processed partitions are saved in:

```text
scripts/data/bigvul/
scripts/data/megavul/c_cpp/
scripts/data/megavul/java/
```

**SLLRR score construction.** Estimate token-level SLLRR scores from each training fold and aggregate them into line-level scores for its training, validation, and test partitions:

```bash
python scripts/build_sllrr_sum_weights.py --dataset all
```

The weighted partitions are saved in:

```text
scripts/data/bigvul/sllrr_sum/
scripts/data/megavul/c_cpp/sllrr_sum/
scripts/data/megavul/java/sllrr_sum/
```

Each directory contains `fold1` through `fold5`, with `train.jsonl`, `val.jsonl`, and `test.jsonl` in each fold for subsequent testing and training.

## 5. Train and test RING

Run the following commands from the repository root after completing data preparation.

### Train

Train RING across five folds:

```bash
# BigVul
python scripts/train_RING.py --dataset bigvul --do_train --epoch 30 --output_dir ../outputs/BigVul --cwe_csv_path ../cwe_1000/1000.csv

# MegaVul-C/C++
python scripts/train_RING.py --dataset megavul --language c_cpp --do_train --epoch 30 --output_dir ../outputs/MegaVul-C_CPP --cwe_csv_path ../cwe_1000/1000.csv

# MegaVul-Java
python scripts/train_RING.py --dataset megavul --language java --do_train --epoch 30 --output_dir ../outputs/MegaVul-Java --cwe_csv_path ../cwe_1000/1000.csv
```

The best model selected by validation Weighted-F1 is saved for each fold at `outputs/<dataset>/foldN/checkpoint-best-weighted-f1/pytorch_model.bin`.

### Test

Evaluate the models saved during training using the same output directories:

```bash
# BigVul
python scripts/train_RING.py --dataset bigvul --do_test --output_dir ../outputs/BigVul --cwe_csv_path ../cwe_1000/1000.csv

# MegaVul-C/C++
python scripts/train_RING.py --dataset megavul --language c_cpp --do_test --output_dir ../outputs/MegaVul-C_CPP --cwe_csv_path ../cwe_1000/1000.csv

# MegaVul-Java
python scripts/train_RING.py --dataset megavul --language java --do_test --output_dir ../outputs/MegaVul-Java --cwe_csv_path ../cwe_1000/1000.csv
```

Results are saved in the selected output directory as `foldN/test_results.json` and `cross_fold_test_summary.json`.

## 6. Baselines

| Method | GitHub repository                                             |
| --- |---------------------------------------------------------------|
| VulExplainer | [VulExplainer](https://github.com/awsm-research/VulExplainer) |
| AIBugHunter | [AIBugHunter](https://github.com/awsm-research/AIBugHunter)   |
| LOSVER | [LOSVER](https://github.com/waroad/losver)                    |
| VulATMHD | [VulATMHD](https://github.com/wxyzjp123/VulATMHD)             |
