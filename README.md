
# DCB-CDR: Dual Diffusion with Coarse-to-Fine Guidance and Bias-aware Integration for Cross-Domain Recommendation

Implementation of DCB-CDR for cross-domain recommendation.

Authors: Seokhwi Choi, Dahyun Jeong, Naeun Park, and Heasoo Hwang (University of Seoul).

## Requirements

- Use Python 3.10 for preprocessing. The current split code passes a set to `random.sample`, which requires a sequence in Python 3.11 and later.
- PyTorch 2.5.1 with CUDA 12.1 and a compatible GPU/driver.
- Install dependencies from the supplied environment version list:

```bash
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
```

The dependency list reflects the original environment; installation and training have not been independently tested with this package.
- Amazon 5-core review datasets: `Books`, `Movies_and_TV`, and `CDs_and_Vinyl`

## Data Preparation

The repository includes preprocessing and user-splitting code. It does not include raw reviews or the processed experiment splits.

### Using an existing local archive

If you have obtained the prepared archive `DCB-CDR_processed_data.tar.gz`, extract it from the repository root as follows:

```bash
mkdir -p data
tar -xzf /path/to/DCB-CDR_processed_data.tar.gz -C data
```

This creates `data/ready/` with three user-split ratios, three tasks per ratio, and four CSV files per task (`train_src.csv`, `train_tgt.csv`, `train_meta.csv`, `test.csv`).

### Preparing data from the original datasets

Create the following directories:

```bash
mkdir -p data/raw data/mid data/ready
```

Download the Amazon 5-core review datasets from the [original dataset page](https://jmcauley.ucsd.edu/data/amazon/links.html) and place the following files in `data/raw/`:

- `reviews_Books_5.json.gz`
- `reviews_Movies_and_TV_5.json.gz`
- `reviews_CDs_and_Vinyl_5.json.gz`

The default data root in `config.json` is `"./data/"`. Run commands from the repository root.

Run preprocessing:

```bash
PYTHONHASHSEED=1 python entry.py --root ./ --process_data_mid 1
PYTHONHASHSEED=1 python entry.py --root ./ --process_data_ready 1
```

The preprocessing implementation uses a fixed split seed (2020) but maps identifiers using sets. Regenerated user IDs and splits can vary with the Python environment and hash seed. If you already have the original splits, keep them separate from regenerated files to avoid overwriting them.

## Task Definitions

| Task | Source Domain | Target Domain |
|---|---|---|
| 1 | Movies and TV | CDs and Vinyl |
| 2 | Books | Movies and TV |
| 3 | Books | CDs and Vinyl |

## Running DCB-CDR

The following example runs Task 3 with 20% training users and 80% testing users.

### Step 1. MF Pretraining

```bash
mkdir -p checkpoints

python -u entry.py --root ./ --exp_part None_CDR --base_model MF \
  --experiment mf_task3 --save_path ./checkpoints/pretrain \
  --gpu 0 --task 3 --ratio '[0.2, 0.8]' --epoch 10 --seed 1
```

The pretrained MF checkpoint is saved to `checkpoints/`.

### Step 2. DCB-CDR Training and Evaluation

```bash
python -u entry.py --root ./ --exp_part dcb_CDR --base_model MF \
  --experiment dcb_task3 --save_path ./checkpoints/pretrain \
  --gpu 0 --task 3 --ratio '[0.2, 0.8]' --epoch 10 --seed 1 \
  --diff_lr 0.01 --mapping_lambda 0.01 --uniformity_loss 0.1 \
  --recon_loss 0.01 --pretrain_epochs 50
```

To run other tasks or training ratios, modify `--task` and `--ratio` consistently in both steps. The supported ratios are `[0.2, 0.8]`, `[0.5, 0.5]`, and `[0.8, 0.2]`. The default residual quantization configuration is four levels and 12 entries per codebook (`--codebook_num 4 --codebook_size 12`). The commands above are the example from the original repository, not a verified reproduction of every reported experiment.

## Outputs

- `results/`: Evaluation results
- `logs/`: Training and evaluation logs
- `checkpoints/`: MF pretrained checkpoints
- `data/rqvae_ckpt2/`: Cached RQ-VAE checkpoints
- `data/stylecache/`: Cached user and item rating statistics

Cached RQ-VAE checkpoints and rating statistics are automatically reused when available. If the pretrained MF embeddings or experimental settings change, regenerate the corresponding caches.
