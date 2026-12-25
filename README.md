# BL3SS: Binaural Localization Beyond Geometric Limitations and Room Reverberation

Paper with supplementary material: [arXiv:2612.03887](https://arxiv.org/abs/2612.03887)

## Installation

```bash
conda create -n bl3ss python=3.10 -y && conda activate bl3ss
pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu130   # match your CUDA
pip install causal-conv1d==1.5.4 mamba-ssm==2.2.6.post3 --no-build-isolation
pip install -r requirements.txt
```

## Data

Set the paths in the `dataset` section of `configs/bl3ss-1src.json` (inherited by every other
config):

| key | content |
| --- | --- |
| `train_audio_dir`, `test_audio_dir` | dry-source `.wav` clips (AudioSet balanced-train / eval) |
| `brir_root` | Treble10 binaural BRIRs with `train/` and `test/` room folders (see below) |
| `index_cache_dir` | writable directory for the BRIR index cache |
| `ku100_sofa` (`bl3ss-3src.json`) | Neumann KU100 HRIRs, [HRIR_L2702.sofa](https://sofacoustics.org/data/database/thk/HRIR_L2702.sofa) |

The BRIRs are rendered by `hoa2bin/` from the 8th-order Ambisonics RIRs of
[Treble10-RIR](https://huggingface.co/datasets/treble-technologies/Treble10-RIR) (`rir_hoa8`):

```bash
# 1. build the SAF MagLS decoder (needs cmake, a C/C++ compiler and OpenBLAS with LAPACKE)
git clone https://github.com/leomccormack/Spatial_Audio_Framework hoa2bin/Spatial_Audio_Framework
git -C hoa2bin/Spatial_Audio_Framework checkout 18fd5aba46e20787b51f28f7197a68506c965c07
cmake -S hoa2bin -B hoa2bin/build -DCMAKE_BUILD_TYPE=Release
#   with conda (conda install -c conda-forge cmake openblas), add to the line above:
#   -DOPENBLAS_LIBRARY=$CONDA_PREFIX/lib/libopenblas.so -DLAPACKE_LIBRARY=$CONDA_PREFIX/lib/libopenblas.so
#   -DOPENBLAS_HEADER_PATH=$CONDA_PREFIX/include
cmake --build hoa2bin/build --target saf_magls_wrapper -j 4
# 2. set TREBLE_HOA_DIR, SOFA_FILE (HRIR_L2702.sofa), TARGET_ROOT and OPENBLAS_DIR in hoa2bin/conf.py
# 3. render (GPU 0 by default; GPU=1 ./hoa2bin/run.sh picks another GPU)
./hoa2bin/run.sh
# 4. split the 10 rooms into train (7) and test (3), then set brir_root to TARGET_ROOT
cd "$TARGET_ROOT" && mkdir -p train test
for r in Room1 Room3 Room4 Room6 Room7 Room8 Room9; do mv "$r" train/; done
for r in Room2 Room5 Room10; do mv "$r" test/; done
```

## Usage

```bash
# train, then evaluate the best checkpoint on the test split
python train.py --config configs/bl3ss-1src.json               # single source (Table 1)
python train.py --config configs/bl3ss-3src.json               # 1-3 sources (Table 2)

# evaluate only (without --ckpt: <ckpt_path>/<nickname>_best.pkl from the config)
python train.py --config configs/bl3ss-3src.json --only_eval --ckpt path/to/checkpoint.pkl
```

## Pretrained checkpoints

`checkpoints/` holds the trained BL3SS weights: the EMA weights (decay 0.9998) of the epoch with the
lowest validation loss, saved as `{'state_dict': ...}` only.

| file | config | model |
| --- | --- | --- |
| `checkpoints/BL3SS-1src.pkl` | `configs/bl3ss-1src.json` | single source (Table 1) |
| `checkpoints/BL3SS-3src.pkl` | `configs/bl3ss-3src.json` | 1-3 sources (Table 2) |

```bash
python train.py --config configs/bl3ss-1src.json --only_eval --ckpt checkpoints/BL3SS-1src.pkl
python train.py --config configs/bl3ss-3src.json --only_eval --ckpt checkpoints/BL3SS-3src.pkl
```

In your own code: `BL3SS(conf).load_state_dict(torch.load(path, weights_only=True)['state_dict'])`,
with `conf = load_config(...)` from `train.py`.

## Metrics

`evaluate.py` computes the metrics of Tables 1 and 2 of the paper; its module docstring gives the
exact formulas. Columns are printed in the order of the paper tables:

| column | paper term | paper |
| --- | --- | --- |
| `AD` | angular distance | Metrics |
| `ΔAz`, `ΔEl` | azimuth error, elevation error | Metrics |
| `ER20` | error rate ER₂₀: share of estimates with AD > 20° (%) | Metrics |
| `FBC` | front-back confusion rate (%): share of estimates in the incorrect front-back hemisphere (Fischer et al. 2020, extended to 3-D) | Metrics |
| `Δφ_y` | cone-of-confusion deviation | Geometric-Ambiguity-Excluded Metrics, Eq. (6) |
| `ΔAz_PIT` | front-back permutation-invariant azimuth error | Geometric-Ambiguity-Excluded Metrics, Eq. (7) |
| `Dist.` | distance classification accuracy over 5 classes (0.5-2.5 m) (%) | Metrics |
| `RDE` | relative distance error \|r̂ − r\| / r (DCASE 2025 Task 3) | Metrics |
| `LR`, `F1` | frame-level localization recall and F1 at activity threshold 0.5 (%), multi-source only | Metrics |
