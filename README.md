# Online Battery Knee-Onset Prognostics via Personalized In-Context Learning

Reference implementation and checkpoints for *Online Battery Knee-Onset Prognostics via Personalized In-Context Learning* (RA-TabPFN). Raw cycling datasets are publicly available from the MIT-Stanford LFP repository (https://data.matr.io/1/) and the XJTU NCM repository (https://doi.org/10.5281/zenodo.10963339).

## Repository structure

- `preprocess.py`: Offline knee-onset identification and charging feature extraction.
- `models.py`: RA-TabPFN retrieval-augmented regressor and neural baselines (MLP, 1D-CNN, Transformer).
- `main.py`: Cross-validation and test evaluation for RUL-K2O regression and pre-knee warning.
- `data/`: Preprocessed feature archives and cell split metadata.
- `checkpoints/`: Pre-trained TabPFN weights, reference bank, and baseline checkpoints.

## Usage

```bash
pip install -r requirements.txt
python -B main.py
python -B main.py --ablations
python -B preprocess.py --raw-dir /path/to/batteryml_pkl
```

`--raw-dir` expects `BatteryML` `.pkl` cell files.
