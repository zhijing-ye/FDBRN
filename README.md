# FDBRN: Functional Data-Driven Dual-Branch Residual Network for Hyperspectral Image Classification

This folder contains the main FDBRN experiment for the NF dataset used in the paper. It includes the model, adaptive Fourier decomposition, preprocessing, training, evaluation, and result export.

## Files

- `main.py` is the complete experiment entry point.
- `data/` is where the two NF MATLAB files should be placed. The files are not included here.

Expected data files and MATLAB keys, such as:

| File | Key | Expected content |
|---|---|---|
| `NiliFossae.mat` | `NiliFossae` | Hyperspectral cube in height × width × bands order |
| `NiliFossae_gt.mat` | `NiliFossae_gt` | Ground-truth map, background label 0, classes 1–9 |

## Environment

Python 3.10 or 3.11 is recommended. Install dependencies with:

```bash
pip install -r requirements.txt
```

Install a CUDA-enabled PyTorch build matching the local CUDA driver when using a GPU. CPU execution is supported but will be slower.

## Run

From this directory, run:

```bash
python main.py
```

The script uses the fixed seeds 202601–202610. For each run it samples 10 labeled training pixels per class and uses the remaining labeled pixels for testing.

## Citation:
If this code assists your research, please cite our work:

```bibtex
@article{ye2026functional,
  title={Functional Data-Driven Dual-Branch Residual Network for Hyperspectral Image Classification},
  author={Zhijing Ye and Jie Li and Qiangqiang Yuan and Jiangtao Peng and Jón Atli Benediktsson},
  journal={IEEE Transactions on Geoscience and Remote Sensing},
  year={2026},
  doi={10.1109/TGRS.2026.3769570}
}


