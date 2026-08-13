# Custom Models

The two models introduced by this work, as opposed to the baselines inherited
from WildfireSpreadTS (see `src/baselines/`):

- `unet_bce.py`      — BCE segmentation U-Net (discriminative)
- `flow_matching.py` — Conditional Flow Matching (generative)

Despite the directory name, only Flow Matching is generative. BCE U-Net is a
discriminative segmentation model trained with a positive-weighted binary
cross-entropy objective; it lives here because it is ours rather than
inherited.

Unlike the baselines, these are plain PyTorch driven by argparse rather than
Lightning modules configured by YAML, so they have their own entry point.

Both load data through `FireSpreadDataset` from `src/dataloader/` and are scored
by the same harness as the baselines, `src/evaluation/unified_eval.py`, so their
metrics are directly comparable.

Run via:

    python src/train_custom.py --model [unet_bce|flow] \
        --data_dir YOUR_HDF5_DIR --ckpt_dir YOUR_CKPT_DIR \
        --feature_set [vegetation|all] --epochs 200 --eval_every 10
