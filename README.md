# STJM-Net

Reference PyTorch implementation reconstructed from the manuscript:

**STJM-Net: A Spatio-Temporal Joint Mapping Network for Skeleton-Based Hand Gesture Recognition**

> Important: this code follows the architecture, equations, graph topology, channel schedule, temporal kernels, higher-order topology, residual structure, optimizer settings, and multi-stream definitions stated in the manuscript. Where the manuscript does not specify an implementation detail (for example exact coordinate normalization constants, checkpoint selection policy, or score-fusion weights), the code uses explicit documented defaults rather than inventing hidden settings.

## Implemented manuscript components

- 22-joint hand graph used by SHREC'17 / DHG-14/28
- ST-GCN spatial partition: self / inward / outward
- STJM mapping corresponding to Eqs. (5)-(8)
- higher-order topology from Eq. (9)
- depthwise-separable STJM convolution (selected in the ablation study)
- parallel **STJM + GCN**, followed by TCN
- TCN kernel size = 5
- STJM temporal window = 7
- 10-layer channel schedule:
  `64, 64, 64, 64, 128, 128, 128, 256, 256, 256`
- residual connections
- four input streams: joint, joint motion, bone, bone motion
- SGD configuration from the manuscript
- warm-up + step decay
- 64-frame uniform sampling
- train/evaluate scaffolding

## Reported manuscript results

| Dataset | 14 gestures | 28 gestures |
|---|---:|---:|
| SHREC'17 | 98.60% | 98.09% |
| DHG-14/28 | 95.20% | 95.12% |

These numbers are manuscript results and are **not claimed as reproduced by this reconstructed implementation until the original data preparation and training logs are matched exactly**.

## Install

```bash
pip install -r requirements.txt
```

## Sanity test

```bash
python -m tests.test_model
```

## Model smoke test

```bash
python demo_model.py
```

## Training

Prepare `.npz` files as documented in `datasets/README.md`, then:

```bash
python train.py --config configs/shrec17_14.yaml
```

## Evaluation

```bash
python test.py \
  --config configs/shrec17_14.yaml \
  --checkpoint checkpoints/shrec17_14_joint.pt
```

## Multi-stream evaluation

Train separate models for:

- joint
- joint_motion
- bone
- bone_motion

Then fuse logits/scores using `evaluate_multistream.py`.

## Citation

Update the bibliographic fields after publication.

```bibtex
@article{bulugu_stjmnet_2026,
  title   = {STJM-Net: A Spatio-Temporal Joint Mapping Network for Skeleton-Based Hand Gesture Recognition},
  author  = {Bulugu, Isack E. and others},
  journal = {To appear},
  year    = {2026}
}
```
