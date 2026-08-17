# STJM-Net

Official repository for **STJM-Net: A Spatio-Temporal Joint Mapping Network for Skeleton-Based Hand Gesture Recognition**.

STJM-Net integrates skeletal graph topology with efficient convolutional feature extraction through a Spatio-Temporal Joint Mapping (STJM) mechanism.

## Reported Results

| Dataset | 14 Gestures | 28 Gestures |
| --- | ---: | ---: |
| SHREC'17 | 98.60% | 98.09% |
| DHG-14/28 | 95.20% | 95.12% |

## Repository Status
This repository template is prepared for the accompanying manuscript. Replace the model/data placeholders with the exact implementation used to generate the reported results before public release.

## Installation
```bash
git clone https://github.com/IsackBulugu/STJM-Net.git
cd STJM-Net
pip install -r requirements.txt
```

## Training
```bash
python train.py --config configs/shrec17_14.yaml
```

## Evaluation
```bash
python test.py --config configs/shrec17_14.yaml --checkpoint checkpoints/stjm_shrec17_14.pt
```

## Citation
```bibtex
@article{bulugu_stjmnet_2026,
  title   = {STJM-Net: A Spatio-Temporal Joint Mapping Network for Skeleton-Based Hand Gesture Recognition},
  author  = {Bulugu, Isack E. and others},
  journal = {To appear},
  year    = {2026}
}
```
