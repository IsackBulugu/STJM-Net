# Implementation notes and manuscript ambiguities

The reference implementation directly follows the manuscript where it is explicit.

## Directly specified in the manuscript

- Input skeleton has 22 joints.
- Spatial partition has `K=3`: self, inward, outward.
- STJM maps `[C,T,V]` into `[C,T,K*V]`.
- STJM convolution uses a temporal-by-partition kernel and node stride `K`.
- Higher-order topology is obtained from powers of each partitioned adjacency matrix.
- STJM is complementary to GCN; their outputs are summed before TCN.
- Network has 10 layers with channels:
  `64,64,64,64,128,128,128,256,256,256`.
- TCN kernel length is 5.
- STJM temporal window is 7.
- residual connections are used.
- parameterized adjacency starts from zero.
- depthwise separable convolution is chosen for STJM.
- 64 frames per gesture.
- SGD momentum 0.9, weight decay 0.0004, LR 0.1.
- LR drops by 0.1 at epochs 20, 40, 60.
- 80 epochs.
- warmup 5 epochs.
- batch size 64.
- joint, joint motion, bone, bone motion streams are used.

## Explicit assumptions because the manuscript does not fully specify them

1. **Temporal downsampling locations:** layers 5 and 8 use stride 2, following conventional ST-GCN practice.
2. **Adjacency normalization:** directed column normalization is used.
3. **Higher-order adjacency:** matrix power is binarized and normalized.
4. **Input standardization:** center-on-joint-1 and per-sequence scale normalization are provided as a transparent default.
5. **Multi-stream fusion:** simple weighted logit summation is provided; exact manuscript weights are not stated.
6. **Checkpoint selection:** best validation accuracy is used.
7. **Manifold Mixup:** the manuscript says it was used, but does not specify layer/distribution parameters. It is not enabled in this reconstruction until those details are known.

If the authors have the original training code or logs, these assumptions should be replaced with the exact settings.
