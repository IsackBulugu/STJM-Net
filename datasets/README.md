# Dataset format

Because the manuscript does not provide redistributable raw files or the exact original loader, the reference implementation uses a simple NPZ interface.

Create one file per split:

```text
data/
  shrec17/
    train.npz
    val.npz
    test.npz
  dhg/
    train.npz
    val.npz
    test.npz
```

Each NPZ must contain:

- `data`: samples shaped `[C,T,V]`, where `V=22`
- `labels`: integer class labels

The loader performs:

1. uniform sampling to 64 frames;
2. centering on joint 1 (internal index 0);
3. scale normalization;
4. optional conversion to joint, joint-motion, bone, or bone-motion streams.

The manuscript states normalization and skeleton sequence standardization, but it does not give the exact original formula. Replace `center_skeleton` / `scale_skeleton` with the exact preprocessing used by the authors if available.
