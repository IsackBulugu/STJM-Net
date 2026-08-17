import numpy as np


def uniform_sample(sequence, target_frames=64):
    """
    sequence: [C,T,V]
    Uniformly sample/repeat to target_frames, matching manuscript statement.
    """
    c, t, v = sequence.shape
    if t == target_frames:
        return sequence
    if t <= 0:
        raise ValueError("Empty sequence.")
    ids = np.linspace(0, t - 1, target_frames).round().astype(np.int64)
    return sequence[:, ids, :]


def center_skeleton(sequence, center_joint=0):
    """Translate every frame so manuscript joint 1 (0-based 0) is the origin."""
    origin = sequence[:, :, center_joint:center_joint+1]
    return sequence - origin


def scale_skeleton(sequence, eps=1e-6):
    """
    Simple per-sequence scale normalization.
    Manuscript says normalization/standardization but does not provide exact formula.
    This explicit default can be replaced with the authors' original preprocessing.
    """
    scale = np.sqrt((sequence ** 2).sum(axis=0)).max()
    if scale > eps:
        sequence = sequence / scale
    return sequence
