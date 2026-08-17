import numpy as np


# 0-based outward bones consistent with the 22-joint graph
BONES = [
    (0,1),(1,2),(2,3),(3,4),
    (0,5),(5,6),(6,7),(7,8),
    (0,9),(9,10),(10,11),(11,12),
    (0,13),(13,14),(14,15),(15,16),
    (0,17),(17,18),(18,19),(19,20),(20,21),
]


def joint_motion(x):
    y = np.zeros_like(x)
    y[:, :-1, :] = x[:, 1:, :] - x[:, :-1, :]
    return y


def bone(x):
    y = np.zeros_like(x)
    for parent, child in BONES:
        y[:, :, child] = x[:, :, child] - x[:, :, parent]
    return y


def bone_motion(x):
    return joint_motion(bone(x))


def make_stream(x, stream):
    """
    x: [C,T,V]
    """
    if stream == "joint":
        return x
    if stream == "joint_motion":
        return joint_motion(x)
    if stream == "bone":
        return bone(x)
    if stream == "bone_motion":
        return bone_motion(x)
    raise ValueError(f"Unknown stream: {stream}")
