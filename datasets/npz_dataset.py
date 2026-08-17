from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset

from .preprocess import uniform_sample, center_skeleton, scale_skeleton
from .streams import make_stream


class SkeletonNPZDataset(Dataset):
    """
    Expected .npz fields:
      data:   object array or dense array of samples [C,T,V]
      labels: integer labels
    """
    def __init__(
        self,
        path,
        stream="joint",
        target_frames=64,
        normalize=True,
    ):
        path = Path(path)
        obj = np.load(path, allow_pickle=True)
        self.data = obj["data"]
        self.labels = obj["labels"].astype(np.int64)
        self.stream = stream
        self.target_frames = target_frames
        self.normalize = normalize

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        x = np.asarray(self.data[idx], dtype=np.float32)
        if x.ndim != 3:
            raise ValueError("Each sample must have shape [C,T,V].")
        x = uniform_sample(x, self.target_frames)
        if self.normalize:
            x = center_skeleton(x)
            x = scale_skeleton(x)
        x = make_stream(x, self.stream)
        return torch.from_numpy(x), torch.tensor(self.labels[idx], dtype=torch.long)
