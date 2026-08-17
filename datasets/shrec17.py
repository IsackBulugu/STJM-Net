from torch.utils.data import Dataset

class SHREC17Dataset(Dataset):
    """Placeholder. Replace with the exact SHREC'17 pipeline used in the paper."""
    def __init__(self, root, split="train"):
        self.root = root
        self.split = split
        self.samples = []

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        raise NotImplementedError("Add exact SHREC'17 loading and preprocessing.")
