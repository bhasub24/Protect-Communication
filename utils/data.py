import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

class BitsDataset(Dataset):
    def __init__(self, plain_size, key_size, steps, train):
        self.train = train
        self.plain = plain_size
        self.key = key_size
        self.steps = steps   # steps[0] or steps[1] will be chosen outside

    def __len__(self):
        return self.steps  # already includes batch size factor

    def __getitem__(self, idx):
        plainE = self.rand(self.plain)
        keyE = self.rand(self.key)
        plainAB = self.rand(self.plain)
        keyAB = self.rand(self.key)

        if self.train:
            return plainE, keyE, plainAB, keyAB
        else:
            return plainE, keyE
    
    def rand(self, size):
        x = 2. * np.random.randint(0, 2, size=size) - 1.
        x = x.astype(np.float32)
        return torch.from_numpy(x)
    
def create_dataloader(plain_size, key_size, batch_size, num_workers, steps, train=True):
    # pick the right number of steps depending on train/val
    step_count = steps[0] if train else steps[1]

    dataset = BitsDataset(plain_size, key_size, batch_size * step_count, train)

    return DataLoader(dataset=dataset,
                      batch_size=batch_size,
                      shuffle=True,
                      num_workers=num_workers,
                      pin_memory=True,
                      drop_last=True)