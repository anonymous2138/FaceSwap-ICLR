from typing import List, Optional
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader, Subset
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import normalize
# from nerfacc.
from abc import ABC, abstractmethod
import math
from torch import nn
from sklearn.model_selection import ShuffleSplit
import numpy as np


class FrequencyEncoder(nn.Module):
    def __init__(self, input_dim, num_frequencies, include_input=False):
        super().__init__()
        self.input_dim = input_dim
        self.num_frequencies = num_frequencies
        self.include_input = include_input

        self.freq_bands = 2.0 ** torch.linspace(0.0,
                                                num_frequencies - 1,
                                                num_frequencies)

    def forward(self, x):
        out = [x] if self.include_input else []
        for freq in self.freq_bands:
            for fn in [torch.sin, torch.cos]:
                out.append(fn(x * freq * math.pi))
        return torch.cat(out, dim=-1)


class PositionalEncoder(ABC):
    def __init__(self):
        pass

    @abstractmethod
    def perform_positional_encoding(self, xyz: torch.Tensor) -> torch.Tensor:
        pass


class FrequencyPositionalEncoder(PositionalEncoder):
    def __init__(self, input_dim=3, num_frequencies=10, include_input=False):
        self.encoder = FrequencyEncoder(input_dim=input_dim,
                                        num_frequencies=num_frequencies,
                                        include_input=include_input)

    def perform_positional_encoding(self, xyz: torch.Tensor) -> torch.Tensor:
        return self.encoder(xyz)

    def __str__(self):
        return "FrequencyPositionalEncoder"

    
class DummyPositionalEncoder(PositionalEncoder):
    def __init__(self, input_dim=3):
        self.encoder = nn.Identity()

    def perform_positional_encoding(self, xyz: torch.Tensor) -> torch.Tensor:
        return self.encoder(xyz)
    
    def __str__(self):
        return "DummyPositionalEncoder"
    

class RandomNoisePositionalEncoder:
    def __init__(self, output_dim: int):
        self.output_dim = output_dim

    def perform_positional_encoding(self, xyz: torch.Tensor) -> torch.Tensor:
        batch_size = xyz.shape[0]
        return torch.randn(batch_size, self.output_dim, device=xyz.device)
    
    def __str__(self):
        return "RandomNoisePositionalEncoder"
    

def sigmoid(x: np.array) -> np.ndarray:
    """Sigmoid function."""
    return 1 / (1 + np.exp(-x))

class GaussianParamDataset(Dataset):
    def __init__(self, csv_path, encoder: PositionalEncoder = None, features_included: Optional[List] = None):
        self.df = pd.read_csv(csv_path)
        self.df = self.df.loc[:, ~self.df.columns.str.contains('^Unnamed')]
        self.encoder = encoder

        self.positions = torch.tensor(
            self.df[['x', 'y', 'z']].values, dtype=torch.float32)
        self.segments = self.df['segment'].tolist() if 'segment' in self.df.columns else self.df['x'].tolist()

        excluded = {'x', 'y', 'z', 'segment'}
        if features_included is not None:
            features_included = list(set(features_included).difference(excluded))
        self.target_columns = features_included if features_included is not None else [c for c in self.df.columns if c not in excluded]

        if 'opacity' in self.target_columns:
            self.df['opacity'] = sigmoid(self.df['opacity'].values)

        rotation_columns = list(set(['rot_0', 'rot_1', 'rot_2', 'rot_3']).intersection(set(self.target_columns)))
        if len(rotation_columns) == 4:
            self.df[rotation_columns] = normalize(self.df[rotation_columns].values, axis=1)
        
        scaling_columns = list(set(['scale_0', 'scale_1', 'scale_2']).intersection(set(self.target_columns)))
        if len(scaling_columns) == 3:
            self.df[scaling_columns] = normalize(self.df[scaling_columns].values, axis=1)

        sph_feat = [col for col in self.target_columns if col.startswith('f_')]
        if len(sph_feat) > 0:
            self.df[sph_feat] = np.clip(self.df[sph_feat].values, -2.4, 2.4)

        print(f"Using {len(self.target_columns)} features")
        X = self.df[self.target_columns].values
        self.targets = torch.tensor(X, dtype=torch.float32)
        if self.encoder is None:
            self.encoded_positions = self.positions
        else:
            self.encoded_positions = self.encoder.perform_positional_encoding(
                self.positions)

    def __len__(self): return len(self.positions)

    def __getitem__(self, idx):
        return {
            "input": self.encoded_positions[idx],
            "target": self.targets[idx],
            "segment": self.segments[idx],
            "raw_position": self.positions[idx],
        }


def create_dataloaders(
    csv_path,
    encoder: PositionalEncoder,
    batch_size: int = 64,
    val_ratio: float = 0.1,
    stratify_by_segment: bool = True,
    seed: int = 42,
    features_included: Optional[List] = None, 
):
    """
    Splits the dataset into train and validation only.
    The test loader iterates over the *entire* dataset.
    If val_ratio == 0, validation loader is empty.
    """
    dataset = GaussianParamDataset(csv_path, encoder, features_included)
    indices = np.arange(len(dataset))
    segments = getattr(dataset, "segments", None)

    if val_ratio == 0:
        train_idx = indices
        val_idx = np.array([], dtype=int)
    else:
        if stratify_by_segment:
            if segments is None:
                raise ValueError(
                    "stratify_by_segment=True"
                    " but dataset has no 'segments' attribute.")
            splitter = StratifiedShuffleSplit(
                n_splits=1, test_size=val_ratio, random_state=seed
            )
            train_idx, val_idx = next(splitter.split(indices, segments))
        else:
            splitter = ShuffleSplit(
                n_splits=1, test_size=val_ratio, random_state=seed
            )
            train_idx, val_idx = next(splitter.split(indices))

    train_dataset = Subset(dataset, train_idx.tolist())
    val_dataset = Subset(dataset, val_idx.tolist())
    test_dataset = dataset  # full dataset as "test"

    train_loader = DataLoader(train_dataset,
                              batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset,
                            batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset,
                             batch_size=batch_size, shuffle=False)

    return train_loader, val_loader, test_loader