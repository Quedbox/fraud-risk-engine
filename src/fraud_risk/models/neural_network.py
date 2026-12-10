"""MLP с embeddings для категориальных признаков."""

import numpy as np
import pandas as pd
import torch
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import Dataset

from fraud_risk.config import CATEGORICAL


class TabularPreprocessor:
    def fit(self, frame: pd.DataFrame):
        self.columns = list(frame.columns)
        self.categorical = [col for col in CATEGORICAL if col in frame]
        self.numeric = [col for col in frame if col not in self.categorical]
        self.imputer = SimpleImputer(strategy="median", keep_empty_features=True)
        self.scaler = StandardScaler()
        self.scaler.fit(self.imputer.fit_transform(frame[self.numeric]))
        # Индекс 0 резервируем для неизвестной категории и пропусков.
        self.vocabularies = {
            col: {value: i + 1 for i, value in enumerate(sorted(frame[col].dropna().unique()))}
            for col in self.categorical
        }
        return self

    @property
    def cardinalities(self) -> list[int]:
        return [len(self.vocabularies[col]) + 1 for col in self.categorical]

    def transform(self, frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        numeric = self.scaler.transform(self.imputer.transform(frame[self.numeric])).astype(
            "float32"
        )
        categorical = (
            np.column_stack(
                [
                    frame[col].map(self.vocabularies[col]).fillna(0).to_numpy(dtype="int64")
                    for col in self.categorical
                ]
            )
            if self.categorical
            else np.zeros((len(frame), 0), dtype="int64")
        )
        return numeric, categorical


class TabularDataset(Dataset):
    def __init__(self, numeric: np.ndarray, categorical: np.ndarray, labels: np.ndarray):
        self.numeric = torch.from_numpy(numeric)
        self.categorical = torch.from_numpy(categorical)
        self.labels = torch.tensor(labels.copy(), dtype=torch.float32)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int):
        return self.numeric[index], self.categorical[index], self.labels[index]


class TabularMLP(nn.Module):
    def __init__(
        self,
        numeric_dim: int,
        cardinalities: list[int],
        hidden_dims: tuple[int, ...] = (128, 64),
        dropout: float = 0.2,
    ):
        super().__init__()
        embedding_dims = [min(16, max(2, (size + 1) // 2)) for size in cardinalities]
        self.embeddings = nn.ModuleList(
            [
                nn.Embedding(size, dim, padding_idx=0)
                for size, dim in zip(cardinalities, embedding_dims, strict=True)
            ]
        )
        input_dim = numeric_dim + sum(embedding_dims)
        layers = []
        for i, hidden in enumerate(hidden_dims):
            layers.append(nn.Linear(input_dim, hidden))
            if i == 0:
                layers.append(nn.BatchNorm1d(hidden))
            layers.extend([nn.ReLU(), nn.Dropout(dropout)])
            input_dim = hidden
        layers.append(nn.Linear(input_dim, 1))
        self.network = nn.Sequential(*layers)

    def forward(self, numeric: torch.Tensor, categorical: torch.Tensor) -> torch.Tensor:
        pieces = [numeric] + [layer(categorical[:, i]) for i, layer in enumerate(self.embeddings)]
        return self.network(torch.cat(pieces, dim=1)).squeeze(1)


class TorchClassifier:
    """Сохранённый preprocessing и сеть; predict_proba совместим с остальным пайплайном."""

    def __init__(self, network: TabularMLP, preprocessor: TabularPreprocessor):
        self.network = network.cpu().eval()
        self.preprocessor = preprocessor

    def predict_proba(self, frame: pd.DataFrame) -> np.ndarray:
        numeric, categorical = self.preprocessor.transform(frame)
        outputs = []
        self.network.eval()
        with torch.no_grad():
            for start in range(0, len(frame), 8192):
                logits = self.network(
                    torch.from_numpy(numeric[start : start + 8192]),
                    torch.from_numpy(categorical[start : start + 8192]),
                )
                outputs.append(torch.sigmoid(logits).numpy())
        scores = np.concatenate(outputs) if outputs else np.array([], dtype="float32")
        return np.column_stack([1 - scores, scores])
