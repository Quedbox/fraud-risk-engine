"""Обычный training loop: forward, loss, backward, optimizer.step и validation."""

import copy
import logging
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from fraud_risk.config import RANDOM_STATE, read_config
from fraud_risk.models.neural_network import (
    TabularDataset,
    TabularMLP,
    TabularPreprocessor,
    TorchClassifier,
)

LOGGER = logging.getLogger(__name__)


def classification_loss(logits, labels, loss_name: str, positive_weight: torch.Tensor):
    if loss_name == "weighted_bce":
        return F.binary_cross_entropy_with_logits(logits, labels, pos_weight=positive_weight)
    base = F.binary_cross_entropy_with_logits(logits, labels, reduction="none")
    if loss_name == "focal":
        # Без class weights: отдельно проверяем влияние подавления лёгких примеров.
        probability_of_true_class = torch.exp(-base)
        return ((1 - probability_of_true_class).pow(2) * base).mean()
    if loss_name != "bce":
        raise ValueError(f"Неизвестная функция потерь: {loss_name}")
    return base.mean()


def train_torch(
    X_train,
    y_train,
    X_val,
    y_val,
    *,
    epochs: int = 30,
    params: dict | None = None,
    checkpoint: Path | None = None,
):
    config = read_config("models")["pytorch"]
    config.update(params or {})
    random.seed(RANDOM_STATE)
    np.random.seed(RANDOM_STATE)
    torch.manual_seed(RANDOM_STATE)
    torch.set_num_threads(read_config()["threads"])
    requested_device = config.get("device", "auto")
    if requested_device == "auto":
        requested_device = (
            "cuda"
            if torch.cuda.is_available()
            else ("mps" if torch.backends.mps.is_available() else "cpu")
        )
    if requested_device not in {"cpu", "cuda", "mps"}:
        raise ValueError("device: допустимы auto, cpu, cuda и mps")
    if requested_device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA недоступна; выберите auto или cpu")
    if requested_device == "mps" and not torch.backends.mps.is_available():
        raise ValueError("MPS недоступен; выберите auto или cpu")
    device = torch.device(requested_device)
    LOGGER.info("PyTorch device=%s", device)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(RANDOM_STATE)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    preprocessor = TabularPreprocessor().fit(X_train)
    train_numeric, train_categorical = preprocessor.transform(X_train)
    val_numeric, val_categorical = preprocessor.transform(X_val)
    train_dataset = TabularDataset(train_numeric, train_categorical, np.asarray(y_train))
    batch_size = min(int(config["batch_size"]), len(train_dataset))
    if len(train_dataset) < 2:
        raise ValueError("Для BatchNorm нужны минимум две обучающие заявки")
    generator = torch.Generator().manual_seed(RANDOM_STATE)
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        drop_last=len(train_dataset) % batch_size == 1,
        generator=generator,
    )
    validation_loader = DataLoader(
        TabularDataset(val_numeric, val_categorical, np.asarray(y_val)),
        batch_size=int(config["batch_size"]),
        shuffle=False,
        num_workers=0,
    )
    network = TabularMLP(
        len(preprocessor.numeric),
        preprocessor.cardinalities,
        tuple(config["hidden_dims"]),
        config["dropout"],
    ).to(device)
    optimizer = torch.optim.AdamW(
        network.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"]
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", patience=2, factor=0.5
    )
    positive_weight = torch.tensor(
        float((np.asarray(y_train) == 0).sum() / np.sum(y_train)), device=device
    )
    best_ap, stale_epochs = -1.0, 0
    best_state = copy.deepcopy(network.state_dict())
    history = []
    for epoch in range(1, epochs + 1):
        started = time.perf_counter()
        network.train()
        total_loss, total_rows = 0.0, 0
        learning_rate = optimizer.param_groups[0]["lr"]
        for numeric, categorical, labels in train_loader:
            numeric, categorical, labels = (
                numeric.to(device),
                categorical.to(device),
                labels.to(device),
            )
            optimizer.zero_grad(set_to_none=True)
            logits = network(numeric, categorical)
            loss = classification_loss(logits, labels, config["loss"], positive_weight)
            loss.backward()
            nn.utils.clip_grad_norm_(network.parameters(), max_norm=5.0)
            optimizer.step()
            total_loss += loss.item() * len(labels)
            total_rows += len(labels)
        network.eval()
        predictions, validation_loss, validation_rows = [], 0.0, 0
        with torch.no_grad():
            for numeric, categorical, labels in validation_loader:
                numeric, categorical, labels = (
                    numeric.to(device),
                    categorical.to(device),
                    labels.to(device),
                )
                logits = network(numeric, categorical)
                loss = classification_loss(logits, labels, config["loss"], positive_weight)
                validation_loss += loss.item() * len(labels)
                validation_rows += len(labels)
                predictions.append(torch.sigmoid(logits).cpu().numpy())
        scores = np.concatenate(predictions)
        ap = float(average_precision_score(y_val, scores))
        record = {
            "epoch": epoch,
            "train_loss": total_loss / total_rows,
            "validation_loss": validation_loss / validation_rows,
            "ap": ap,
            "roc_auc": float(roc_auc_score(y_val, scores)),
            "learning_rate": learning_rate,
            "seconds": time.perf_counter() - started,
        }
        history.append(record)
        LOGGER.info(
            "PyTorch %s epoch=%d AP=%.5f loss=%.5f seconds=%.2f",
            config["loss"],
            epoch,
            ap,
            record["validation_loss"],
            record["seconds"],
        )
        scheduler.step(ap)
        if ap > best_ap + 1e-5:
            best_ap, stale_epochs = ap, 0
            best_state = copy.deepcopy(network.state_dict())
            if checkpoint is not None:
                checkpoint.parent.mkdir(parents=True, exist_ok=True)
                torch.save(
                    {
                        "state_dict": {k: v.cpu() for k, v in best_state.items()},
                        "epoch": epoch,
                        "ap": ap,
                        "config": config,
                        "numeric_dim": len(preprocessor.numeric),
                        "cardinalities": preprocessor.cardinalities,
                    },
                    checkpoint,
                )
        else:
            stale_epochs += 1
            if stale_epochs >= int(config["patience"]):
                LOGGER.info("Early stopping после эпохи %d", epoch)
                break
    # Восстанавливаем лучший checkpoint, а не веса последней эпохи.
    if checkpoint is not None:
        state = torch.load(checkpoint, map_location=device, weights_only=True)
        network.load_state_dict(state["state_dict"])
    else:
        network.load_state_dict(best_state)
    classifier = TorchClassifier(network, preprocessor)
    classifier.training_device = str(device)
    classifier.training_config = dict(config)
    return classifier, pd.DataFrame(history)
