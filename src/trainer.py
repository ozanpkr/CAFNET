import os
import time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score, confusion_matrix, matthews_corrcoef, cohen_kappa_score
)
from tabulate import tabulate
from tqdm import tqdm

from .dataset import CustomDataset


def multi_view_supcon(f2, f3, labels, temperature=0.07):
    feats = torch.cat([f2, f3], dim=0)

    if labels.ndim == 1:
        labels = labels.repeat(2)
        mask = torch.eq(labels.unsqueeze(0), labels.unsqueeze(1)).float().to(f2.device)
    else:
        labels = labels.repeat(2, 1)
        common = (labels.unsqueeze(1) * labels.unsqueeze(0)).sum(dim=-1)
        mask = (common > 0).float().to(f2.device)

    logits = torch.div(torch.matmul(feats, feats.T), temperature)
    logits_mask = torch.ones_like(mask) - torch.eye(mask.size(0), device=f2.device)
    mask = mask * logits_mask

    exp_logits = torch.exp(logits) * logits_mask
    log_prob = logits - torch.log(exp_logits.sum(1, keepdim=True))
    mean_log_prob_pos = (mask * log_prob).sum(1) / mask.sum(1)
    loss = -mean_log_prob_pos.mean()
    return loss


def _compute_streaming_metrics(preds_list, labels_list, num_classes=6, average='macro') -> dict:
    """
    Streaming metric hesaplama fonksiyonu (multi-class)

    preds_list: Tahminlerin listesi (her batch)
    labels_list: Gerçek etiketlerin listesi (her batch)
    num_classes: Sınıf sayısı
    average: 'micro', 'macro' veya 'weighted'
    """
    all_preds = np.concatenate([np.array(pred) for pred in preds_list])
    all_labels = np.concatenate([np.array(label) for label in labels_list])

    cm = confusion_matrix(all_labels, all_preds, labels=np.arange(num_classes))
    tp = np.diag(cm)
    total = cm.sum()
    accuracy = tp.sum() / total if total > 0 else 0.0

    precision = precision_score(all_labels, all_preds, average=average, zero_division=0)
    recall = recall_score(all_labels, all_preds, average=average, zero_division=0)
    f1 = f1_score(all_labels, all_preds, average=average, zero_division=0)
    mcc = matthews_corrcoef(all_labels, all_preds)
    kappa = cohen_kappa_score(all_labels, all_preds)

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "mcc": mcc,
        "kappa": kappa,
    }


class Trainer:
    """
    A robust and flexible trainer class for deep learning models,
    now with optional contrastive loss on attention features
    and support for multi-label classification.
    """

    def __init__(
            self,
            model: torch.nn.Module,
            dataset: CustomDataset,
            exp_key: str,
            root: str = "./",
            device: str = "auto",
            epochs: int = 50,
            use_doppnet: bool = False,
    ):
        self._model = model
        self._dataset = dataset
        self._criterion = torch.nn.CrossEntropyLoss()

        self.log_sigma_con = torch.nn.Parameter(torch.tensor(0.0, device="cuda"))
        self._optimizer = torch.optim.AdamW(
            params=list(self._model.parameters()) + [self.log_sigma_con], lr=0.001)

        self._scheduler = None
        self._exp_key = exp_key
        self._root = root
        self._epochs = epochs
        self._use_doppnet = use_doppnet
        # Logs
        self._train_metrics_df = pd.DataFrame()
        self._val_metrics_df = pd.DataFrame()
        self._best_val_loss = float("inf")
        self._best_model_state = None

        # Device
        if device == "auto":
            self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self._device = torch.device(device)
        self._model.to(self._device)

        # Folders & scheduler
        self._create_directories()
        self._initalize_scheduler()

        print(f"Starting experiment: {self._exp_key}")
        print(f"Using device: {self._device}")
        if self._device.type == "cuda":
            print(f"GPU Properties: {torch.cuda.get_device_properties(self._device)}")

    def _create_directories(self):
        for folder_name in ["weights", "results", "logs"]:
            folder_path = os.path.join(self._root, folder_name)
            os.makedirs(folder_path, exist_ok=True)

    def _initalize_scheduler(self):
        self._scheduler = torch.optim.lr_scheduler.OneCycleLR(
            self._optimizer,
            max_lr=1e-3,
            steps_per_epoch=len(self._dataset.train_loader),
            epochs=self._epochs,
            pct_start=0.3,
            anneal_strategy='cos',
            div_factor=25,
            final_div_factor=1e5
        )

    def train(self):
        for epoch in range(self._epochs):
            start_time = time.time()
            train_loss, train_metrics = self._run_epoch(self._dataset.train_loader, training=True)
            val_loss, val_metrics = self._run_epoch(self._dataset.val_loader, training=False)
            epoch_time = time.time() - start_time
            self._log_metrics(
                epoch + 1, train_loss, train_metrics, val_loss, val_metrics, epoch_time
            )

            if val_loss < self._best_val_loss:
                self._best_val_loss = val_loss
                self._best_model_state = self._model.state_dict()
                print(f"New best validation loss: {self._best_val_loss:.4f}")

        print(f"\nTraining finished. Best Validation Loss: {self._best_val_loss:.4f}")

        if self._best_model_state:
            self.save_model_weights()
        self._save_metrics_to_excel()

    def _save_metrics_to_excel(self):
        filepath = os.path.join(self._root, "results", f"{self._exp_key}_metrics.xlsx")
        try:
            with pd.ExcelWriter(filepath) as writer:
                self._train_metrics_df.to_excel(writer, sheet_name="Train Metrics", index=False)
                self._val_metrics_df.to_excel(writer, sheet_name="Validation Metrics", index=False)
            print(f"Metrics saved to {filepath}")
        except Exception as e:
            print(f"Error saving metrics to Excel: {e}")

    def save_model_weights(self):
        if self._best_model_state is not None:
            filename = f"best_model_{self._exp_key}.pt"
            filepath = os.path.join(self._root, "weights", filename)
            torch.save(self._best_model_state, filepath)
            print(f"Best model weights saved to {filepath}")
        else:
            print("No best model state to save.")

    def _run_epoch(self, loader, training: bool = True) -> tuple[float, dict]:
        """
        Tek fonksiyon ile hem eğitim hem validasyon epoch'u çalıştırır.

        loader: DataLoader (train veya val)
        training: True -> eğitim modu, False -> validation modu
        """
        if training:
            self._model.train()
        else:
            self._model.eval()

        running_loss = 0.0
        all_preds, all_labels = [], []

        context = torch.enable_grad() if training else torch.no_grad()

        with context:
            desc = "Training" if training else "Validation"
            with tqdm(loader, desc=desc, unit="batch") as pbar:
                for inputs, labels in pbar:
                    inputs, labels = inputs.to(self._device), labels.to(self._device).long()

                    if training:
                        self._optimizer.zero_grad()

                    outputs, feats2, feats3 = self._model(inputs)

                    if self._use_doppnet:
                        onehot = torch.nn.functional.one_hot(labels, num_classes=self._dataset.num_classes).float()
                        contrastive_loss = multi_view_supcon(feats2, feats3, onehot)
                    else:
                        contrastive_loss = 0

                    main_loss = self._criterion(outputs, labels)

                    if self._use_doppnet and isinstance(contrastive_loss, torch.Tensor):

                        loss_con_weighted = contrastive_loss * torch.nn.functional.sigmoid(self.log_sigma_con)
                    else:
                        loss_con_weighted = 0.0

                    loss = main_loss + loss_con_weighted

                    if training:
                        loss.backward()
                        self._optimizer.step()
                        self._scheduler.step()

                    running_loss += loss.item()

                    preds = torch.argmax(outputs, dim=1).cpu().numpy()
                    labels_np = labels.cpu().numpy()
                    all_preds.append(preds)
                    all_labels.append(labels_np)

                    pbar.set_postfix(loss=loss.item())

        avg_loss = running_loss / len(loader)
        metrics = _compute_streaming_metrics(all_preds, all_labels, num_classes=self._dataset.num_classes)

        return avg_loss, metrics

    def _log_metrics(self, epoch: int, train_loss: float, train_metrics: dict,
                     val_loss: float, val_metrics: dict, epoch_time: float):
        train_metrics_data = {
            "Epoch": epoch,
            "Loss": train_loss,
            **{k.title(): v for k, v in train_metrics.items()},
            "Epoch Time": epoch_time,
        }
        val_metrics_data = {
            "Epoch": epoch,
            "Loss": val_loss,
            **{k.title(): v for k, v in val_metrics.items()},
        }
        self._train_metrics_df = pd.concat([self._train_metrics_df, pd.DataFrame([train_metrics_data])],
                                           ignore_index=True)
        self._val_metrics_df = pd.concat([self._val_metrics_df, pd.DataFrame([val_metrics_data])], ignore_index=True)

        data = [
            [
                epoch,
                "Train",
                f"{train_loss:.4f}",
                f"{train_metrics['accuracy']:.4f}",
                f"{train_metrics['precision']:.4f}",
                f"{train_metrics['recall']:.4f}",
                f"{train_metrics['f1']:.4f}",
                f"{train_metrics['mcc']:.4f}",
                f"{train_metrics['kappa']:.4f}",
            ],
            [
                "",
                "Validation",
                f"{val_loss:.4f}",
                f"{val_metrics['accuracy']:.4f}",
                f"{val_metrics['precision']:.4f}",
                f"{val_metrics['recall']:.4f}",
                f"{val_metrics['f1']:.4f}",
                f"{val_metrics['mcc']:.4f}",
                f"{val_metrics['kappa']:.4f}",
            ],
        ]

        headers = [
            "Epoch", "Stage", "Loss", "Accuracy", "Precision",
            "Recall", "F1-Score", "MCC", "Cohen's Kappa"
        ]
        table = tabulate(data, headers=headers, tablefmt="pretty")
        print(table)

    def test(self, model_path: str, test_loader) -> dict:
        """
        Önceden eğitilmiş model ağırlığını yükler ve test seti üzerinde metrikleri hesaplar.

        model_path: Kaydedilmiş model ağırlık dosyası (.pt)
        test_loader: Test veri loader'ı
        """
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model dosyası bulunamadı: {model_path}")

        self._model.load_state_dict(torch.load(model_path, map_location=self._device))
        self._model.to(self._device)
        self._model.eval()

        all_preds, all_labels = [], []
        running_loss = 0.0
        criterion = torch.nn.CrossEntropyLoss()

        with torch.no_grad():
            with tqdm(test_loader, desc="Testing", unit="batch") as pbar:
                for inputs, labels in pbar:
                    inputs, labels = inputs.to(self._device), labels.to(self._device).long()
                    outputs, _, _ = self._model(inputs)
                    loss = criterion(outputs, labels)
                    running_loss += loss.item()

                    preds = torch.argmax(outputs, dim=1).cpu().numpy()
                    labels_np = labels.cpu().numpy()
                    all_preds.append(preds)
                    all_labels.append(labels_np)

                    pbar.set_postfix(loss=loss.item())

        avg_loss = running_loss / len(test_loader)
        metrics = _compute_streaming_metrics(all_preds, all_labels, num_classes=self._dataset.num_classes)
        metrics["loss"] = avg_loss

        data = [[avg_loss] + [metrics[k] for k in ["accuracy", "precision", "recall", "f1", "mcc", "kappa"]]]
        headers = ["Loss", "Accuracy", "Precision", "Recall", "F1-Score", "MCC", "Cohen's Kappa"]
        print(tabulate(data, headers=headers, tablefmt="pretty"))
