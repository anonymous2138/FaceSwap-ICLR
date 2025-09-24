import io
from PIL import Image
from nerfstudio.field_components.encodings import HashEncoding
import torch
import torch.nn as nn
import torch.nn.functional as F
import pytorch_lightning as pl
from pytorch_lightning.utilities import rank_zero_only
import pandas as pd
import os
from typing import List, Optional
import matplotlib.pyplot as plt
import numpy as np


from pytorch_lightning import Trainer
from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint
from pytorch_lightning.loggers import TensorBoardLogger
import pytorch_lightning as pl

from disentanglement.scripts.segment_gaussians import build_gauss_segment

class BottleneckBlock(nn.Module):
    """
    BootelneckBlock:
    - optional BatchNorm,
    - optional Gumbel-Softmax
    - uses softmax by default to obtain a probability distribution
    over the bottleneck dimensions.
    """
    def __init__(self, in_dim, bottleneck_dim, use_bn=True,
                 use_gumbel=False, tau=1.0):
        super().__init__()
        self.linear = nn.Linear(in_dim, bottleneck_dim)
        self.use_bn = use_bn
        self.use_gumbel = use_gumbel
        self.tau = float(tau)
        if use_bn:
            self.bn = nn.BatchNorm1d(bottleneck_dim)

    def forward(self, x, use_gumbel_override=None):
        x = self.linear(x)
        if self.use_bn:
            x = self.bn(x)
        if self.use_gumbel or (use_gumbel_override is True):
            x = F.gumbel_softmax(x, tau=self.tau, hard=True)
        else:
            x = F.softmax(x, dim=1)
        return x


class HashGridBottleneckMLP(pl.LightningModule):
    """
    LightningModule integrating:
    1) An input HashGrid (HashEncoding) for xyz coordinates
        (normalized to [0,1]^3),
    2) A core MLP network,
    3) An optional bottleneck with support for:
        - softmax / gumbel-softmax,
        - additional losses (sparsity and usage) that encourage
          - low entropy in the bottleneck distribution,
          - uniform usage of bottleneck dimensions.
    4) A head that outputs predictions (e.g., Gaussian parameters).
        - bottleneck dominance metrics (average difference between top-1 and
        top-2 activations in bootelneck).

    Saves:
    - output_gaussian.csv: predictions with positions (x, y, z),
    - test_bottleneck_activations.csv: bottleneck activations.

    Note:
    The `target_columns` attribute is set externally (e.g., in `train_model`).
    """

    def __init__(
        self,
        # --- HashGrid ---
        num_levels: int = 16,
        min_res: int = 16,
        max_res: int = 7000,
        log2_hashmap_size: int = 19,
        features_per_level: int = 2,
        implementation: str = "tcnn",
        interpolation: str | None = None,

        # AABB (normalization xyz -> [0,1]^3)
        aabb_mins: torch.Tensor | None = None,  # shape (3,)
        aabb_maxs: torch.Tensor | None = None,  # shape (3,)

        # --- MLP ---
        output_size: int = 10,
        hidden_layers: list[int] = [256, 256, 256, 256],
        dropout: float = 0.1,
        learning_rate: float = 1e-3,

        # --- Bottleneck ---
        enable_bottleneck: bool = True,
        bottleneck_dim: int = 4,
        use_bottleneck_bn: bool = False,
        use_bottleneck_loss: bool = True,
        bottleneck_loss_weight: float = 0.1,
        use_gumbel_softmax: bool = False,
        gumbel_epochs: int = 10,
        gumbel_tau: float = 1.0,
        use_usage_loss: bool = False,
        bottleneck_b_usage: float = 1.0,

        # --- Debug ---
        features_in : Optional[List] = None 
    ):
        super().__init__()
        self.save_hyperparameters(ignore=["aabb_mins", "aabb_maxs"])

        # ---- HashGrid (uczalny) ----
        self.pe = HashEncoding(
            num_levels=num_levels,
            min_res=min_res,
            max_res=max_res,
            log2_hashmap_size=log2_hashmap_size,
            features_per_level=features_per_level,
            implementation=implementation,
            interpolation=interpolation,
        )

        if aabb_mins is None or aabb_maxs is None:
            aabb_mins = torch.zeros(3, dtype=torch.float32)
            aabb_maxs = torch.ones(3, dtype=torch.float32)
        self.register_buffer("aabb_mins", aabb_mins.reshape(1, 3))
        self.register_buffer("aabb_maxs", aabb_maxs.reshape(1, 3))

        in_dim = num_levels * features_per_level
        layers = []
        for hidden_dim in hidden_layers:
            layers += [
                nn.Linear(in_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(inplace=True),
            ]
            if dropout and dropout > 0:
                layers.append(nn.Dropout(dropout))
            in_dim = hidden_dim
        self.encoder = nn.Sequential(*layers)

        self.enable_bottleneck = bool(enable_bottleneck)
        if self.enable_bottleneck:
            self.bottleneck = BottleneckBlock(
                in_dim=in_dim,
                bottleneck_dim=bottleneck_dim,
                use_bn=use_bottleneck_bn,
                use_gumbel=use_gumbel_softmax,
                tau=gumbel_tau,
            )
            head_in = bottleneck_dim
        else:
            self.bottleneck = None
            head_in = in_dim
        
        self.output_size = output_size
        self.output_layer = nn.Linear(head_in, output_size)

        self.test_outputs = []
        self.features_in = features_in
        if self.features_in is not None:
            self.features_losses = []
            self.pred_features_values = []
            self.real_features_values = []

    def _to_unit_cube(self, xyz_raw: torch.Tensor) -> torch.Tensor:
        # xyz_raw: (B,3) -> [0,1]^3
        return (xyz_raw - self.aabb_mins) / (
            self.aabb_maxs - self.aabb_mins + 1e-8)

    # ---------- API ----------
    def forward(self, xyz_raw: torch.Tensor, *,
                use_gumbel_override: bool | None = None):
        """
        xyz_raw: (B, 3) in scene units (independent of AABB).
        Returns predictions with shape (B, output_size).
        """

        xyz01 = self._to_unit_cube(xyz_raw)
        feats = self.pe(xyz01)          # (B, num_levels*features_per_level)
        h = self.encoder(feats)

        if self.enable_bottleneck:
            b_out = self.bottleneck(h, use_gumbel_override=use_gumbel_override)
            out = self.output_layer(b_out)
        else:
            b_out = None
            out = self.output_layer(h)

        return out

    @torch.no_grad()
    def extract_bottleneck(self, xyz_raw: torch.Tensor, *, use_gumbel_override: bool | None = None):
        """
        Returns bottleneck activations for the given positions.
        If the bottleneck is disabled, returns None.
        """

        if not self.enable_bottleneck:
            return None
        xyz01 = self._to_unit_cube(xyz_raw)
        feats = self.pe(xyz01)
        h = self.encoder(feats)
        b_out = self.bottleneck(h, use_gumbel_override=use_gumbel_override)
        return b_out

    # ---------- Straty bottlenecku ----------
    def bottleneck_sparsity_loss(self, b_out: torch.Tensor) -> torch.Tensor:
        """
        Encourages a confident (low-entropy) distribution in the bottleneck.
        This value is added to the total loss,
            so lower entropy results in a smaller penalty.
        """
    # b_out już jest rozkładem (softmax/gumbel-softmax)
        probs = b_out.clamp_min(1e-8)
        entropy = -(probs * probs.log()).sum(dim=1)
        return entropy.mean()

    def bottleneck_usage_loss(self, b_out: torch.Tensor) -> torch.Tensor:
        """
        Promotes uniform usage of bottleneck units:
        - For each sample, select the index of the dominant unit.
        - Compute the usage distribution within
        the batch and maximize its entropy.
        """
        dominant_idx = torch.argmax(b_out, dim=1)  # [B]
        counts = torch.bincount(dominant_idx,
                                minlength=self.hparams.bottleneck_dim).float()
        probs = counts / counts.sum().clamp_min(1.0)
        usage_entropy = -torch.sum(probs * torch.log(probs + 1e-8))
        max_entropy = torch.log(torch.tensor(self.hparams.bottleneck_dim,
                                             dtype=torch.float32,
                                             device=b_out.device))
        loss = max_entropy - usage_entropy  # Maximize entropy
        return loss

    def _forward_with_bottleneck_controls(self, xyz_raw: torch.Tensor):
        """
        Used in `shared_step`: manages Gumbel-softmax behavior depending on
        the current epoch and configuration flags.

        Returns:
            preds: Model predictions.
            b_out: Bottleneck output or None if bottleneck is disabled.
            h: Features encoded by the MLP before the bottleneck.
        """
        xyz01 = self._to_unit_cube(xyz_raw)
        feats = self.pe(xyz01)
        h = self.encoder(feats)

        b_out = None
        if self.enable_bottleneck:
            use_gumbel = (self.hparams.use_gumbel_softmax
                          and (self.current_epoch < self.hparams.gumbel_epochs))
            b_out = self.bottleneck(h, use_gumbel_override=use_gumbel)
            preds = self.output_layer(b_out)
        else:
            preds = self.output_layer(h)

        return preds, b_out, h

    def shared_step(self, batch, stage: str):
        """
        Processes a single training/validation/test batch.

        Args:
            batch: A dict containing:
                - "input": xyz_raw, shape (B, 3)
                - "target": y, shape (B, output_size)
                - Optional (test stage): "segment", "raw_position"
            stage: The current stage ("train", "val", or "test").
        """
        xyz_raw = batch["input"]
        y = batch["target"]

        preds, b_out, _ = self._forward_with_bottleneck_controls(xyz_raw)
        mse = F.mse_loss(preds, y)
        total_loss = mse

        if self.features_in is not None:
            with torch.no_grad():
                loss_per_feature = F.mse_loss(preds.T, y.T, reduction='none') # (output_size, B)
                self.features_losses.append(loss_per_feature.mean(dim=1))
                self.pred_features_values.append(preds.T.abs().mean(dim=1))
                self.real_features_values.append(y.T.abs().mean(dim=1))
                for i, feat in enumerate(self.features_in):
                    self.log(f"{feat}_mse", loss_per_feature[i].mean(), on_step=False, on_epoch=True)

        # Losses (if enabled):
        if self.enable_bottleneck and self.hparams.use_bottleneck_loss:
            sparsity = self.bottleneck_sparsity_loss(b_out)
            self.log(f"{stage}_bottleneck_sparsity",
                     sparsity, on_step=False, on_epoch=True)
            total_loss = (total_loss +
                          self.hparams.bottleneck_loss_weight * sparsity)

        if self.enable_bottleneck and self.hparams.use_usage_loss:
            b_usage = self.bottleneck_usage_loss(b_out)
            self.log(f"{stage}_bottleneck_usage",
                     b_usage, on_step=False, on_epoch=True)
            total_loss = total_loss + self.hparams.bottleneck_b_usage * b_usage

        self.log(f"{stage}_mse", mse, on_step=False, on_epoch=True)
        self.log(f"{stage}_loss", total_loss, on_step=False, on_epoch=True)

        if self.enable_bottleneck and stage in {"train", "test"}:
            with torch.no_grad():
                sorted_vals, _ = torch.sort(b_out, descending=True, dim=1)
                dominance = (sorted_vals[:, 0] - sorted_vals[:, 1]).mean()
                self.log(f"{stage}_bottleneck_dominance", dominance, on_step=False, on_epoch=True)

        return total_loss

    def training_step(self, batch, batch_idx):
        return {"loss": self.shared_step(batch, "train")}

    def validation_step(self, batch, batch_idx):
        return {"loss": self.shared_step(batch, "val")}

    def test_step(self, batch, batch_idx):
        xyz_raw = batch["input"]
        y = batch["target"]
        
        preds, b_out, _ = self._forward_with_bottleneck_controls(xyz_raw)
        loss = F.mse_loss(preds, y)
        self.log("test_loss", loss, on_step=False, on_epoch=True)

        if self.enable_bottleneck:
            with torch.no_grad():
                sorted_vals, _ = torch.sort(b_out, descending=True, dim=1)
                dominance = (sorted_vals[:, 0] - sorted_vals[:, 1]).mean()
                self.log("test_bottleneck_dominance", dominance, on_step=False, on_epoch=True)

        with torch.no_grad():
            B = xyz_raw.size(0)
            for i in range(B):
                rec = {
                    "segment": batch.get("segment", torch.tensor([-1]))[i],
                    "target": y[i].detach().cpu().numpy(),
                    "prediction": preds[i].detach().cpu().numpy(),
                }
                if "raw_position" in batch:
                    rec["raw_position"] = batch["raw_position"][i].detach().cpu().numpy()
                if self.enable_bottleneck:
                    rec["bottleneck"] = b_out[i].detach().cpu().numpy()
                self.test_outputs.append(rec)

        return loss

    def configure_optimizers(self):
        opt = torch.optim.Adam(self.parameters(), lr=self.hparams.learning_rate)
        sch = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=5)
        return {
            "optimizer": opt,
            "lr_scheduler": {"scheduler": sch, "monitor": "train_loss", "interval": "epoch", "frequency": 1},
        }

    def on_train_epoch_end(self):
        if self.features_in is not None:
            mean_feature_loss = torch.stack(self.features_losses).mean(dim=0)
            self.features_losses = []
            tensorboard = self.logger.experiment
            figure, ax = plt.subplots(1, 1, figsize=(10, 6))
            ax.bar(self.features_in, mean_feature_loss.cpu().numpy())
            ax.set_xlabel('Variable')
            ax.set_ylabel('Epoch mean loss')
            for label in ax.get_xticklabels():
                label.set_rotation(45)
            # save the plot to a buffer
            buf = io.BytesIO()
            plt.savefig(buf, format='png')
            buf.seek(0)
        
            # convert the buffer to a numpy array for tensorboard
            image = Image.open(buf)
            image_np = np.array(image)
            
            tensorboard.add_image(
                "epoch_mean_feature_loss",
                image_np.transpose((2, 0, 1)), # Transpose to (C, H, W)
                self.current_epoch # Use current_epoch as global step
            )
            
            # close the plot to free up memory
            plt.close(figure)

            figure, ax = plt.subplots(1, 1, figsize=(10, 6))
            bar_width = 0.35
            r1 = np.arange(len(self.features_in))
            r2 = [x + bar_width for x in r1]

            # Create grouped bar chart
            pred_feature_val = torch.stack(self.pred_features_values).mean(dim=0)
            self.pred_features_values = []
            real_feature_val = torch.stack(self.real_features_values).mean(dim=0)
            self.real_features_values = []
            ax.bar(r1, pred_feature_val.cpu().numpy(), color='skyblue', width=bar_width, label='Pred feature')
            ax.bar(r2, real_feature_val.cpu().numpy(), color='lightcoral', width=bar_width, label='Real feature')

            ax.set_xlabel('Feature values')
            ax.set_ylabel('Epoch mean loss')
            ax.set_xticks([x + bar_width/2 for x in r1]) # Set x-axis ticks to the center of the grouped bars
            ax.set_xticklabels(self.features_in) # Use labels from the first set of features
            for label in ax.get_xticklabels():
                label.set_rotation(45)
            ax.legend() # Show legend to differentiate the bars

            buf = io.BytesIO()
            plt.savefig(buf, format='png')
            buf.seek(0)
        
            # convert the buffer to a numpy array for tensorboard
            image = Image.open(buf)
            image_np = np.array(image)
            
            tensorboard.add_image(
                "epoch_abs_feature_values_bar",
                image_np.transpose((2, 0, 1)), # Transpose to (C, H, W)
                self.current_epoch # Use current_epoch as global step
            )
            
            # close the plot to free up memory
            plt.close(figure)


    @rank_zero_only
    def on_test_end(self):
        if not self.test_outputs:
            return

        # 1) Predykcje + pozycje -> output_gaussian.csv (jak w pierwszym modelu)
        rows_pred = []
        for d in self.test_outputs:
            # surowa pozycja (opcjonalna)
            raw_pos = d.get("raw_position", None)
            row = {
                "x": float(raw_pos[0]) if raw_pos is not None else 0.0,
                "y": float(raw_pos[1]) if raw_pos is not None else 0.0,
                "z": float(raw_pos[2]) if raw_pos is not None else 0.0,
                "n_x": 0.0,
                "n_y": 0.0,
                "n_z": 0.0,
            }
            # predykcje nazwane po kolumnach
            pred = d["prediction"]
            cols = getattr(self, "target_columns", [f"y_{i}" for i in range(len(pred))])
            for i, col in enumerate(cols):
                row[col] = float(pred[i])
            rows_pred.append(row)

        df_pred = pd.DataFrame(rows_pred)
        out1 = os.path.join(self.logger.log_dir, "output_gaussian.csv")
        df_pred.to_csv(out1, index=False)
        print(f"Zapisano {out1}")

        # 2) Aktywacje bottlenecku -> test_bottleneck_activations.csv (jak w drugim modelu)
        if self.enable_bottleneck:
            rows_bn = []
            for d in self.test_outputs:
                if "bottleneck" not in d:
                    continue
                row = {
                    "segment": int(d["segment"]) if torch.is_tensor(d["segment"]) else int(d["segment"]),
                }
                for i, v in enumerate(d["bottleneck"]):
                    row[f"bottleneck_{i}"] = float(v)
                rows_bn.append(row)

            if rows_bn:
                df_bn = pd.DataFrame(rows_bn)
                out2 = os.path.join(self.logger.log_dir, "test_bottleneck_activations.csv")
                df_bn.to_csv(out2, index=False)
                print(f"Zapisano {out2}")
        build_gauss_segment(out2,out1,self.logger.log_dir+"/gauss_segment.csv")





def train_model(
    model: pl.LightningModule,
    train_loader,
    val_loader,
    test_loader,
    tensorboard_path: str,
    experiment_name: str = "bottleneck_experiment",
    max_epochs: int = 100,
    patience: int = 10,
    monitor: str = "train_loss",   # <--- domyślnie spójne z configure_optimizers w modelu
    mode: str = "min",
    log_every_n_steps: int = 10,
    ckpt_filename: str = "best",
    save_last: bool = False,
):
    """
    Trenuje i testuje model Lightning:
      - Logger: TensorBoardLogger
      - EarlyStopping: monitoruje `monitor` (domyślnie 'val_loss')
      - ModelCheckpoint: zapisuje najlepszy checkpoint wg `monitor`
      - Zwraca (model, trainer)

    Dodatkowo, jeśli to możliwe, ustawia model.target_columns na podstawie train_loadera.
    """
    logger = TensorBoardLogger(
        save_dir=tensorboard_path,
        name=experiment_name,
        default_hp_metric=False
    )

    early_stop_callback = EarlyStopping(
        monitor=monitor,
        patience=patience,
        verbose=True,
        mode=mode,
    )

    checkpoint_dir = os.path.join(tensorboard_path, experiment_name, "checkpoints")
    checkpoint_callback = ModelCheckpoint(
        monitor=monitor,
        dirpath=checkpoint_dir,
        filename=ckpt_filename,
        save_top_k=1,
        save_last=save_last,
        mode=mode,
    )

    trainer = Trainer(
        logger=logger,
        max_epochs=max_epochs,
        callbacks=[early_stop_callback, checkpoint_callback],
        log_every_n_steps=log_every_n_steps,
        enable_checkpointing=True,
    )

    model.target_columns = train_loader.dataset.dataset.target_columns
    trainer.fit(model, train_dataloaders=train_loader, val_dataloaders=val_loader)
    trainer.test(model, dataloaders=test_loader, ckpt_path="best")

    return model, trainer
