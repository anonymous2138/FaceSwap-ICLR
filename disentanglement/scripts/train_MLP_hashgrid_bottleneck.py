import os
import argparse
import yaml
import torch

from disentanglement.model.MLP_hashgrid_bottleneck import HashGridBottleneckMLP, train_model
from disentanglement.model.dataset import (
    create_dataloaders,
    DummyPositionalEncoder,
)

ZERO_ORDER = ["f_dc_0", "f_dc_1", "f_dc_2"]
FIRST_ORDER = [
    "f_rest_0", "f_rest_1", "f_rest_2", "f_rest_3", "f_rest_4",
    "f_rest_5", "f_rest_6", "f_rest_7", "f_rest_8",
]
SECOND_ORDER = [
    "f_rest_9", "f_rest_10", "f_rest_11", "f_rest_12", "f_rest_13",
    "f_rest_14", "f_rest_15", "f_rest_16", "f_rest_17", "f_rest_18", "f_rest_19",
    "f_rest_20", "f_rest_21", "f_rest_22", "f_rest_23",
]
THIRD_ORDER = [
    "f_rest_24", "f_rest_25", "f_rest_26", "f_rest_27", "f_rest_28", "f_rest_29", "f_rest_30", "f_rest_31",
    "f_rest_32", "f_rest_33", "f_rest_34", "f_rest_35", "f_rest_36", "f_rest_37",
    "f_rest_38", "f_rest_39", "f_rest_40", "f_rest_41", "f_rest_42", "f_rest_43", "f_rest_44",
]
SCALE = ["scale_0", "scale_1", "scale_2"]
ROTATION = ["rot_0", "rot_1", "rot_2", "rot_3"]

FEATURES_IN = {
    "ALL": [*ZERO_ORDER, *FIRST_ORDER, *SECOND_ORDER, *THIRD_ORDER, "opacity", *SCALE, *ROTATION],
}

HARD_MONITOR = "train_loss"
HARD_MODE = "min"
HARD_VAL_RATIO = 0.0
HARD_STRATIFY_BY_SEGMENT = False
HARD_FEAT_SET = "ALL"  


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train HashGridBottleneckMLP using a YAML config."
    )
    parser.add_argument(
        "--config",
        default="disentanglement/configs/segmentation_network.yaml",
        help="Path to YAML config file.",
    )
    return parser.parse_args()


def load_config(path):
    with open(path, "r") as f:
        return yaml.safe_load(f)


def main():
    args = parse_args()
    cfg = load_config(args.config)

    # --- Read from config ---
    avatar_id = str(cfg["avatar_id"])
    path_to_csv_original = cfg["path_to_csv_original"]

    hidden_layers = list(cfg["hidden_layers"])
    bottleneck_size = int(cfg["bottleneck_size"])

    use_bottleneck_loss = bool(cfg["use_bottleneck_loss"])
    use_usage_loss = bool(cfg["use_usage_loss"])
    use_bottleneck_bn = bool(cfg["use_bottleneck_bn"])
    max_res = int(cfg["max_res"])
    use_gumbel_softmax = bool(cfg["use_gumbel_softmax"])
    bottleneck_loss_weight = float(cfg["bottleneck_loss_weight"])

    dropout = float(cfg["dropout"])
    learning_rate = float(cfg["learning_rate"])
    enable_bottleneck = bool(cfg["enable_bottleneck"])

    num_levels = int(cfg["num_levels"])
    min_res = int(cfg["min_res"])
    log2_hashmap_size = int(cfg["log2_hashmap_size"])
    features_per_level = int(cfg["features_per_level"])
    implementation = str(cfg["implementation"])
    interpolation = cfg.get("interpolation", None)  
    aabb_mins = cfg.get("aabb_mins", None)          
    aabb_maxs = cfg.get("aabb_maxs", None)          
    gumbel_tau = float(cfg["gumbel_tau"])

    batch_size = int(cfg["batch_size"])
    max_epochs = int(cfg["max_epochs"])
    patience = int(cfg["patience"])

    tensorboard_path = cfg["tensorboard_path"]
    experiment_name = cfg.get(
        "experiment_name",
        f"{avatar_id}/{HARD_FEAT_SET}/{bottleneck_size}/{len(hidden_layers)}",
    )

    os.makedirs(tensorboard_path, exist_ok=True)

    positional_encoder = DummyPositionalEncoder(3)

    train_loader, val_loader, test_loader = create_dataloaders(
        csv_path=path_to_csv_original,
        encoder=positional_encoder,
        batch_size=batch_size,
        val_ratio=HARD_VAL_RATIO,
        stratify_by_segment=HARD_STRATIFY_BY_SEGMENT,
        features_included=FEATURES_IN[HARD_FEAT_SET],
    )

    # Model
    model = HashGridBottleneckMLP(
        num_levels=num_levels,
        min_res=min_res,
        max_res=max_res,
        log2_hashmap_size=log2_hashmap_size,
        features_per_level=features_per_level,
        implementation=implementation,
        interpolation=interpolation,
        aabb_mins=aabb_mins,
        aabb_maxs=aabb_maxs,
        output_size=len(FEATURES_IN[HARD_FEAT_SET]),
        hidden_layers=hidden_layers,
        dropout=dropout,
        learning_rate=learning_rate,
        enable_bottleneck=enable_bottleneck,
        bottleneck_dim=bottleneck_size,
        use_bottleneck_bn=use_bottleneck_bn,
        use_bottleneck_loss=use_bottleneck_loss,
        bottleneck_loss_weight=bottleneck_loss_weight,
        use_gumbel_softmax=use_gumbel_softmax,
        gumbel_epochs=30,  
        gumbel_tau=gumbel_tau,
        use_usage_loss=use_usage_loss,
        bottleneck_b_usage=1.0,  
        features_in=FEATURES_IN[HARD_FEAT_SET],
    )

    # Train
    model, trainer = train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        tensorboard_path=tensorboard_path,
        experiment_name=experiment_name,
        max_epochs=max_epochs,
        patience=patience,
        monitor=HARD_MONITOR,   
        mode=HARD_MODE,         
    )


if __name__ == "__main__":
    main()
