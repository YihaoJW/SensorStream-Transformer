from argparse import ArgumentParser
from pathlib import Path
from typing import Dict, Union

import yaml

from ..DataPipeline import RandomEnhancementConfig
from ..Model.AttentionModels import Decoder
from ..Model.DSSEEstimation import DSSEEstimationModel
from ..Model.FeatureEmbeddingLayers import AdvancedEmbeddingLayer, AdvancedOutputLayer


def save_yaml(data: Union[Dict, object], path: Path):
    path = Path(path)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        yaml.dump(data, f, default_flow_style=False)
    print(f"Saved to {path}")


def build_model_config(num_classes: int) -> DSSEEstimationModel.DSSEEstimationModelConfig:
    """
    Build a DSSEEstimationModel config for PAMAP2 dataset following test defaults,
    using the preferred namespaced Config(...) style.
    """
    model_config = DSSEEstimationModel.DSSEEstimationModelConfig(
        decoder_config=Decoder.DecoderConfig(
            embed_dim=256,
            num_heads=2,
            d_ff=512,
            dropout=0.1,
            attn_dropout=0.1,
            modules_count=5,
            query_ratio=2,
            attn_embed_dim=256,
            ffn_qk_size=128,
            activation_type="gelu",
            ffn_heads=2,
        ),
        x_embeds=[
            AdvancedEmbeddingLayer.AdvancedEmbeddingLayerConfig(
                feature_embed_dim=256, channel_wised_embed_dim=2
            ),
            AdvancedEmbeddingLayer.AdvancedEmbeddingLayerConfig(
                feature_embed_dim=256, channel_wised_embed_dim=2
            ),
            AdvancedEmbeddingLayer.AdvancedEmbeddingLayerConfig(
                feature_embed_dim=256, channel_wised_embed_dim=4
            ),
            AdvancedEmbeddingLayer.AdvancedEmbeddingLayerConfig(
                feature_embed_dim=256, channel_wised_embed_dim=4
            ),
            AdvancedEmbeddingLayer.AdvancedEmbeddingLayerConfig(
                feature_embed_dim=256, channel_wised_embed_dim=4
            ),
        ],
        num_decoders=2,
        num_combined=2,
        output_layers=[
            AdvancedOutputLayer.AdvancedOutputLayerConfig(
                output_dim=num_classes,
                output_sub_dim=1,
                channel_wised_dim=2,
            )
        ],
        deep_norm=True,
    )
    return model_config


def build_data_config(load_path: Path,
                      time_steps: int,
                      lag: int,
                      min_eval_lag: int,
                      batch_size: int,
                      train_test_ratio: float) -> Dict:
    return {
        "load_path": str(load_path),
        "time_steps": time_steps,
        "lag": lag,
        "min_eval_lag": min_eval_lag,
        "batch_size": batch_size,
        "train_test_ratio": train_test_ratio,
        "increment": 10,
        "downsample_ratio": 10,
        "imus": [3, 20, 37]
    }


def build_model_saving_config(run_path: Path, model_saving_path: Path) -> Dict:
    return {
        "run_path": str(run_path),
        "model_saving_path": str(model_saving_path),
    }


def main(
        run_path: Path,
        model_saving_path: Path,
        load_path: Path,
        model_config_path: Path,
        model_saving_config_path: Path,
        data_config_path: Path,
        data_augment_config_path: Path,
        num_classes: int,
        time_steps: int,
        lag: int,
        min_eval_lag: int,
        batch_size: int,
        train_test_ratio: float,
):
    model_config = build_model_config(num_classes=num_classes)
    model_saving_config = build_model_saving_config(run_path=run_path, model_saving_path=model_saving_path)
    data_config = build_data_config(
        load_path=load_path,
        time_steps=time_steps,
        lag=lag,
        min_eval_lag=min_eval_lag,
        batch_size=batch_size,
        train_test_ratio=train_test_ratio,
    )
    data_augment_config = RandomEnhancementConfig(
        augment_ratio=0.5,
        mask_enable_prob=0.6,
        mask_ratio=0.05,
        additional_noise_enable_prob=0.5,
        additional_noise_prob=0.5,
        noise_strength=0.01,
        abnormal_noise_enable_prob=0.25,
        abnormal_noise_strength=0.1,
        abnormal_noise_prob=0.1,
        static_offset=0.0,
        kernel_sz=5,
    )

    save_yaml(model_config, model_config_path)
    save_yaml(model_saving_config, model_saving_config_path)
    save_yaml(data_config, data_config_path)
    save_yaml(data_augment_config, data_augment_config_path)


if __name__ == "__main__":
    parser = ArgumentParser(description="Generate config YAMLs for PAMAP2 DSSE training")
    parser.add_argument("--run_path", type=str, required=True, help="Directory for Lightning/Logger runs")
    parser.add_argument("--model_saving_path", type=str, required=True, help="Directory to save trained models")
    parser.add_argument("--load_path", type=str, required=True, help="Directory containing PAMAP2 CSV files")

    parser.add_argument("--model_config_path", type=str, required=True, help="Output YAML path for model config")
    parser.add_argument("--model_saving_config_path", type=str, required=True,
                        help="Output YAML path for saving config")
    parser.add_argument("--data_config_path", type=str, required=True, help="Output YAML path for data config")
    parser.add_argument("--data_augment_config_path", type=str, required=True,
                        help="Output YAML path for data augment config")

    # Optional overrides
    parser.add_argument("--num_classes", type=int, default=18)
    parser.add_argument("--time_steps", type=int, default=50)
    parser.add_argument("--lag", type=int, default=30)
    parser.add_argument("--min_eval_lag", type=int, default=40)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--train_test_ratio", type=float, default=4.0)

    args = parser.parse_args()
    main(
        run_path=Path(args.run_path),
        model_saving_path=Path(args.model_saving_path),
        load_path=Path(args.load_path),
        model_config_path=Path(args.model_config_path),
        model_saving_config_path=Path(args.model_saving_config_path),
        data_config_path=Path(args.data_config_path),
        data_augment_config_path=Path(args.data_augment_config_path),
        num_classes=args.num_classes,
        time_steps=args.time_steps,
        lag=args.lag,
        min_eval_lag=args.min_eval_lag,
        batch_size=args.batch_size,
        train_test_ratio=args.train_test_ratio,
    )
