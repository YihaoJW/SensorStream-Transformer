from argparse import ArgumentParser
from pathlib import Path
from typing import Union, Dict

import yaml

from ..DataPipeline.DatasetTransformation import DictRandomEnhancement
from ..Model import AdvancedEmbeddingLayer, AdvancedOutputLayer
from ..Model.AttentionModels import Decoder
from ..Model.DSSEEstimation import DSSEEstimationModel


def save_yaml(data: Union[DSSEEstimationModel.DSSEEstimationModelConfig, Dict], path: Path):
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        yaml.safe_dump(data, f, default_flow_style=False)
    print(f"Saved to {path}")


def main(run_path: Path, model_saving_path: Path, model_config_path: Path, data_config_path: Path,
         model_saving_config_path: Path, data_augment_config_path: Path,
         room_occ_csvs_dir: Path):
    model_config = DSSEEstimationModel.DSSEEstimationModelConfig(
        decoder_config=Decoder.DecoderConfig(
            embed_dim=256,
            num_heads=4,
            d_ff=512,
            dropout=0.1,
            attn_dropout=0.1,
            modules_count=5,  # modules_count need to equal to number of embeddings
            query_ratio=2,
            attn_embed_dim=128,
            ffn_qk_size=128,
            ffn_heads=4
        ),
        x_embeds=[
            AdvancedEmbeddingLayer.AdvancedEmbeddingLayerConfig(
                feature_embed_dim=256,
                channel_wised_embed_dim=16
            ),
            AdvancedEmbeddingLayer.AdvancedEmbeddingLayerConfig(
                feature_embed_dim=256,
                channel_wised_embed_dim=8
            ),
            AdvancedEmbeddingLayer.AdvancedEmbeddingLayerConfig(
                feature_embed_dim=256,
                channel_wised_embed_dim=16
            ),
            AdvancedEmbeddingLayer.AdvancedEmbeddingLayerConfig(
                feature_embed_dim=256,
                channel_wised_embed_dim=16
            ),
            AdvancedEmbeddingLayer.AdvancedEmbeddingLayerConfig(
                feature_embed_dim=256,
                channel_wised_embed_dim=16
            ),
        ],
        num_decoders=6,
        num_combined=2,
        output_layers=[AdvancedOutputLayer.AdvancedOutputLayerConfig(
            output_dim=240,
            output_sub_dim=2,
            channel_wised_dim=73
        )]
    )

    model_saving_config = {
        "run_path": str(run_path),
        "model_saving_path": str(model_saving_path)
    }

    data_config = {
        "room_occ_csvs_dir": str(room_occ_csvs_dir),
        "input_features": ["Temp", "Light", "Sound", "CO2", "PIR"],
    }

    augment_config = DictRandomEnhancement.RandomEnhancementConfig(
        augment_ratio=0.5,
        mask_enable_prob=0.6,
        mask_ratio=0.1,
        additional_noise_enable_prob=0.8,
        additional_noise_prob=0.8,
        noise_strength=0.01,
        abnormal_noise_enable_prob=0.25,
        abnormal_noise_strength=0.1,
        abnormal_noise_prob=0.1,
        static_offset=0,
        kernel_sz=5
    )

    save_yaml(model_config, model_config_path)
    save_yaml(model_saving_config, model_saving_config_path)
    save_yaml(data_config, data_config_path)
    save_yaml(augment_config, data_augment_config_path)


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--run_path", type=str, required=True)
    parser.add_argument("--model_saving_path", type=str, required=True)
    parser.add_argument("--model_config_path", type=str, required=True)
    parser.add_argument("--data_config_path", type=str, required=True)
    parser.add_argument("--model_saving_config_path", type=str, required=True)
    parser.add_argument("--data_augment_config_path", type=str, required=True)

    # dynamic for different data
    parser.add_argument("--room_occ_csvs_dir", type=str, required=True)

    args = parser.parse_args()
    main(
        run_path=Path(args.run_path),
        model_saving_path=Path(args.model_saving_path),
        model_config_path=Path(args.model_config_path),
        data_config_path=Path(args.data_config_path),
        model_saving_config_path=Path(args.model_saving_config_path),
        data_augment_config_path=Path(args.data_augment_config_path),
        room_occ_csvs_dir=Path(args.room_occ_csvs_dir)
    )
