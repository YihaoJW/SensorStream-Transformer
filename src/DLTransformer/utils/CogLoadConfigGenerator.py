from argparse import ArgumentParser
from pathlib import Path
from typing import Union, Dict

import yaml

from ..Model import AdvancedEmbeddingLayer
from ..Model.AttentionModels import Decoder
from ..Model.CogLoadEstimation import CogLoadEstimationModel


def save_yaml(data: Union[CogLoadEstimationModel.CogLoadEstimationModelConfig, Dict], path: Path):
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        yaml.dump(data, f, default_flow_style=False)
    print(f"Saved to {path}")


def main(run_path: Path, model_saving_path: Path, msgpack_path: Path,
         model_config_path: Path, model_saving_config_path: Path, data_config_path: Path):
    model_config = CogLoadEstimationModel.CogLoadEstimationModelConfig(
        decoder_config=Decoder.DecoderConfig(
            embed_dim=256,
            num_heads=4,
            d_ff=512,
            dropout=0.1,
            attn_dropout=0.0,
            modules_count=4,
            query_ratio=2,
            attn_embed_dim=128,
            ffn_qk_size=128,
            ffn_heads=4,
            activation_type="gelu"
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
                channel_wised_embed_dim=8
            ),
            AdvancedEmbeddingLayer.AdvancedEmbeddingLayerConfig(
                feature_embed_dim=256,
                channel_wised_embed_dim=8
            )
        ],
        num_decoders=6,
        num_combined=2,
        output_dim=1
    )

    model_saving_config = {
        "run_path": str(run_path),
        "model_saving_path": str(model_saving_path)
    }

    data_config = {
        "msgpack_path": str(msgpack_path),
        "batch_size": 16,
    }

    save_yaml(model_config, model_config_path)
    save_yaml(model_saving_config, model_saving_config_path)
    save_yaml(data_config, data_config_path)


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--run_path", type=str, required=True)
    parser.add_argument("--model_saving_path", type=str, required=True)
    parser.add_argument("--train_msgpack_path", type=str, required=True)
    parser.add_argument("--val_msgpack_path", type=str, required=True)
    parser.add_argument("--model_config_path", type=str, required=True)
    parser.add_argument("--model_saving_config_path", type=str, required=True)
    parser.add_argument("--data_config_path", type=str, required=True)
    args = parser.parse_args()
    main(Path(args.run_path), Path(args.model_saving_path), Path(args.msgpack_path),
         Path(args.model_config_path), Path(args.model_saving_config_path), Path(args.data_config_path))
