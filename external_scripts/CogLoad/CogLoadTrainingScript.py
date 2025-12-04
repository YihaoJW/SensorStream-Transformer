import logging
from argparse import ArgumentParser
from pathlib import Path
from typing import Union

import lightning as L
import msgpack_numpy as m
import torch
import wandb
from lightning.pytorch.callbacks import LearningRateMonitor
from lightning.pytorch.loggers import WandbLogger
from safetensors.torch import save_model
from yaml import safe_load

from DLTransformer.DataPipeline.CogLoadDataset import CogLoadDataFactory, CogLoadDataEnhancement
from DLTransformer.Model.CogLoadEstimation import CogLoadEstimationModel
from DLTransformer.Model.CogLoadEstimation.CogLoadComparison import EstimationRNNModel, EstimationTransformerModel
from DLTransformer.training.CogLoadTraining.CogLoadTrainingWrap import CogLoadTrainingWrap
from DLTransformer.utils.config_mods import wipe_channel_wise_dim


def convert_to_paths(data):
    if isinstance(data, dict):
        return {key: convert_to_paths(value) for key, value in data.items()}
    elif isinstance(data, list):
        return [convert_to_paths(item) for item in data]
    elif isinstance(data, str):
        try:
            potential_path = Path(data)
            if potential_path.exists() or potential_path.is_absolute():
                return potential_path
        except:
            pass
    return data


def read_yaml(path: Union[Path, str]):
    config_path = Path(path).expanduser()
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found at {config_path}")
    with open(path, "r") as f:
        config = safe_load(f)
    return config


def read_configs(model_config_path: str,
                 data_config_path: str,
                 model_saving_config_path: str,
                 data_augment_config_path: str):
    model_config = read_yaml(model_config_path)
    data_config = read_yaml(data_config_path)
    model_saving_config = read_yaml(model_saving_config_path)
    data_augment_config = read_yaml(data_augment_config_path)
    return model_config, convert_to_paths(data_config), convert_to_paths(model_saving_config), data_augment_config


def create_dummy_data():
    acc = torch.randn((2, 10, 8, 4))
    ppg = torch.randn((2, 10, 16, 2))
    temp = torch.randn((2, 10, 1, 2))
    eda = torch.randn((2, 10, 1, 2))
    return [acc, ppg, temp, eda]


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--model_config_path", type=str, required=True)
    parser.add_argument("--data_config_path", type=str, required=True)
    parser.add_argument("--model_saving_config_path", type=str, required=True)
    parser.add_argument("--data_augment_config_path", type=str, required=True)
    parser.add_argument(
        "--project_name",
        type=str,
        required=False,
        default="anonymous-project",
        help="Weights & Biases project name to log under; defaults to an anonymous placeholder",
    )
    parser.add_argument("--model_type",
                        choices=[
                            "LSTM",
                            "SHIE-LSTM",
                            "RCFT-LSTM",
                            "SHIE-RCFT-LSTM",
                            "Transformer",
                            "SHIE-Transformer",
                            "RCFT-Transformer",
                            "SHIE-RCFT-Transformer"
                        ],
                        type=str,
                        required=True
                        )
    # add fold, with default 0
    parser.add_argument("--fold", type=int, default=0)

    args = parser.parse_args()
    # set log level info
    logging.basicConfig(level=logging.INFO)
    model_config, data_config, model_saving_config, data_augment_config = \
        read_configs(args.model_config_path,
                     args.data_config_path,
                     args.model_saving_config_path,
                     args.data_augment_config_path
                     )
    datafactory = CogLoadDataFactory(**data_config, fold=args.fold)

    if args.model_type == "LSTM":
        model_config = wipe_channel_wise_dim(model_config, wipe_input_layer=True, wipe_output_layer=True, lstm=True)
        model = EstimationRNNModel(**model_config)
    elif args.model_type == "SHIE-LSTM":
        model_config = wipe_channel_wise_dim(model_config, wipe_input_layer=False, wipe_output_layer=False, lstm=True)
        model = EstimationRNNModel(**model_config)
    elif args.model_type == "RCFT-LSTM":
        model_config = wipe_channel_wise_dim(model_config, wipe_input_layer=True, wipe_output_layer=True, lstm=True)
        model = CogLoadEstimationModel(**model_config)
    elif args.model_type == "SHIE-RCFT-LSTM":
        model_config = wipe_channel_wise_dim(model_config, wipe_input_layer=False, wipe_output_layer=False, lstm=True)
        model = CogLoadEstimationModel(**model_config)
    elif args.model_type == "Transformer":
        model_config = wipe_channel_wise_dim(model_config, wipe_input_layer=True, wipe_output_layer=True)
        model = EstimationTransformerModel(**model_config)
    elif args.model_type == "SHIE-Transformer":
        model_config = wipe_channel_wise_dim(model_config, wipe_input_layer=False, wipe_output_layer=False)
        model = EstimationTransformerModel(**model_config)
    elif args.model_type == "RCFT-Transformer":
        model_config = wipe_channel_wise_dim(model_config, wipe_input_layer=True, wipe_output_layer=True)
        model = CogLoadEstimationModel(**model_config)
    elif args.model_type == "SHIE-RCFT-Transformer":
        model = CogLoadEstimationModel(**model_config)
    else:
        raise ValueError("Model Type not found")

    data_name = Path(data_config["msgpack_path"]).stem
    model(create_dummy_data())
    logging.info(f"Model Created, data fed")
    wrap = CogLoadTrainingWrap(model=model,
                               lr=1e-5,
                               step_reduce=190,
                               step_gamma=0.1,
                               max_epoch=400)
    logging.info(f"Wrap Created")
    run_path = model_saving_config["run_path"] / args.model_type / f"fold_{args.fold}"
    datafactory.update_transform(CogLoadDataEnhancement(**data_augment_config))
    wandb_logger = WandbLogger(name=f"{args.model_type}_data_{data_name}_fold_{args.fold}",
                               group=f"{args.model_type}_data_{data_name}_fold",
                               tags=[args.model_type, data_name, f"fold_{args.fold}"],
                               project=args.project_name,
                               save_dir=run_path / "wandb-logs",
                               log_model=False)
    trainer = L.Trainer(
        max_epochs=400,
        logger=wandb_logger,
        log_every_n_steps=1,
        default_root_dir=run_path / "lightning_logs",
        enable_checkpointing=True,
        enable_progress_bar=True,
        #        use_distributed_sampler=True,
        callbacks=[LearningRateMonitor(logging_interval='epoch')],
    )
    logging.info(f"Trainer Created, about to train...")
    trainer.fit(wrap, datamodule=datafactory)
    logging.info(f"Training Done, about to save model ...")
    saving_path = model_saving_config["model_saving_path"] / args.model_type / f"fold_{args.fold}"
    saving_path.mkdir(parents=True, exist_ok=True)
    save_model(model=model, filename=str(saving_path / 'model_estimator.safetensors'))
    with open(saving_path / 'model_config.msgpack', 'wb') as f:
        m.pack(model_config, f)
    wandb.finish()
