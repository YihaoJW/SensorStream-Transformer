import logging
from argparse import ArgumentParser
from pathlib import Path
from typing import Union

import lightning as L
import msgpack_numpy as m
import wandb
from lightning.pytorch.loggers import WandbLogger
from safetensors.torch import save_model
from yaml import safe_load

from DLTransformer.DataPipeline.DSSEDataset import DSSEDataFactory, DSSEEnhancement
from DLTransformer.Model.DSSEEstimation import DSSEEstimationModel
from DLTransformer.Model.DSSEEstimation.DSSEComparison import EstimationRNNModel, EstimationTransformerModel
from DLTransformer.training.DSSETraining.DSSETrainingWrap import DSSETrainingWrap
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


def create_dummy_data(data_factory_config):
    import copy
    data_factory_config = copy.deepcopy(data_factory_config)
    # change the batch size to 1
    data_factory_config["batch_size"] = 1
    data_factory = DSSEDataFactory(**data_factory_config)
    data_factory.prepare_data()
    data_factory.setup()
    loader = data_factory.train_dataloader()
    # get one batch of input for model to initialize weights
    for x, _ in loader:
        return x


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--model_config_path", type=str, required=True)
    parser.add_argument("--data_config_path", type=str, required=True)
    parser.add_argument("--model_saving_config_path", type=str, required=True)
    parser.add_argument("--data_augment_config_path", type=str, required=True)
    parser.add_argument("--dataset", choices=["small", "large"], type=str, required=True)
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
    parser.add_argument("--modalities_scale", action="store_true")
    parser.add_argument("--shie_ratio", type=int, default=None)
    parser.add_argument("--num_layer_ratio", type=int, default=None)
    args = parser.parse_args()
    # set log level info
    logging.basicConfig(level=logging.INFO)
    model_config, data_config, model_saving_config, data_augment_config = \
        read_configs(args.model_config_path,
                     args.data_config_path,
                     args.model_saving_config_path,
                     args.data_augment_config_path
                     )
    datafactory = DSSEDataFactory(**data_config)
    model_tags = list(args.model_type.split("-"))

    if args.shie_ratio is not None:
        for input_layer in model_config["x_embeds"]:
            input_layer["channel_wised_embed_dim"] = int(
                input_layer["channel_wised_embed_dim"] * (2 ** args.shie_ratio))
        if "output_layers" in model_config:
            for output_layer in model_config["output_layers"]:
                output_layer["channel_wised_dim"] = int(output_layer["channel_wised_dim"] * (2 ** args.shie_ratio))
        exp_name = f"{args.model_type}-{args.shie_ratio}"
        model_tags.append(f"SHIE-{args.shie_ratio}")
    elif args.num_layer_ratio is not None:
        model_config["num_decoders"] = int(model_config["num_decoders"] * (2 ** args.num_layer_ratio))
        exp_name = f"{args.model_type}-{args.num_layer_ratio}"
        model_tags.append(f"NumLayer-{args.num_layer_ratio}")
    else:
        exp_name = str(args.model_type)
    mod_scale = args.modalities_scale
    if args.model_type == "LSTM":
        model_config = wipe_channel_wise_dim(model_config, wipe_input_layer=True, wipe_output_layer=True, lstm=True,
                                             scale_on_modalities=mod_scale)
        model = EstimationRNNModel(**model_config)
    elif args.model_type == "SHIE-LSTM":
        model_config = wipe_channel_wise_dim(model_config, wipe_input_layer=False, wipe_output_layer=False, lstm=True,
                                             scale_on_modalities=mod_scale)
        model = EstimationRNNModel(**model_config)
    elif args.model_type == "RCFT-LSTM":
        model_config = wipe_channel_wise_dim(model_config, wipe_input_layer=True, wipe_output_layer=True, lstm=True,
                                             scale_on_modalities=mod_scale)
        model = DSSEEstimationModel(**model_config)
    elif args.model_type == "SHIE-RCFT-LSTM":
        model_config = wipe_channel_wise_dim(model_config, wipe_input_layer=False, wipe_output_layer=False, lstm=True,
                                             scale_on_modalities=mod_scale)
        model = DSSEEstimationModel(**model_config)
    elif args.model_type == "Transformer":
        model_config = wipe_channel_wise_dim(model_config, wipe_input_layer=True, wipe_output_layer=True,
                                             scale_on_modalities=mod_scale)
        model = EstimationTransformerModel(**model_config)
    elif args.model_type == "SHIE-Transformer":
        model_config = wipe_channel_wise_dim(model_config, wipe_input_layer=False, wipe_output_layer=False,
                                             scale_on_modalities=mod_scale)
        model = EstimationTransformerModel(**model_config)
    elif args.model_type == "RCFT-Transformer":
        model_config = wipe_channel_wise_dim(model_config, wipe_input_layer=True, wipe_output_layer=True,
                                             scale_on_modalities=mod_scale)
        model = DSSEEstimationModel(**model_config)
    elif args.model_type == "SHIE-RCFT-Transformer":
        model = DSSEEstimationModel(**model_config)
    else:
        raise ValueError("Model Type not found")

    model(create_dummy_data(data_config))
    logging.info(f"Model Created, data fed")
    wrap = DSSETrainingWrap(model=model,
                            lr=1e-5,
                            step_reduce=180,
                            step_gamma=0.1)
    logging.info(f"Wrap Created")
    run_path = model_saving_config["run_path"] / args.model_type
    datafactory.update_transform(DSSEEnhancement(**data_augment_config))
    wandb_logger = WandbLogger(name=exp_name,
                               group=f"{args.model_type}",
                               project=args.project_name,
                               save_dir=run_path / "wandb-logs",
                               tags=model_tags,
                               log_model=False)
    trainer = L.Trainer(
        max_epochs=400,
        logger=wandb_logger,
        log_every_n_steps=1,
        default_root_dir=run_path / "lightning_logs",
        enable_checkpointing=True,
        enable_progress_bar=True,
    )
    logging.info(f"Trainer Created, about to train...")
    trainer.fit(wrap, datamodule=datafactory)
    logging.info(f"Training Done, about to save model ...")

    saving_path = model_saving_config["model_saving_path"] / exp_name

    saving_path.mkdir(parents=True, exist_ok=True)
    save_model(model=model, filename=str(saving_path / 'model_estimator.safetensors'))
    with open(saving_path / 'model_config.msgpack', 'wb') as f:
        m.pack(model_config, f)
    wandb.finish()
