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

from DLTransformer.DataPipeline.RoomOccDataset import RoomOccupancyImputationFactory, RoomOccupancyEnhancement
from DLTransformer.Model.DSSEEstimation import DSSEEstimationImputation
from DLTransformer.Model.DSSEEstimation.DSSEComparison import EstimationRNNModel, EstimationTransformerModel
from DLTransformer.training.RoomOccupationTraining.RoomOccupationImputationTrainingWarp import TrainingWrap
from DLTransformer.utils.config_mods import wipe_channel_wise_dim

"""
This script is used to train the model for the RoomOccupancy project. 
Since Model is same as DSSE project, only training wrap is different which use to calculate the loss and metrics in different way.
Core model is DSSEEstimationModel
"""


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


# def create_dummy_data():
#     t = torch.randn((2, 240, 4, 2))
#     l = torch.randn((2, 240, 4, 2))
#     s = torch.randn((2, 240, 4, 2))
#     c = torch.randn((2, 240, 1, 2))
#     p = torch.randn((2, 240, 2, 2))
#     return [t, l, s, c, p]

def create_dummy_data(data_factory_config):
    import copy
    data_factory_config = copy.deepcopy(data_factory_config)
    # change the batch size to 1
    data_factory_config["batch_size"] = 1
    data_factory = RoomOccupancyImputationFactory(**data_factory_config)
    data_factory.prepare_data()
    data_factory.setup()
    loader = data_factory.train_dataloader()
    # get one batch of input for model to initialize weights
    for x, _ in loader:
        logging.info(f"Length of x: {len(x)}")
        return x


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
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

    args = parser.parse_args()
    model_config, data_config, model_saving_config, data_augment_config = \
        read_configs(args.model_config_path,
                     args.data_config_path,
                     args.model_saving_config_path,
                     args.data_augment_config_path
                     )
    datafactory = RoomOccupancyImputationFactory(**data_config)

    if args.model_type == "LSTM":
        model_config = wipe_channel_wise_dim(model_config, wipe_input_layer=True, wipe_output_layer=True, lstm=True)
        model = EstimationRNNModel(**model_config)
    elif args.model_type == "SHIE-LSTM":
        model_config = wipe_channel_wise_dim(model_config, wipe_input_layer=False, wipe_output_layer=False, lstm=True)
        model = EstimationRNNModel(**model_config)
    elif args.model_type == "RCFT-LSTM":
        model_config = wipe_channel_wise_dim(model_config, wipe_input_layer=True, wipe_output_layer=True, lstm=True)
        model = DSSEEstimationImputation(**model_config)
    elif args.model_type == "SHIE-RCFT-LSTM":
        model_config = wipe_channel_wise_dim(model_config, wipe_input_layer=False, wipe_output_layer=False, lstm=True)
        model = DSSEEstimationImputation(**model_config)
    elif args.model_type == "Transformer":
        model_config = wipe_channel_wise_dim(model_config, wipe_input_layer=True, wipe_output_layer=True)
        model = EstimationTransformerModel(**model_config)
    elif args.model_type == "SHIE-Transformer":
        model_config = wipe_channel_wise_dim(model_config, wipe_input_layer=False, wipe_output_layer=False)
        model = EstimationTransformerModel(**model_config)
    elif args.model_type == "RCFT-Transformer":
        model_config = wipe_channel_wise_dim(model_config, wipe_input_layer=True, wipe_output_layer=True)
        model = DSSEEstimationImputation(**model_config)
    elif args.model_type == "SHIE-RCFT-Transformer":
        model = DSSEEstimationImputation(**model_config)
    else:
        raise ValueError("Model Type not found")

    logging.info(f"Model Created, about to feed data")
    y_ret = model(create_dummy_data(data_config))
    # convert y_ret to list of shape
    logging.info(f"Data: {[y.shape for y in y_ret]}")
    logging.info(f"Model Created, data fed")
    wrap = TrainingWrap(model=model,
                        lr=1e-5,
                        step_reduce=180,
                        step_gamma=0.1)
    logging.info(f"Wrap Created")
    run_path = model_saving_config["run_path"] / args.model_type
    datafactory.update_transform(RoomOccupancyEnhancement(**data_augment_config))
    wandb_logger = WandbLogger(name=str(args.model_type),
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
    )
    logging.info(f"Trainer Created, about to train...")
    trainer.fit(wrap, datamodule=datafactory)
    logging.info(f"Training Done, about to save model ...")

    saving_path = model_saving_config["model_saving_path"] / args.model_type

    saving_path.mkdir(parents=True, exist_ok=True)
    save_model(model=model, filename=str(saving_path / 'model_estimator.safetensors'))
    with open(saving_path / 'model_config.msgpack', 'wb') as f:
        m.pack(model_config, f)
    wandb.finish()
