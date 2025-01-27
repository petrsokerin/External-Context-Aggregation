"""Main pooling learning script."""

# from pathlib import Path
from typing import Union

# import numpy as np
# import pandas as pd
# import torch
from torch import nn
from torch.utils.data import Dataset
from hydra.utils import instantiate
from ptls.frames import PtlsDataModule
from pytorch_lightning import Trainer, seed_everything
from pytorch_lightning.utilities.model_helpers import is_overridden
from omegaconf import DictConfig

# from src.local_validation.local_validation_model import LocalValidationModelBase
# from src.preprocessing import preprocess
# from src.datasets.coles import CustomColesDataset
from src.modules.coles import CustomCoLES
# from src.pooling import PoolingModel
from src.utils.create_trainer import create_trainer
from src.modules import Cotic, CustomCoLES, TS2Vec, VanillaAE
from src.utils.logging_utils import get_logger

logger = get_logger(name=__name__)


def learn_pooling(
    data: tuple[list[dict], list[dict], list[dict]],
    pooling_model: nn.Module = None, 
    cfg: DictConfig = "master", 
    seed: int = 42, 
    validate: bool = False, 
    freeze_pooling_training: bool = True
): 

    backbone_cfg=cfg["backbone"]
    seed_everything(seed)

    # data
    logger.info("Data preprocessing...")
    train, val, test = data

    train_data: Dataset = instantiate(
        backbone_cfg["dataset"], data=train, deterministic=False
    )
    val_data: Dataset = instantiate(
        backbone_cfg["dataset"], data=val, deterministic=True
    )
    test_data: Dataset = instantiate(
        backbone_cfg["dataset"], data=test, deterministic=True
    )

    if not validate:
        val_data = None
    datamodule: PtlsDataModule = instantiate(
        backbone_cfg["datamodule"],
        train_data=train_data,
        valid_data=val_data,
        test_data=test_data,
    )

    logger.info("Module creating...")
    # module (default)
    module_args = {}
    module_args["encoder"] = backbone_cfg["encoder"]
    if pooling_model is not None:
        backbone_cfg["encoder"]["hidden_size"] = pooling_model.embedding_size
    if "decoder" in backbone_cfg:
        logger.info(backbone_cfg["decoder"])
        module_args["decoder"] = backbone_cfg["decoder"]

    module: Union[CustomCoLES, VanillaAE, Cotic, TS2Vec] = instantiate(
        backbone_cfg["module"], **module_args, _recursive_=False
    )

    # module (change)
    if pooling_model is not None:
        pooling_model.backbone.is_reduce_sequence = module.encoder.is_reduce_sequence
        module.encoder = pooling_model
        
        if freeze_pooling_training:
            logger.info("Freezing of weights...")
            # module (freeze)
            for m in module.encoder.backbone.modules():
                if isinstance(m, nn.BatchNorm1d):
                    m.track_running_stats = False
                    m.eval()

            for param in module.encoder.backbone.parameters():
                param.requires_grad = False
        else:
            logger.info("Unfreezing of weights...")
            for m in module.encoder.backbone.modules():
                if isinstance(m, nn.BatchNorm1d):
                    m.track_running_stats = True
                    m.train()
            for param in module.encoder.backbone.parameters():
                param.requires_grad = True

        for name, param in module.encoder.named_parameters():
            logger.info(name, param.requires_grad)

    logger.info("Trainer creating...")
    # trainer
    trainer = create_trainer(
        logger=cfg["logger"],
        metric_name=module.metric_name,
        checkpointing=True,
        **backbone_cfg["trainer"],
        
    )

    logger.info("Training...")
    # training 
    try:
        trainer.fit(module, datamodule)
        trainer.validate(module, datamodule)
        if is_overridden("test_step", module):
            trainer.test(module, datamodule)
    except Exception as es:
        logger.info(es)

    return module