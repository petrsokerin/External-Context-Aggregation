"""Script for validation pooling strategies"""

import logging
import os
import time

import numpy as np
import torch
from pytorch_lightning.loggers import TensorBoardLogger
from pytorch_lightning import Trainer, seed_everything
from ptls.frames import PtlsDataModule
import hydra
from hydra.utils import instantiate, call
from omegaconf import DictConfig

from src.local_validation.local_validation_model import LocalValidationModelBase
from src.preprocessing import preprocess
from src.pooling import PoolingModel
from src import learn_pooling
from src.global_validation.global_validation_pipeline import embed_data, eval_embeddings
from src.utils.logging_utils import get_logger

logging.basicConfig(level=logging.INFO)
logger = get_logger(name=__name__)

@hydra.main(version_base=None, config_path="config", config_name="pooling_validation.yaml")
def validate_pooling(cfg: DictConfig):
    
    backbone_path = cfg["backbone_checkpoint"] 
    SEED = cfg["seed"]
    seed_everything(SEED)
    cfg_preprop = cfg["preprocessing"]
    cfg_encoder = cfg["backbone"]["encoder"]

    print("-" * 20 + "data preprocessing" + "-" * 20 )
    logger.info("-" * 20 + "data preprocessing" + "-" * 20 )
    train, val, test = preprocess(cfg_preprop)


    print("-" * 20 + "backbone loading" + "-" * 20)
    logger.info("-" * 20 + "backbone loading" + "-" * 20)
    sequence_encoder = instantiate(cfg_encoder, is_reduce_sequence=True)
    sequence_encoder.load_state_dict(torch.load(backbone_path, map_location='cuda:0'))

    print("-" * 20 + "pooling model initialization" + "-" * 20 )
    logger.info("-" * 20 + "pooling model initialization" + "-" * 20 )

    pooling_model = PoolingModel(train_data=train,
                    backbone=sequence_encoder,
                    backbone_embd_size=sequence_encoder.seq_encoder.hidden_size,
                    max_users_in_train_dataloader=cfg["max_users_in_train_dataloader"],
                    pooling_type="mean",
                    min_seq_length=15,
                    max_seq_length=100,
                    max_embs_per_user=500)
    
    for pooling_type in cfg["context_type"]:

        sequence_encoder = instantiate(cfg_encoder, is_reduce_sequence=True)
        sequence_encoder.load_state_dict(torch.load(backbone_path, map_location='cuda:0'))

        pooling_model.update_backbone(sequence_encoder)
    
        print("-" * 20 + pooling_type.upper() + "-" * 20 )
        logger.info("-" * 20 + pooling_type.upper() + "-" * 20 )
        additional_config = dict(cfg["context_type"][pooling_type]["additional_config"]) if cfg["context_type"][pooling_type] else None
        print("-" * 20 + "Set pooling type" + "-" * 20)
        logger.info("-" * 20 + "Set pooling type" + "-" * 20)
        print(additional_config, type(additional_config))
        try: 
            pooling_model.set_pooling_type(pooling_type, additional_config=additional_config)
        except Exception as ex: 
            print(ex)
            
        if pooling_type not in ["mean", "max", "attention", "exp_hawkes", "attention_hawkes"]:
            print("-" * 20 + "Learn pooling" + "-" * 20)
            logger.info("-" * 20 + "Learn pooling" + "-" * 20)
            module = learn_pooling(
                (train, val, test), 
                pooling_model, 
                cfg=cfg.copy(),
                seed=SEED,
                validate=cfg["validate_during_training"],
                freeze_pooling_training=cfg["freeze_pooling_training"]
            )
            pooling_model = module._seq_encoder

        save_dir = os.path.join(cfg['logger']['save_dir'], 'agg')
        print("SAVE DIR", save_dir)
        save_name = "_".join([str(x) for x in[
            cfg['logger']['name'], 
            cfg['exp_name'], 
            cfg['max_users_in_train_dataloader'], 
            cfg['seed'], 
            pooling_type
        ]])
        metric_logger = TensorBoardLogger(save_dir, name=save_name)

        if pooling_type not in ["mean", "max", "attention", "exp_hawkes", "attention_hawkes"]:
            print("-" * 20 + "Learn pooling" + "-" * 20)
            logger.info("-" * 20 + "Learn pooling" + "-" * 20)
            module = learn_pooling(
                (train, val, test), 
                pooling_model, 
                cfg=cfg.copy(),
                seed=SEED,
                validate=cfg["validate_during_training"],
                freeze_pooling_training=cfg["freeze_pooling_training"],
                metric_logger=metric_logger,
            )
            pooling_model = module.encoder
        
        pooling_model.backbone.is_reduce_sequence = True
        print("-" * 20 + "Validation" + "-" * 20)
        logger.info("-" * 20 + "Validation" + "-" * 20)
        
        
        for val_type in cfg["validation"]:
        
            print(f"-------Validation {val_type}-------")
            cfg_validation = cfg["validation"][val_type]
        
            if val_type == "global_target":
                start_time = time.time()
                # get representations of sequences from train + val part
                embeddings, targets = embed_data(pooling_model, train + val, **cfg_validation["embed_data"])
                
                N = len(embeddings)
                indices = np.arange(N)
        
                # get representations of sequences from test part
                embeddings_test, targets_test = embed_data(
                    pooling_model,
                    test,
                    **cfg_validation["embed_data"]
                )

                embed_time = time.time() - start_time
        
                results = []
                # bootstrap sample
                bootstrap_inds = np.random.choice(indices, size=N, replace=True)
                embeddings_train, targets_train = (
                    embeddings[bootstrap_inds],
                    targets[bootstrap_inds],
                )

                start_time = time.time()
                # evaluate trained model
                metrics = eval_embeddings(
                    embeddings_train,
                    targets_train,
                    embeddings_test,
                    targets_test,
                    cfg_validation["model"],
                )


                metrics['val_time'] = time.time() - start_time
                metrics['embed_time'] = embed_time
                metrics = {"GLOBAL_" + key: val for key, val in metrics.items()}
                metric_logger.log_metrics(metrics)
                logger.info(metrics)
        
            else:
                val_trainer = Trainer(**cfg_validation["trainer"], logger=metric_logger)
                                        #accelerator="gpu")
                
                valid_model: LocalValidationModelBase = instantiate(
                cfg_validation["module"],
                    backbone=pooling_model,
                    backbone_embd_size=pooling_model.embedding_size
                )

                if 'global' not in val_type:
                    train_dataset = call(cfg_validation["dataset"], data=train, deterministic=False)
                    val_dataset = call(cfg_validation["dataset"], data=val, deterministic=True)
                    test_dataset = call(cfg_validation["dataset"], data=test, deterministic=True)
                else:
                    train_dataset = call(cfg_validation["dataset"], data=train)
                    val_dataset = call(cfg_validation["dataset"], data=val)
                    test_dataset = call(cfg_validation["dataset"], data=test)
        
                datamodule: PtlsDataModule = instantiate(
                    cfg_validation["datamodule"],
                    train_data=train_dataset,
                    valid_data=val_dataset if cfg["validate_during_validation"] else None,
                    test_data=test_dataset,
                    )
        
                val_trainer.fit(valid_model, datamodule)
                val_trainer.test(valid_model, datamodule)

if __name__ == "__main__":
    validate_pooling()

            