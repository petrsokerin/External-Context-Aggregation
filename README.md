# Looking around you: external information enhances representations for event sequences

## Abstract

Representation learning produces models in different domains, such as store purchases, client transactions, and general people's behaviour. 
However, such models for event sequences usually process each sequence in isolation, ignoring context from ones that co-occur in time.
This limitation is particularly problematic in domains with fast-evolving conditions, like finance and e-commerce, or when certain sequences lack recent events.

We develop a method that aggregates information from multiple user representations, augmenting a specific user for a scenario of multiple co-occurring event sequences, achieving better quality than processing each sequence independently.
Our study considers diverse aggregation approaches, ranging from simple pooling techniques to Learnable attention aggregation, that can highlight more complex information flow among other users.
The proposed methods operate on top of an existing encoder and support its efficient fine-tuning. 
Across nine diverse event sequence datasets (finance, e-commerce, entertainment, etc.) and downstream tasks, Learnable attention improves metric scores, both with and without fine-tuning, while mean pooling yields a smaller but still significant gain. 

## Data

Open transactional datasets are available [online](https://drive.google.com/drive/folders/1VFGL6ZOtnP7ErPyVlmQv62NJTXUs8ekY?usp=sharing). Folder `raw/` contains the datasets in their initial formats, and the final .parquet files we use are stored in the `preprocessed/` folder. To reproduce the experiments, download the `preprocessed/` folder and put it into the `data/` directory.

Note that you can experiment with custom datasets. To do so, you should prepare a dataframe with transaction records containing columns `'user_id'`, `'amount'`, `'timestamp'`, `'mcc_code'`, `'global_target'`, and, optionally, `'local_target'` and save it as a .parquet file.

## Environment

To reproduce the experiments from the paper, please build and run the docker container using files from `docker_scripts/`. In particular, you should:

1. Clone this repository locally;
2. Fill in the `credentials` file with your user ID;
3. Run the following commands in the terminal:
  ```console
  foo@bar:~/transactions_gen_models/docker_scripts$ bash build_image
  foo@bar:~/transactions_gen_models/docker_scripts$ bash launch_container
  ```

## Reproducing the paper experiments
The reproduction pipeline follows four steps: (1) prepare the dataset for either the classification or the RecSys pipeline; (2) pretrain the baseline encoder and export internal representations; (3) train the external aggregation module, either with a frozen encoder or with fine-tuning; (4) run the downstream evaluation protocol and aggregate results across three runs. Classification experiments use global and local validation, while RecSys experiments use the SASRec-based next-item ranking protocol.

### Practical run map

The repository structure corresponding to the experimental protocol from `RESULTS` -> `A. EVALUATION PROTOCOLS` in the paper is summarized below.

1. `main.py` — data preprocessing, optional backbone pretraining, and validation according to the Hydra configuration.
2. `validating_pooling.py` — load a checkpointed backbone, evaluate aggregation variants, and report global and local metrics for the classification pipeline with external context.
3. `recsys/main.py` — SASRec training with optional external aggregation for next-item ranking.
4. Multiple runs can be launched via Hydra multirun (`hydra.sweeper.params` in the YAML files). Reported results in the paper are averaged across three runs.

## Configs structure

We use a hydra-based experiment configuration structure. To assemble the set-up you need, you can easily adjust the `config/master.yaml`.

- `- preprocessing:` choose the dataset and the preprocessing you need from the `config/preprocessing/` directory. 
- `- backbone:` choose the backbone representation learning model from the `config/backbone/` directory. In the paper, we experiment with only CoLES and AR.
- `- validation:` specify list of validation procedures for the model. By default, we use `['global_validation', 'event_type']`. The parameters of the validation models are specified in the `config/validation/` folder.
- `- logger:` tensorboard.
- Set `pretrain: true` if you want to train the representation learning model from scratch, or `pretrain: false` if you would like to load the existing encoder's weights and only validate it.
- Select `seed`.
- Set `freeze_pooling_training: true` if you want train head over
freezed backbone with pooling on the next event prediction task.

### Where to look in `config/`

Further hyperparameters are defined in the YAML files and in `TABLE: Summary of hyperparameters` in the paper. Major paths:

- Classification baseline and validation heads: `config/master.yaml`, `config/validation/*`.
- External context on a frozen or partially trained encoder: `config/pooling_validation.yaml` (backbone checkpoint, `context_type`, batching limits).
- RecSys: `recsys/config/main*.yaml`, `recsys/config/dataset/*`.
- Docker: `docker_scripts/`, `recsys/docker_scripts/`.

## Usage

To conduct an experiment with only CoLES encoder, including model training and validation, run

```console
foo@bar:~/transactions_gen_models$ python main.py
```

To conduct experients with different external context models, run

```console
foo@bar:~/transactions_gen_models$ python validating_pooling.py
```

### Main paper commands

`python main.py` runs the full classification pipeline. `python validating_pooling.py` runs external-context experiments for transaction sequences. For RecSys, execute `python main.py` from the `recsys/` directory. The Hydra configuration is selected by the `CONFIG_NAME` constant in `recsys/main.py`; use another config stem (e.g. `main_movielens_1m`, `main_beauty`) or add a new YAML file as required.

```console
foo@bar:~/transactions_gen_models$ cd recsys && python main.py
```

## Models with external context

In the paper, we propose a representation learning model for transactions that accounts for the external context information of other users. It uses the pretrained CoLES model as a backbone. Please look to the `validation pooling.py` file to reproduce the experiments with these models. The `config/pooling_validation.yaml` files specify the corresponding configuration files.

## External context setup

- **Classification (`validating_pooling.py`):** context vectors aggregate other users’ sequences encountered during training; the candidate pool size is set by `max_users_in_train_dataloader` in `config/pooling_validation.yaml`. The aggregation operator is selected under `context_type`. `freeze_pooling_training` determines whether the backbone remains fixed while the pooling head is trained.
- **RecSys (`recsys/main.py`):** `get_external_vectors` builds user embeddings; `n_ext_users` limits the number of neighbors in the aggregation, and `agg_method` selects the aggregation rule. `freeze` controls optimization of SASRec parameters during the external-aggregation stage. Hawkes-style aggregators are secondary in the main RecSys experiments because of tuning cost (see `RESULTS` -> `a: RecSys pipeline validation` in the article); corresponding keys may remain in YAML files for additional experiments.

## Evaluation protocol

- **Classification:** global target prediction and local next-event-type prediction; implementations are under `config/validation/` (e.g. `global_target`, `event_type`).
- **RecSys:** SASRec with a user-based train/test split and leave-one-out evaluation on the last item, so test users are excluded from external-context construction during training. Ranking performance is reported as NDCG@10. See `RESULTS` -> `a: RecSys pipeline validation` in the article.
- **Reporting:** unless stated otherwise, metrics are averaged over three independent runs. Reproduce this using Hydra multirun as defined in the YAML sweeper blocks.

## Results summary

We compare external aggregation methods of 3 types: Classical methods (Mean, Max), attention-based methods (Attention, Learnable attention), and Hawkes process based methods (Exp Hawkes, Exp learnable Hawkes, Attention Hawkes). The approaches are validated in terms of their embeddings' global and local properties. See the paper for details on validation procedures and their motivation. The key findings are highlighted here.

#### Models with external information

The Table below shows ROC-AUC metric of the external aggregation methods regarding their global and local properties for all datasets. All experiments were conducted with 3 seeds. G is a global validation and L is a local validation.

Best values are **bold**, second-best are *italic*. Ranks (↓) based on mean ROC-AUC are shown in the last column.

| Aggregation | Churn (G) | Churn (L) | Default (G) | Default (L) | HSBC (G) | HSBC (L) | Taobao (G) | Taobao (L) | MovieLens1M (G) | MovieLens1M (L) | Mean rank |
|-------------|-----------|-----------|-------------|-------------|----------|----------|------------|------------|-----------------|-----------------|-----------|
| Without context | 0.7432 | 0.7004 | 0.5493 | 0.7526 | 0.6930 | 0.8980 | 0.7137 | 0.7996 | 0.7935 | 0.6899 | 6.7 |
| Mean | 0.7728 | 0.7102 | 0.5557 | 0.7526 | 0.7335 | 0.9007 | 0.7138 | 0.8014 | 0.7948 | *0.6956* | 3.8 |
| Max | *0.7737* | *0.7113* | 0.5413 | 0.7524 | 0.7234 | 0.9015 | 0.7138 | 0.8013 | 0.7953 | **0.6966** | 4.0 |
| Exp Hawkes | 0.7701 | 0.7102 | 0.5577 | 0.7523 | 0.7343 | **0.9207** | 0.7138 | 0.8014 | 0.7948 | 0.6956 | 3.5 |
| Attention Hawkes | 0.7609 | 0.7098 | 0.5556 | 0.7523 | 0.6706 | 0.9184 | 0.7099 | **0.8023** | 0.7957 | 0.6940 | 5.0 |
| Attention | 0.7598 | 0.7095 | **0.5629** | 0.7487 | 0.6687 | 0.8996 | 0.7099 | **0.8023** | 0.7889 | 0.6940 | 5.9 |
| Learnable exp Hawkes* | 0.7670 | **0.7191** | 0.5582 | **0.7586** | **0.7493** | *0.9189* | **0.7181** | 0.7846 | *0.7997* | 0.6758 | *3.2* |
| Learnable attention* | **0.7768** | 0.7102 | *0.5594* | *0.7527* | *0.7471* | 0.9009 | *0.7171* | *0.8015* | **0.8019** | *0.6956* | **2.3** |

## RecSys experiments

We also conduct experiments with external aggregation for RecSys models. Implementation and other daetails can be founded in `recsys` folder.

### RecSys run pointer

Entry point: `recsys/main.py`; configuration is loaded via `CONFIG_NAME`. Dataset paths and training hyperparameters are under `recsys/config/`. For the exact evaluation protocol, refer to `RESULTS` -> `A. EVALUATION PROTOCOLS` -> `2) RecSys pipeline` in the article.

## Citation

If you find this repository useful, please feel free to star it and cite our paper.

