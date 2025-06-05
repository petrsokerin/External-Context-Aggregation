# Looking around you: external information enhance representations for event sequences

## Abstract
Many representation learning models exist in different domains: store purchases, client transactions, and general people's behaviour. 
However, such models for sequential data usually process a single sequence, ignoring context from other relevant ones, even in domains with rapidly changing external environments like finance or misguiding the prediction if no recent events happened to a user. 

We are the first to propose a method to add external information from other user representations by aggregating it to improve the quality of a specific user representation.
Our study considers diverse aggregation approaches, ranging from simple pooling techniques to trainable attention-based approaches, especially Kernel attention aggregation, that can highlight more intricate connections between users.
The experiments examine the performance on downstream tasks for three datasets. 
In the case of a frozen encoder model, attention-based aggregation significantly improves the quality of a model, while simpler pooling also improves the model that ignores external context. 
Additional, the paper proposes an efficient procedure for fine-tuning an encoder to increase quality of aggregation. For it, attention-based aggregation provides an even better model; this time, pooling performs only slightly worse. 

## Data
Open transactional datasets are available [online](https://drive.google.com/drive/folders/1VFGL6ZOtnP7ErPyVlmQv62NJTXUs8ekY?usp=sharing). Folder `raw/` contains the datasets in their initial formats, and the final .parquet files we use are stored in the `preprocessed/` folder. To reproduce the experiments, download the `preprocessed/` folder and put it into the `data/` directory.

Note that you can experiment with custom datasets. To do so, you should prepare a dataframe with transaction records containing columns `'user_id'`, `'amount'`, `'timestamp'`, `'mcc_code'`, `'global_target'`, and, optionally, `'local_target'` and save it as a .parquet file.

## Environment
To reproduce the experiments from the paper, please build and run the docker container using files from `docker_scripts/`. In particular, you should:
  1) Clone this repository locally;
  2) Fill in the `credentials` file with your user ID;
  3) Run the following commands in the terminal:
     ```console
     foo@bar:~/transactions_gen_models/docker_scripts$ bash build_image
     foo@bar:~/transactions_gen_models/docker_scripts$ bash launch_container
     ```

## Usage
To conduct an experiment with only CoLES encoder, including model training and validation, run
```console
foo@bar:~/transactions_gen_models$ python main.py
```

To conduct experients with different external context models, run
```console
foo@bar:~/transactions_gen_models$ python validating_pooling.py
```

## Configs structure
We use a hydra-based experiment configuration structure. To assemble the set-up you need, you can easily adjust the `config/master.yaml`.
* `- preprocessing:` choose the dataset and the preprocessing you need from the `config/preprocessing/` directory. Note that TPP models (COTIC, NHP, and A-NHP) require time normalization and, thus, have their own configs, `tpp_*_nodup.yaml`, while all the other models use configs `*.yaml`.
* `- backbone:` choose the backbone representation learning model from the `config/backbone/` directory. In the paper, we experiment with only CoLES but you can try also the following models: AE, AR, MLM, TS2Vec, COTIC, NHP, and A-NHP. However, one could add custom models and the corresponding configuration files to the pipeline.
* `- validation:` specify list of validation procedures for the model. By default, we use `['global_validation', 'event_type']` for the Churn, Default anf HSBC datasets. The parameters of the validation models are specified in the `config/validation/` folder.
* `- logger:` select wandb, comet, tensorboard, or any other logger you prefer.
* Set `pretrain: true` if you want to train the representation learning model from scratch, or `pretrain: false` if you would like to load the existing encoder's weights and only validate it.
* Select `seed`.
* Set `freeze_pooling_training: true` if you want train head over
freezed backbone with pooling on the next event prediction task

## Models with external context
In the paper, we propose a representation learning model for transactions that accounts for the external context information of other users. It uses the pretrained CoLES model as a backbone. Please look to the `validation pooling.py` file to reproduce the experiments with these models. The `config/pooling_validation.yaml` files specify the corresponding configuration files.

## Results summary
We compare external aggregation methods of 3 types: Classical methods (Mean, Max), attention-based methods (Attention, Learnable attention, Kernel attention), and Hawkes process based methods (Exp Hawkes, Exp learnable Hawkes, Attention Hawkes). The approaches are validated in terms of their embeddings' global and local properties. See the paper for details on validation procedures and their motivation. The key findings are highlighted here.

#### Models with external information
The Table below shows ROC-AUC metric of the external aggregation methods regarding their global and local properties for all datasets. All experiments were conducted with 3 seeds..

| Dataset      | Churn           | Default         | HSBC            | Assessment      | Taobao         | MovieLens1M    |
|-------------|-----------------|-----------------|-----------------|-----------------|----------------|----------------|
| **Global validation** | | | | | | |
| Without context | 0.7432 ± 0.009 | 0.5493 ± 0.026 | 0.693 ± 0.041 | 0.871 ± 0.018 | 0.7137 ± 0.016 | 0.7935 ± 0.011 |
| Mean | 0.7728 ± 0.004 | 0.5557 ± 0.004 | 0.7335 ± 0.017 | **0.996 ± 0.001** | 0.7138 ± 0.016 | 0.7948 ± 0.009 |
| Max | 0.7737 ± 0.021 | 0.5413 ± 0.018 | 0.7234 ± 0.02 | **0.996 ± 0.001** | 0.7138 ± 0.016 | 0.7953 ± 0.010 |
| Exp Hawkes | 0.7647 ± 0.008 | 0.5577 ± 0.029 | 0.6595 ± 0.031 | **0.996 ± 0.001** | 0.7138 ± 0.016 | 0.7948 ± 0.009 |
| Attention Hawkes | 0.7609 ± 0.007 | 0.5556 ± 0.022 | 0.6706 ± 0.022 | **0.996 ± 0.001** | 0.7099 ± 0.014 | 0.7957 ± 0.012 |
| Attention | 0.7598 ± 0.014 | **0.5629 ± 0.008** | 0.6687 ± 0.013 | **0.996 ± 0.001** | 0.7099 ± 0.014 | 0.7889 ± 0.006 |
| Learnable exp Hawkes* | 0.7637 ± 0.008 | 0.5582 ± 0.024 | 0.6567 ± 0.019 | **0.996 ± 0.001** | **0.7181 ± 0.012** | 0.7997 ± 0.009 |
| Learnable attention* | **0.7768 ± 0.013** | 0.5397 ± 0.019 | 0.7028 ± 0.008 | **0.996 ± 0.001** | 0.7133 ± 0.015 | 0.7980 ± 0.012 |
| Kernel attention* | 0.7745 ± 0.003 | 0.5594 ± 0.003 | **0.7471 ± 0.018** | **0.996 ± 0.001** | 0.7171 ± 0.013 | **0.8019 ± 0.011** |
| **Local validation** | | | | | | |
| Without context | 0.7004 ± 0.002 | 0.7526 ± 0.002 | 0.898 ± 0.009 | 0.859 ± 0.002 | 0.7996 ± 0.002 | 0.6899 ± 0.002 |
| Mean | 0.7102 ± 0.003 | 0.7526 ± 0.001 | 0.9007 ± 0.003 | 0.859 ± 0.002 | 0.8014 ± 0.002 | 0.6956 ± 0.002 |
| Max | **0.7113 ± 0.003** | 0.7524 ± 0.001 | **0.9015 ± 0.003** | 0.858 ± 0.002 | 0.8013 ± 0.002 | **0.6966 ± 0.002** |
| Exp Hawkes | 0.6812 ± 0.002 | 0.7523 ± 0.001 | 0.8978 ± 0.003 | 0.859 ± 0.002 | 0.8014 ± 0.002 | 0.6911 ± 0.002 |
| Attention Hawkes | 0.6848 ± 0.001 | 0.7523 ± 0.001 | 0.8978 ± 0.003 | 0.859 ± 0.002 | **0.8023 ± 0.002** | 0.6900 ± 0.002 |
| Attention | 0.7095 ± 0.003 | 0.7487 ± 0.001 | 0.8996 ± 0.001 | **0.860 ± 0.003** | **0.8023 ± 0.002** | 0.6940 ± 0.002 |
| Learnable exp Hawkes* | 0.6806 ± 0.002 | 0.7522 ± 0.001 | 0.8985 ± 0.003 | 0.826 ± 0.035 | 0.7846 ± 0.005 | 0.6758 ± 0.001 |
| Learnable attention* | 0.7102 ± 0.002 | **0.7527 ± 0.001** | 0.9009 ± 0.004 | 0.859 ± 0.002 | 0.8015 ± 0.002 | 0.6955 ± 0.002 |
| Kernel attention* | 0.7102 ± 0.003 | 0.7526 ± 0.001 | 0.9007 ± 0.003 | 0.859 ± 0.002 | 0.8014 ± 0.002 | 0.6956 ± 0.002 |

## Citation
If you find this repository useful, please feel free to star it and cite our paper.

TODO: Add citation when the paper is published.
