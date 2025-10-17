# Looking around you: external information enhances representations for event sequences

## Abstract
Representation learning produces models in different domains, such as store purchases, client transactions, and general people's behaviour. 
However, such models for event sequences usually process each sequence in isolation, ignoring context from ones that co-occur in time.
This limitation is particularly problematic in domains with fast-evolving conditions, like finance and e-commerce, or when certain sequences lack recent events.

We develop a method that aggregates information from multiple user representations, augmenting a specific user for a scenario of multiple co-occurring event sequences, achieving better quality than processing each sequence independently.
Our study considers diverse aggregation approaches, ranging from simple pooling techniques to Leanable attention aggregation, that can highlight more complex information flow from other users.
The proposed methods operate on top of an existing encoder and support its efficient fine-tuning. 
Across seven diverse event sequence datasets (finance, e-commerce, education, etc.) and downstream tasks, Leanable attention improves metric scores, both with and without fine-tuning, while mean pooling yields a smaller but still significant gain. 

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
We compare external aggregation methods of 3 types: Classical methods (Mean, Max), attention-based methods (Attention, Learnable attention), and Hawkes process based methods (Exp Hawkes, Exp learnable Hawkes, Attention Hawkes). The approaches are validated in terms of their embeddings' global and local properties. See the paper for details on validation procedures and their motivation. The key findings are highlighted here.

#### Models with external information
The Table below shows ROC-AUC metric of the external aggregation methods regarding their global and local properties for all datasets. All experiments were conducted with 3 seeds. G is a global validation and L is a local validation.

Best values are **bold**, second-best are *italic*. Ranks (↓) based on mean ROC-AUC are shown in the last column.

| Aggregation               | Churn (G) | Churn (L) | Default (G) | Default (L) | HSBC (G) | HSBC (L) | Assessment (G) | Assessment (L) | Taobao (G) | Taobao (L) | MovieLens1M (G) | MovieLens1M (L) | Mean Rank |
|--------------------------|:---------:|:---------:|:-----------:|:-----------:|:--------:|:--------:|:--------------:|:--------------:|:----------:|:----------:|:---------------:|:---------------:|:---------:|
| Without context          | 0.7432    | 0.7004    | 0.5493      | *0.7526*    | 0.6930   | 0.8980   | 0.8711         | *0.8588*       | 0.7137     | 0.7996     | 0.7935          | 0.6899          | 5.875     |
| Mean                     | 0.7728    | *0.7102*  | 0.5557      | *0.7526*    | *0.7335* | 0.9007   | **0.9962**     | 0.8586         | 0.7138     | 0.8014     | 0.7948          | *0.6956*        | *3.458*   |
| Max                      | *0.7737*  | **0.7113**| 0.5413      | 0.7524      | 0.7234   | **0.9015**| **0.9962**     | 0.8582         | 0.7138     | 0.8013     | 0.7953          | **0.6966**     | 3.583     |
| Exp Hawkes               | 0.7647    | 0.6812    | 0.5577      | 0.7523      | 0.6595   | 0.8978   | **0.9962**     | 0.8586         | 0.7138     | 0.8014     | 0.7948          | 0.6911          | 5.083     |
| Attention Hawkes         | 0.7609    | 0.6848    | 0.5556      | 0.7523      | 0.6706   | 0.8978   | 0.9958         | **0.8593**     | 0.7099     | **0.8023** | 0.7957          | 0.6900          | 5.167     |
| Attention                | 0.7598    | 0.7095    | **0.5629**  | 0.7487      | 0.6687   | 0.8996   | 0.9958         | 0.8602         | 0.7099     | **0.8023** | 0.7889          | 0.6940          | 4.833     |
| Learnable exp Hawkes*    | 0.7637    | 0.6806    | 0.5582      | 0.7522      | 0.6567   | 0.8985   | 0.9958         | 0.8257         | **0.7181** | 0.7846     | *0.7997*        | 0.6758          | 5.750     |
| Learnable attention*     | **0.7768**| *0.7102*  | *0.5594*    | **0.7527**  | **0.7471**| *0.9009*| *0.9960*       | 0.8586         | *0.7171*   | *0.8015*   | **0.8019**      | *0.6956*        | **2.250** |


## RecSys experiments

We also conduct experiments with external aggregation for RecSys models. Implementation and other daetails can be founded in `recsys` folder.

## Citation
If you find this repository useful, please feel free to star it and cite our paper.

TODO: Add citation when the paper is published.
