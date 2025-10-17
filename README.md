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
Open transactional datasets are available [online](https://disk.yandex.ru/d/--KIPMEJ-cB4MA). Folder `raw/` contains the datasets in their initial formats, and the final .parquet files we use are stored in the `preprocessed/` folder. To reproduce the experiments, download the `preprocessed/` folder and put it into the `data/` directory.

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
foo@bar:~/transactions_gen_models$ python validation pooling.py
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
We compare external aggregation methods of 3 types: Classical methods (Mean, Max), attention-based methods (Attention, Learnable attention, Symmetrical attention, Kernel attention), and Hawkes process based methods (Exp Hawkes, Exp learnable Hawkes, Attention Hawkes). The approaches are validated in terms of their embeddings' global and local properties. See the paper for details on validation procedures and their motivation. The key findings are highlighted here.

#### Models with external information
The Figure below shows quality of the models regarding their global and local properties on the \textit{Churn} dataset (left), \textit{Default} dataset (central), and \textit{HSBC} dataset (right). The x-axis at each graph corresponds to global validation ROC-AUC, while the y-axis shows the event type target - next MCC prediction ROC-AUC. Thus, the upper and righter the dot is, the better the model it represents. A dot in the plot is mean, and lines are std for experiments with 3 seeds..

<!-- <p align="center">
  <img src="pictures/COLES_metrics.pdf" width="750">
</p> -->

![alt text](pictures/star_plot1.png)


## RecSys experiments

We also conduct experiments with external aggregation for RecSys models. Implementation and other daetails can be founded in `recsys` folder.

## Citation
If you find this repository useful, please feel free to star it and cite our paper.

TODO: Add citation when the paper is published.
