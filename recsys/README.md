# External aggregation for RecSys

This repo contains code for experiments with adding external aggregation for recommender systems. 

To run experiments you need to make a docker container, setting file `credentials`, running the following commands in `docker_scripts` folder:

```
bash build && bash launch_container
```

To conduct experiment you need to set hyperparameters in `main.yaml` config in folder `config`. After run the following command:

```
python main.py
```