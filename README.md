# FAITH

This repository contains the source codes for our paper.

# FAITH Framework - Code Overview

This repository contains the source code for the **FAITH** framework. Below is an overview of its structure and instructions for running experiments.


## Requirements

Ensure you have the following dependencies installed before running the project:

```bash
pip install numpy==1.21.6 scipy==1.7.3 torch==1.6.0 dgl==0.6.1 scikit-learn==1.0.2

```


## Running Experiments

To run the FAITH framework in the transductive (0) setting with a **HGCN** teacher on the **Cora** dataset, use the following command:

```bash
python3 train.py --dataset cora --teacher HGCN --learning_rate 0.01 --hidden_dim 16 --num_layers 3 --dropout_t 0.2 --weight_decay 0.0005
```

To run the FAITH framework in the transductive (0) setting with a **HGCN** teacher on the **Disease** dataset, use the following command:

```bash
python3 train.py --dataset disease_nc --teacher HGCN --curvatures 0.5 --num_layers 2 --hidden_dim 64 --dropout_t 0.6 --dropout_s 0.6 --lamb 0.3 --tau 2.0 --learning_rate 0.001 --weight_decay 0.0005 
```

To run the FAITH framework in the transductive (0) setting with a **HGCN** teacher on the **Airport** dataset, use the following command:

```bash
python3 train.py --dataset airport --teacher "HGCN" --num_layers 2 --hidden_dim 16 --dropout_t 0.0 --learning_rate 0.01 --weight_decay 0.0
```

To run the FAITH framework in the transductive (0) setting with a **HGCN** teacher on the **Pubmed** dataset, use the following command:

```bash
python3 train.py --dataset pubmed --teacher "HGCN" --num_layers 2 --hidden_dim 16 --dropout_t 0.4 --learning_rate 0.01 --weight_decay 0.0001
```



