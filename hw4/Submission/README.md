# Assignment 4

## Problem 1 Dynamics Training
![Prediction-005](../data_mbrl/1/HalfCheetah_q1_17-06-2020_13-50-02/prediction_005.jpg)
* State dimension 17 is where the predictions are inaccurate. In many plots, it does capture the shape of the curve, but is off by some constant factor. Model imperfection seems to 'add up' for this dimension.

## Problem 2 Action selection using learnt dynamics and given cost function vs random action selection
|Policy|ReturnAvg|ReturnMax|ReturnMin|ReturnStd|TrainingLossFinal|TrainingLossStart|
|---|---|---|---|---|---|---|
|Random|-141.42660119986928|-87.8538520491649|-189.29898132129787|34.54400431587084|
|Model Based with Random Shooting|11.167884673545755|42.3120546696234|-31.254795784947373|23.08585914148349|0.026888251304626465|1.0313700437545776|

## Problem 3a Model Based RL with on policy data collection

### Variation of return with number of iterations of data collection and training
![3a](../data_mbrl/3a/3a.png)

## Problem 3b Hyperparameter sweep for Model Based RL with on policy data collection

### Graph of variation of return with number of random sequences used for action selection
![3b-ac](../data_mbrl/3b_action_selection/3b_ac.png)

### Graph of variation of return with mpc horizon used for action selection
![3b-h](../data_mbrl/3b_mpc_horizon/3b_horizon.png)

### Graph of variation of return with number of hidden layers used in dynamics model
![3b-nn](../data_mbrl/3b_nn_layers/3b_nn.png)

## Extra Credit Problem
### Graph comparing performance of cross entropy method to random  action selection for mpc
![extra](../data_mbrl/extra/extra.png)
