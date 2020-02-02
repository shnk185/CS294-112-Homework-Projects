# Assignment 1

## General Info:
* Data size used for training agents (N): 100k (~100 rollouts)
* No of weights: N / 10 (disregarding bias weights in dense)
* Architecture: Fully connected Neural network with 2 hidden layers having same no of hidden nodes chosen according to data size, input and output size to satisfy N/10 criteria
* Dropout: 0.005
* Activation used: ReLU
* Mini Batch Size: 20
* Learning Rate: 0.5e-3

## Section 2 Behavioral Cloning

### Problem 2

* Commands:
```
python3 Sol.py Ant-v2 s2q2
python3 Sol.py Hopper-v2 s2q2
```

* No of Rollouts used: 300
* Training epochs: 60

| |Ant-v2 (Mean, Std. Deviation)|Hopper (Mean, Std. Deviation)|
|--|--|--|
|Expert Policy|4787.77, 231.14|3777.89, 3.64|
|Behavioral Cloning|4690.53, 478.88|2184.02, 1066.44|

* Behavioral Cloning alone is able to learn a good policy for Ant-v2, but there is performance drop in case of Hopper-v2

### Problem 3

* Commands:
```
python3 Sol.py Ant-v2 s2q3
```

* Hyperparameter changed: Training epochs
* Agent used: BehavioralCloning Ant-v2


* The graph of reward vs number of epochs
![Problem3-image-raw](raw_s2q3.png)

* It can be observed that the algorithm achieves satisfactory performance for Ant-v2 after about 40 epochs, with the performance increasing but saturating after 50 epochs. So 60 epochs were used to train the agents
![Problem3-image-zoomed](zoomed_s2q3.png)

## Section 3 DAgger

### Problem 2

* Commands:
```
python3 Sol.py Hopper-v2 s3q1
```

* Agent used: Hopper-v2
* Observations added per epoch: 1/10 number of observations in testing. (chosen randomly)

* The graph of reward vs number of epochs for expert policy, dagger and behavioral cloning
![Problem2-image](s3q1.png)

* It can be observed that dagger learns a much better policy than behavioral cloning much faster and reaches performance on par with the expert at around 25 epochs.
