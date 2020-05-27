# Assignment 2
## Problem 1
* See Problem1/

## Problem 4 Cartpole

* Commands:
```
python3 train_pg_f18.py CartPole-v0 -n 100 -n 100 -b 1000 -e 3 -dna --exp_name sb_no_rtg_dna
python3 train_pg_f18.py CartPole-v0 -n 100 -n 100 -b 1000 -e 3 -rtg -dna --exp_name sb_rtg_dna
python3 train_pg_f18.py CartPole-v0 -n 100 -n 100 -b 1000 -e 3 -rtg --exp_name sb_rtg_na
python3 train_pg_f18.py CartPole-v0 -n 100 -n 100 -b 5000 -e 3 -dna --exp_name lb_no_rtg_dna
python3 train_pg_f18.py CartPole-v0 -n 100 -n 100 -b 5000 -e 3 -rtg -dna --exp_name lb_rtg_dna
python3 train_pg_f18.py CartPole-v0 -n 100 -n 100 -b 5000 -e 3 -rtg --exp_name lb_rtg_na
```
### Graph (small batch)
![Problem4_small_batch](../graphs/data_exp_1_short/exp_1_small_batch_s.png)

### Graph (large batch)
![Problem4_large_batch](../graphs/data_exp_1_large/exp_1_large_batch_s.png)

### Answers
* Reward to go has better performance than trajectory centric one when not normalizing advantages
* Yes, It helps stabilize the training process as can be seen in the first plot
* Yes, It provides a better quality gradient to take a step on (one with less bias due to taking less number of samples)

## Problem 5 Inverted Pendulum
* Commands
```
python3 train_pg_f18.py InvertedPendulum-v2 -ep 1000 --discount 0.9 -n 100 -e 3 -l 2 -s 64 -b 7000 -lr 1e-2 -rtg --exp_name hc_b_7000_r1e-2
```

### Graph
![Problem5](../graphs/data_exp_2/exp_2_s.png)

### Answers
* batch size used: 7000 learning rate for policy: 1e-2

## Problem 7 Lunar Lander
* Commands
```
python3 train_pg_f18.py LunarLanderContinuous-v2 -ep 1000 --discount 0.99 -n 100 -e 3 -l 2 -s 64 -b 40000 -lr 0.005 -rtg --nn_baseline --exp_name ll_b40000_r0.005
```
### Graph
![Problem7](../graphs/data_lunar/Lunar_lander_s.png)

## Problem 8 HalfCheetah
* Commands
```
For batch size 10k:
bash batch_size10k.sh

For batch size 30k:
bash batch_size30k.sh

For batch size 50k:
bash batch_size50k.sh

For last plot:
bash halfcheetah.sh
```

### Graph for batch size 10k
![Problem8_10](../graphs/data_10000/exp8_10000_s.png)

### Graph for batch size 30k
![Problem8_30](../graphs/data_30000/exp8_30000_s.png)

### Graph for batch size 50k
![Problem8_50](../graphs/data_50000/exp_8_50000_s.png)

### Graph for selected Batch size 50k and learning rate 2e-2
![Problem8_final](../graphs/data_exp8_parameters_fixed/exp8_parameters_fixed_s.png)

#### Please note the suffixes used in this graph
* No rtg or baseline: _no_rtg_no_baseline
* only baseline used: _baseline
* only rtg used: _rtg
* both baseline and rtg used: None

### Answers
* Comparing plots with same learning rates, it can be seen that the increase in reward is more smooth, i.e. the gradient estimates become less noisy the more sample points we take
* Comparing plots with same batch size, it is apparent that a greater learning rate helps in achieving larger returns faster, and we get a higher total average return at end of training

## Bonus
* TODO: gae-lambda