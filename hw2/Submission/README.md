# Assignment 2
## Problem 1
* See Submission/Problem1/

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
![Problem4_small_batch](../graphs/data_exp_1_short/exp_1_small_batch.png, width="350")

### Graph (large batch)
![Problem4_large_batch](../graphs/data_exp_1_large/exp_1_large_batch.png, width="350")

### Answers
* Reward to go has better performance than trajectory centric one when not normalizing advantages
* Yes, It helps stabilize the training process as can be seen in the first plot
* Yes, It provides a better quality gradient to take a step on (one with less bias due to taking less number of samples)