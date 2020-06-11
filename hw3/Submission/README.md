# Assignment 3

## Part 1 Q learning

## Question 1 Basic Q learning Performance
![Basic-Q-learning-performance](../data_dqn/dqn_q1_s.png)
* Default hyperparameters with image based pong were used to find this plot
* Timesteps 4590000 (4.59e6)

## Question 2 Double Q learning
### Graph of Mean reward for both vanilla and double dqn
![Double-Q-learning-mean](../data_dqn/mean_q2_s.png)

### Graph of Best mean reward for both vanilla and double dqn
![Double-Q-learning-best-mean](../data_dqn/best_q2_s.png)
* Default hyperparameters with image based pong were used to find these plot
* Timesteps 4590000 (4.59e6)

### Question 3 experimenting with hyperparameters
#### Experiment set-up
* Used polyak averaging (exponential decay moving average) to update target network parameters using formula:

```
phi' = polyak * (phi')  + (1 - polyak) * (phi)
```

(where phi' referes to target network parameters and phi refers to current network parameters)
* Kept learning frequency same as default (4) to make sure effect is only due to polyak averaging.
* Kept polyak fixed at 0.995 to show only effect of target update frequency
* Two default plots for comparison (no polyak averaging, just copy parameters at this frequency): 
	* defaults without polyak averaging target update frequency 10000: Default settigns in run\_dqn\_ram.py
	* defaults without polyak averaging target update frequency 25: Show that benefit is not only because of increased target update frequency
* Results are plotted for ram version of pong for 4e6 timesteps.

### Variation of mean reward with target update frequency when updating using exponential decay moving average
![Sweep-mean](../data_dqn/sweep/mean_q3_s.png)

### Variation of best mean reward with target update frequency when updating using exponential decay moving average
![Sweep-best-mean](../data_dqn/sweep/best_q3_s.png)

### Variation of mean reward at end of training with target update frequency when updating using exponential decay moving average
![Sweep-last-mean](../data_dqn/sweep/polyak_q3_s.png)

### Extra plot with a different seed (just to verify if result is sensitive to seed)
![extra-plot](../data_dqn/sweep/extra.png)

### Why chose this hyperparameter?
* By default target is updated every 10k steps of current q net update, 
* Exponential decay moving average allows updating target net faster, by using a higher frequency of updation. (a lower value as incidentally frequency here is actually time period, higher the value is 'less' the number of updates are)
* More updates are possible if a high damping is used (higher value of polyak), this results in getting better target values faster rather than waiting 10k timesteps to get a full replacement. In principle, this should speed up learning.

### Result discussion
* It can be seen that setting target update frequency to 25 (update target for every 25 updates of current q net) seems to give the best performance (both mean and best mean)
* Naive updation at same frequency leads to substantial decrease in performance, i.e. damping is essential for a higher update frequency.
* There is a tradeoff between stability of training and how frequently targets are updated, as can be seen from the third plot.
* All experiments in part 1 used fixed seed: 6932.

## Part 2 Actor Critic

## Question 1 Sanity Check with Cartpole

### Graph

![Actor-Critic-Cartpole](../data_ac/Q1/ac_q1_s.png)

### Answers
* Once we get our samples for the iteration, we have to make sure that we adjust the function approximator appropriately
* For this to happen, we need good estimates of Q(s',a'), because if these are too noisy, we just get signal from the reward, and don't get an accurate estimate of the reward afterward. For this, we need to estimate the target again and again (increase num of target updates)
* Also, from each target update, we need to take enough steps to actually adjust our function approximator in the suggested error direction. Also the quality of bootstrapped target depends on the function approximator itself, so this needs to be updated as well (num of gradient steps per target update)
* This explains above graph, having both set to one (1\_1) leads to not being able to learn enough and depending only on immediate reward, in (1\_100) case just one target update is done, this leads to dependence on just the first estimate of bootstrap values, in (100\_1) case there is not enough updates to learn. (10\_10) fares the best as both these things are somewhat balanced.
* note: format (num of target updates\_num of gradient steps per target update) 

## Question 2 Actor-Critic with more difficult tasks

### Graph for InvertedPendulum-v2
![Actor-Critic-InvertedPendulum](../data_ac/Q2/ac_ip_s.png)

```
lr = 0.01
batch size = 5000
```

### Graph for HalfCheetah-v2
![Actor-Critic-HalfCheetah](../data_ac/Q2/ac_hc_s.png)

```
lr = 0.02
batch size = 30000
```

## Bonus

### Graph for Cartpole when one more layer is added to critic
![Bonus](../data_ac/Bonus/nlayer_s.png)
* Adding a layer gives more stable return
* note: this result is a single consequence of getting better performance on seed 21 at end of training. Performance for seed 1 and 11 does not change by much.
