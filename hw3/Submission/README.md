# Assignment 3

## Part 1 Q learning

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
