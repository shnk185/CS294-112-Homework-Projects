#!/usr/bin/env python

"""
Code to load an expert policy and generate roll-out data for behavioral cloning.
Example usage:
    python run_expert.py experts/Humanoid-v1.pkl Humanoid-v1 --render \
            --num_rollouts 20

Author of this script and included expert policies: Jonathan Ho (hoj@openai.com)
"""

import os
# used to dump python object
import pickle
import tensorflow as tf
import numpy as np
import tf_util
import gym
import load_policy

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('expert_policy_file', type=str)
    parser.add_argument('envname', type=str)
    parser.add_argument('--render', action='store_true')
    parser.add_argument("--max_timesteps", type=int)
    parser.add_argument('--num_rollouts', type=int, default=20,
                        help='Number of expert roll outs')
    args = parser.parse_args()

    print('loading and building expert policy')
    # load the expert policy
    policy_fn = load_policy.load_policy(args.expert_policy_file)
    print('loaded and built')

    # start tensorflow session
    with tf.Session():
        tf_util.initialize()

        import gym

        # create gym environment
        env = gym.make(args.envname)
        # timesteps
        max_steps = args.max_timesteps or env.spec.timestep_limit

        returns = []
        observations = []
        actions = []
        # run num rollouts no of times
        for i in range(args.num_rollouts):
            print('iter', i)
            # we are saving the states here
            obs = env.reset()
            done = False
            totalr = 0.
            steps = 0
            while not done:
                # pick action using expert policy
                action = policy_fn(obs[None,:])
                # save current state and action
                observations.append(obs)
                actions.append(action)
                # save next state, reward and end state flag
                obs, r, done, _ = env.step(action)
                # increment total reward and steps
                totalr += r
                steps += 1

                if args.render:
                    env.render()
                # print step number at every 100 steps
                if steps % 100 == 0: print("%i/%i"%(steps, max_steps))

                # break if no of steps increase more than max steps
                if steps >= max_steps:
                    break
            # total reward
            print("ow")
            print("#debug len of data: ", len(observations))
            returns.append(totalr)

        # print total reward alongwith it's mean and standard deviation
        print('returns', returns)
        print('mean return', np.mean(returns))
        print('std of return', np.std(returns))

        # generate data from expert policy, in a dictionary of list
        # of observations and actions
        expert_data = {'observations': np.array(observations),
                       'actions': np.array(actions)}
    

        # on path expert_data/env.pkl save above dict
        with open(os.path.join('expert_data', args.envname + '.pkl'), 'wb') as f:
            pickle.dump(expert_data, f, pickle.HIGHEST_PROTOCOL)

if __name__ == '__main__':
    main()
