#!/usr/bin/env python

"""
Code to load an expert policy and generate roll-out data for behavioral cloning.
Example usage:
    python run_expert.py experts/Humanoid-v1.pkl Humanoid-v1 --render \
            --num_rollouts 20

Author of this script and included expert policies: Jonathan Ho (hoj@openai.com)
"""

import os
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
    policy_fn = load_policy.load_policy(args.expert_policy_file)
    print('loaded and built')

    # tensorflow session started
    with tf.Session():
        # initialize any new variables
        tf_util.initialize()

        # import gym, make env and set max timesteps (supplied or from spec)
        import gym
        env = gym.make(args.envname)
        max_steps = args.max_timesteps or env.spec.timestep_limit


        returns = []
        observations = []
        actions = []
        # repeat for num_rollouts
        for i in range(args.num_rollouts):

            print('iter', i)
            # reset env at start of rollout
            obs = env.reset() # numpy ndarrray of shape (dim,)

            done = False
            totalr = 0.
            steps = 0

            # acc to env or max timesteps
            while not done:
                # we don't know the no of rows, but we supply all cols
                action = policy_fn(obs[None,:]) # numpy ndarray of shape (1, dim2) or (?, dim2)

                observations.append(obs)
                actions.append(action)
                # run the action chosen by expert policy in env
                obs, r, done, _ = env.step(action)

                totalr += r
                steps += 1
                # render if necessary
                if args.render:
                    env.render()

                if steps % 100 == 0: print("%i/%i"%(steps, max_steps))
                if steps >= max_steps:
                    break

            returns.append(totalr)

        print("#debug len obs: ", len(observations))
        print('returns', returns)
        print('mean return', np.mean(returns))
        print('std of return', np.std(returns))

        expert_data = {'observations': np.array(observations),
                       'actions': np.array(actions)}

        with open(os.path.join('expert_data', args.envname + '.pkl'), 'wb') as f:
            pickle.dump(expert_data, f, pickle.HIGHEST_PROTOCOL)

if __name__ == '__main__':
    main()
