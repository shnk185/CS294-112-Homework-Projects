import argparse
import gym
import logz
import numpy as np
import os
import tensorflow as tf
import time

import nn
from sac import SAC
import utils

from multiprocessing import Process

def train_SAC(env_name, exp_name, seed, logdir):
    """
    Trains sac algorithm after creating all required graph components
    Args:
    env_name: name of gym environment to create
    exp_name: name of experiment (used in logging)
    seed: random seed used
    logdir: directory to save logs in
    """

    # temperature to use, specifies multiplier of entropy in objective
    # note: lower temperature for ant and humanoid, maybe because they are
    # harder to train when actions are more random
    alpha = {
        'Ant-v2': 0.1,
        'HalfCheetah-v2': 0.2,
        'Hopper-v2': 0.2,
        'Humanoid-v2': 0.05,
        'Walker2d-v2': 0.2,
    }.get(env_name, 0.2) # use 0.2 if environment not from the specified ones

    # parameters for algorithm (sac)
    algorithm_params = {
        'alpha': alpha, # temperature
        'batch_size': 256, # batch size used to estimate expectations
        'discount': 0.99, # discount used in target
        'learning_rate': 1e-3, # learning rate for value and q fn, and policy
        'reparameterize': False, # whether to use reinforce of reparam
        # this is polyak parameter, this much of new is leaked to old
        'tau': 0.01,
        'epoch_length': 1000, # number of timesteps to sample per epoch
        'n_epochs': 500, # number of epochs of training
        'two_qf': False, # whether to use 2 q functions
    }

    # sampler parameters that samples from replay pool
    sampler_params = {
        # sampler won't collect trajectories longer than this
        'max_episode_length': 1000,

        # pool is filled with these number of data points collected by running
        # a random uniform policy
        # note: this is equal to size of maximum trajectory length allowed
        'prefill_steps': 1000,
    }

    # replay pool params
    replay_pool_params = {
        'max_size': 1e6, # maximum number of transitions to store in pool (1mil)
    }

    # parameters of target value function nn
    value_function_params = {
        'hidden_layer_sizes': (128, 128), # hidden layer sizes for value fn
    }

    # parameters for q function nn
    q_function_params = {
        'hidden_layer_sizes': (128, 128), # hidden layer sizes for q fn
    }

    # parameters for policy nn
    policy_params = {
        'hidden_layer_sizes': (128, 128), # hidden layer sizes for policy
    }

    # TODO: what is this?
    logz.configure_output_dir(logdir)

    # save all params in a dict
    params = {
        'exp_name': exp_name,
        'env_name': env_name,
        'algorithm_params': algorithm_params,
        'sampler_params': sampler_params,
        'replay_pool_params': replay_pool_params,
        'value_function_params': value_function_params,
        'q_function_params': q_function_params,
        'policy_params': policy_params
    }

    # TODO: what is this?
    logz.save_params(params)

    # create the gym environment specified
    env = gym.envs.make(env_name)

    # Set random seeds for tf, numpy and gym
    tf.set_random_seed(seed)
    np.random.seed(seed)
    env.seed(seed)

    # get an object of simple sampler class by feeding in sampler parameters
    sampler = utils.SimpleSampler(**sampler_params)

    # get an object of simple replaypool class by feeding in observation space
    # shape, action space shape, and replay pool parameters
    replay_pool = utils.SimpleReplayPool(
                                observation_shape=env.observation_space.shape,
                                action_shape=env.action_space.shape,
                                **replay_pool_params)

    # get an object of QFunction class by feeding in the name and q function
    # parameters which contains hidden layer sizes
    q_function = nn.QFunction(name='q_function', **q_function_params)

    # if two_qf specified in algorithm params, set q function2 to another
    # instance of QFunction class, else set it to None
    if algorithm_params.get('two_qf', False):
        print('#debug double q mode!')
        q_function2 = nn.QFunction(name='q_function2', **q_function_params)
    else:
        print('#debug single q mode!')
        q_function2 = None

    # get an object of value function class by feeding in the name and
    # value fn parameters which contains hidden layer sizes
    value_function = nn.ValueFunction(name='value_function',
                                        **value_function_params)

    # get another object of value function class (for target value) by feeding
    # in the name and value fn parameters which contains hidden layer sizes
    target_value_function = nn.ValueFunction(name='target_value_function',
                                            **value_function_params)

    # get an instance of GaussianPolicy by feeding in action dims,
    # reparameterize bool from algorithm params and policy params
    # which contains hidden layer sizes
    policy = nn.GaussianPolicy(action_dim=env.action_space.shape[0],
                            reparameterize=algorithm_params['reparameterize'],
                            **policy_params)

    # initialize sampler object by feeding in env, policy object and replay pool
    # object, this will save all three in sampler and sample prefill steps no
    # of transitions using random uniform policy and save them in pool
    sampler.initialize(env, policy, replay_pool)

    # get an instance of SAC by feeding in the algorithm params which contain
    # temperature, batch size, discount, lr, reparameterize bool, tau, epoch
    # length, number of epochs and two q fn bool
    algorithm = SAC(**algorithm_params)

    # set configuration for tensorflow
    tf_config = tf.ConfigProto(inter_op_parallelism_threads=1, intra_op_parallelism_threads=1)
    tf_config.gpu_options.allow_growth = True  # may need if using GPU

    # create a tf.Session using supplied config
    with tf.Session(config=tf_config):
        # build sac by feeding in gym env, policy object, both q function
        # objects, both value function and target value function objects
        algorithm.build(env=env,
                        policy=policy,
                        q_function=q_function,
                        q_function2=q_function2,
                        value_function=value_function,
                        target_value_function=target_value_function)

        # run sac for n_epochs (each epoch has epoch length timesteps)
        for epoch in algorithm.train(sampler,
                                    n_epochs=algorithm_params.get('n_epochs',
                                                                1000)):
            # Logging stuff
            # TODO: what is this?
            logz.log_tabular('Iteration', epoch)
            for k, v in algorithm.get_statistics().items():
                logz.log_tabular(k, v)
            for k, v in replay_pool.get_statistics().items():
                logz.log_tabular(k, v)
            for k, v in sampler.get_statistics().items():
                logz.log_tabular(k, v)
            logz.dump_tabular()

def main():
    parser = argparse.ArgumentParser()
    # gym environment to use
    parser.add_argument('--env_name', type=str, default='HalfCheetah-v2')

    # experiment name to use
    parser.add_argument('--exp_name', type=str, default=None)

    # number used to get seeds in increments of 10
    parser.add_argument('--seed', type=int, default=1)

    # number of experiments to run (how many seeds will be evaluated)
    parser.add_argument('--n_experiments', '-e', type=int, default=1)
    args = parser.parse_args()

    data_path = os.path.join(os.path.dirname(os.path.realpath(__file__)), 'data')

    # use log directory sac_env_exp_datetime
    if not (os.path.exists(data_path)):
        os.makedirs(data_path)
    logdir = 'sac_' + args.env_name + '_' + args.exp_name + '_' + time.strftime("%d-%m-%Y_%H-%M-%S")
    logdir = os.path.join(data_path, logdir)

    processes = []

    # CHANGED DEFAULT
    for e in range(1):#args.n_experiments):
        seed = args.seed + 10*e
        print('Running experiment with seed %d'%seed)

        def train_func():
            # gym environment name, experiment name, seed and logdirectory
            # is fed in
            train_SAC(
                env_name=args.env_name,
                exp_name=args.exp_name,
                seed=seed,
                logdir=os.path.join(logdir, '%d' % seed),
            )
        # # Awkward hacky process runs, because Tensorflow does not like
        # # repeatedly calling train_AC in the same thread.
        p = Process(target=train_func, args=tuple())
        p.start()
        processes.append(p)
        # if you comment in the line below, then the loop will block
        # until this process finishes
        # p.join()

    for p in processes:
        p.join()

if __name__ == '__main__':
    main()
