import argparse
import gym
# wrappers are used to transform an environemt in a modular way
from gym import wrappers
import os.path as osp
import random
import numpy as np
import tensorflow as tf
import tensorflow.contrib.layers as layers

import dqn
from dqn_utils import *
from atari_wrappers import *


def atari_model(img_in, num_actions, scope, reuse=False):
    # as described in https://storage.googleapis.com/deepmind-data/assets/papers/DeepMindNature14236Paper.pdf
    """
    Defines operations (a network) to compute q value of a state (supplied image)
    and (all possible action) pair
    i.e. we get q(s,a1), q(s,a2) .. q(s,an) (q values of all possible actions
    from current state)

    img_in: image vector [bs, h, w, c * hist_len],
            normalized from [0 - 255] -> [0, 1] before feeding in (as floats)
    num_actions: number of actions
    scope: scope to use for defining this network
    reuse: whether to reuse variables
    """
    # reuse argument modified to be compatible with tf 1.13x
    reuse = tf.AUTO_REUSE if reuse == True else None
    with tf.variable_scope(scope, reuse=reuse):
        # set out to image
        out = img_in
        # defines convolutional neural network
        with tf.variable_scope("convnet"):
            # original architecture
            """
            Stack 3 layers of convolution with following specs

            num_outputs: (32, 64, 64) no of different filters to use
            kernel_size: (8, 4, 3) kernel size to use for convolution
            stride: (4, 2, 1) stride size (how much to move conv kernel) for conv
            activation: (relu for all layers) activation to use after convolution
            """
            out = layers.convolution2d(out, num_outputs=32, kernel_size=8, stride=4, activation_fn=tf.nn.relu)
            out = layers.convolution2d(out, num_outputs=64, kernel_size=4, stride=2, activation_fn=tf.nn.relu)
            out = layers.convolution2d(out, num_outputs=64, kernel_size=3, stride=1, activation_fn=tf.nn.relu)

        # flattens the output treating first dimension as batch
        # so we get a one d vector for each element in batch
        out = layers.flatten(out)

        # defines fully connected network to compute value
        with tf.variable_scope("action_value"):
            """
            create fc with activation relu of hidden units 512
            then get output with fc of output size num actions (action value for
            each action)
            """
            out = layers.fully_connected(out, num_outputs=512,         activation_fn=tf.nn.relu)
            out = layers.fully_connected(out, num_outputs=num_actions, activation_fn=None)

        return out

def atari_learn(env,
                session,
                num_timesteps):
    """
    env: gym environment with wrapper
    session: tensorflow session
    num_timesteps: number of total timesteps default: 2e8 (200 million)
    """
    # This is just a rough estimate
    # it makes an assumption that no of iterations will be 4 times less than ts
    num_iterations = float(num_timesteps) / 4.0

    # a multiplier for the learning rate schedule
    # this increases lr uniformly to be multiplier times at every timestep
    lr_multiplier = 1.0

    # get a piecewise schedule (by default using linear interpolation) for lr
    # start from 1e-4 and decay to 5e-5 (very low compared to policy gradient)
    lr_schedule = PiecewiseSchedule([
                                         (0,                   1e-4 * lr_multiplier),
                                         (num_iterations / 10, 1e-4 * lr_multiplier),
                                         (num_iterations / 2,  5e-5 * lr_multiplier),
                                    ],
                                    outside_value=5e-5 * lr_multiplier)

    # A named tuple in dqn.py to save arguments related to the optimizer,
    # type of optimizer, epsilon is value added to sqrt of second moment,
    # to keep update from blowing up when second moment is too low
    # lr_schedule: learning rate schedule to use
    optimizer = dqn.OptimizerSpec(
        constructor=tf.train.AdamOptimizer,
        kwargs=dict(epsilon=1e-4),
        lr_schedule=lr_schedule
    )

    # check if total number of timesteps according to
    # wrapper exceed num_timesteps (default 2e8)
    def stopping_criterion(env, t):
        # notice that here t is the number of steps of the wrapped env,
        # which is different from the number of steps in the underlying env
        return get_wrapper_by_name(env, "Monitor").get_total_steps() >= num_timesteps

    # A piecewise shedule for exploration (this is epsilon)
    # start from 1 and decay to 1e-2
    exploration_schedule = PiecewiseSchedule(
        [
            (0, 1.0),
            (1e6, 0.1),
            (num_iterations / 2, 0.01),
        ], outside_value=0.01
    )

    # supply arguments to dqn.py learn, used by Qlearner class
    dqn.learn(
        env=env,
        q_func=atari_model,
        optimizer_spec=optimizer,
        session=session,
        exploration=exploration_schedule,
        stopping_criterion=stopping_criterion,
        replay_buffer_size=1000000,
        batch_size=32,
        gamma=0.99,
        learning_starts=50000,
        learning_freq=4,
        frame_history_len=4,
        target_update_freq=10000,
        grad_norm_clipping=10,
        double_q=True,
        polyak=0
    )
    # close env
    env.close()

def get_available_gpus():
    """
    gets a list of available gpus
    """
    from tensorflow.python.client import device_lib
    local_device_protos = device_lib.list_local_devices()
    return [x.physical_device_desc for x in local_device_protos if x.device_type == 'GPU']

def set_global_seeds(i):
    """
    set seeds for tf, numpy and python random module

    i: seed to use
    """
    try:
        import tensorflow as tf
    except ImportError:
        pass
    else:
        tf.set_random_seed(i)
    np.random.seed(i)
    random.seed(i)

def get_session():
    """
    Creates a tensorflow tf.Session() object according to configuration
    and returns it

    note: does 'not' initialize global variables
    """
    tf.reset_default_graph()
    tf_config = tf.ConfigProto(
        inter_op_parallelism_threads=1,
        intra_op_parallelism_threads=1)
    # tf_config.gpu_options.allow_growth = True # may need if using GPU
    session = tf.Session(config=tf_config)
    print("AVAILABLE GPUS: ", get_available_gpus())
    return session

def get_env(task, seed):
    """
    Returns the environment object with custom wrapper and monitoring enabled.

    task: unused
    seed: random seed to use
    """
    # create gym environment
    env = gym.make('PongNoFrameskip-v4')

    # set seed for tf, np, gym and random
    set_global_seeds(seed)
    env.seed(seed)

    # sets the export directory
    # agent's gameplay videos and video attributes are stored in this dir
    expt_dir = '/tmp/hw3_vid_dir2/'

    # create a wrapper monitor logging to above directory
    # force deletes existing data, it can be used to record video and stats
    env = wrappers.Monitor(env, osp.join(expt_dir, "gym"), force=True)

    # Overrides some behavior of simulator, like clipping rewards to [-1,0,1]
    # and resizing the frames
    env = wrap_deepmind(env)

    # return gym environment
    return env

def main():
    # Get Atari games.
    task = gym.make('PongNoFrameskip-v4')

    # Run training
    # get a random seed and print it
    #seed = random.randint(0, 9999)

    seed = 6932
    print('random seed = %d' % seed)

    # get a gym environment with custom wrapper
    env = get_env(task, seed)

    # get a tf.Session() object
    session = get_session()

    # run atari learning
    atari_learn(env, session, num_timesteps=2e8)

if __name__ == "__main__":
    main()
