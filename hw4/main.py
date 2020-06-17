import os
import argparse
import time

# TODO: why import custom env?
from half_cheetah_env import HalfCheetahEnv
from logger import logger
from model_based_rl import ModelBasedRL

parser = argparse.ArgumentParser()
parser.add_argument('question', type=str, choices=('q1, q2, q3'))
parser.add_argument('--exp_name', type=str, default=None)

# env to use, only HalfCheetah allowed
parser.add_argument('--env', type=str, default='HalfCheetah', choices=('HalfCheetah',))
parser.add_argument('--render', action='store_true')

# horizon for model predictive control
parser.add_argument('--mpc_horizon', type=int, default=15)

# number of random action sequences to evaluate while doing mpc
parser.add_argument('--num_random_action_selection', type=int, default=4096)

# number of layer in nn, used in dynamics model, that predicts next state
# given current state and action
parser.add_argument('--nn_layers', type=int, default=1)
args = parser.parse_args()

# get path to data directory in current folder
data_dir = os.path.join(os.path.dirname(os.path.realpath(__file__)), 'data')

# set exp_name as env_question_exp_name + datetime (optional)
exp_name = '{0}_{1}_{2}'.format(args.env,
                                args.question,
                                args.exp_name if args.exp_name else time.strftime("%d-%m-%Y_%H-%M-%S"))

# create exp dir if does not exist already
exp_dir = os.path.join(data_dir, exp_name)
assert not os.path.exists(exp_dir),\
    'Experiment directory {0} already exists. Either delete the directory, or run the experiment with a different name'.format(exp_dir)
os.makedirs(exp_dir, exist_ok=True)

# TODO: what is this?
logger.setup(exp_name, os.path.join(exp_dir, 'log.txt'), 'debug')

# create a dict of env: env_object, and get env_object by dict[env]
env = {
    'HalfCheetah': HalfCheetahEnv()
}[args.env]

# note: seeds are not fixed for anything!, expect results to vary.

# get a ModelBasedRL object by feeding in custom env, render, horizon, sequence
# count, and no of neural network layers
mbrl = ModelBasedRL(env=env,
                    render=args.render,
                    mpc_horizon=args.mpc_horizon,
                    num_random_action_selection=args.num_random_action_selection,
                    nn_layers=args.nn_layers,
                    optimization_method='Random Shooting')

# create a dictionary of references to methods implementing questions,
# and only retrieve single reference specified in args.question
run_func = {
    'q1': mbrl.run_q1,
    'q2': mbrl.run_q2,
    'q3': mbrl.run_q3
}[args.question]

# run specified question
run_func()
