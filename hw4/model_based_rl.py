import os
import time

import numpy as np
import matplotlib.pyplot as plt

from model_based_policy import CrossEntropyPolicy, ModelBasedPolicy
import utils
from logger import logger
from timer import timeit


class ModelBasedRL(object):

    def __init__(self,
                 env,
                 num_init_random_rollouts=10,
                 max_rollout_length=500,
                 num_onplicy_iters=10,
                 num_onpolicy_rollouts=10,
                 training_epochs=60,
                 training_batch_size=512,
                 render=False,
                 mpc_horizon=15,
                 num_random_action_selection=4096,
                 nn_layers=1,
                 optimization_method='Random Shooting'):
        """
        env: gym env to use
        num_init_random_rollouts: no of random rollouts initially
        max_rollout_length: maximum length of a single rollout
        num_onplicy_iters: number of onpolicy iters TODO: what is this?
        num_onpolicy_rollouts: number of onpolicy rollouts TODO: what is this?
        training epochs: number of training epochs
        training batch size: batch size used for training
        render: whether to render the environment
        mpc_horizon: horizon length for planning via mpc
        num_random_action_selection: length of random sequence to evaluate with
                                    model
        nn_layers: number of layers in nn
        optimization method: optimization method to use (Random / Cross Entropy)
        """
        # save env and max rollout length
        self._env = env
        self._max_rollout_length = max_rollout_length

        # save number of onpolicy rollouts and iters
        self._num_onpolicy_iters = num_onplicy_iters
        self._num_onpolicy_rollouts = num_onpolicy_rollouts

        # save number of training epochs and batch size
        self._training_epochs = training_epochs
        self._training_batch_size = training_batch_size

        # save rendering status
        self._render = render

        # save num_init_random_rollouts for get same number of rollouts
        # to evaluate using trained policy in q2
        self._num_init_random_rollouts = num_init_random_rollouts

        # TODO: what is this?
        logger.info('Gathering random dataset')

        # generate a random dataset of specified number of random rollouts
        # by using random policy
        self._random_dataset = self._gather_rollouts(utils.RandomPolicy(env),
                                                     num_init_random_rollouts)

        # TODO: what is this?
        logger.info('Creating policy')

        # get a policy by feeding in env, random dataset, planning horizon, and
        # number of random action sequences to consider for mpc
        if optimization_method == 'Random Shooting':
            self._policy = ModelBasedPolicy(env,
                                        self._random_dataset,
                                        horizon=mpc_horizon,
                                        num_random_action_selection=num_random_action_selection)
        elif optimization_method == 'Cross Entropy Method':
            self._policy = CrossEntropyPolicy(env,
                                        self._random_dataset,
                                        horizon=mpc_horizon,
                                        num_random_action_selection=num_random_action_selection)
        else:
            print('Invalid optimization method: {}, exiting'.format(optimization_method))
            exit()

        # print type of policy being used
        print('#debug policy: ', type(self._policy))

        # TODO: what is this?
        timeit.reset()
        timeit.start('total')

    def _gather_rollouts(self, policy, num_rollouts):
        """
        policy: an object having get_action(state) method to get action given
                state
        num_rollouts: no of rollouts to perform in the simulator using policy
        """
        # get a utils.Dataset object
        dataset = utils.Dataset()

        for _ in range(num_rollouts):
            # obtain reset state for simulator
            state = self._env.reset()

            # set done status to false and timesteps to zero
            done = False
            t = 0

            # print rollout number and save start time
            print('rollout: ', _)
            time_rs = time.time()


            while not done:
                # render the simulator if specified
                if self._render:
                    # TODO: what is this?
                    timeit.start('render')
                    self._env.render()
                    timeit.stop('render')

                # get action corresponding to current state using specified policy
                timeit.start('get action')
                action = policy.get_action(state)
                timeit.stop('get action')

                # take a step using action selected, save next_state, reward
                # and done status
                timeit.start('env step')
                next_state, reward, done, _ = self._env.step(action)
                timeit.stop('env step')

                # set done status to True if simulator ended or reached max
                # rollout length specified
                done = done or (t >= self._max_rollout_length)

                # add state, action, next_state, reward and done status to
                # dataset
                dataset.add(state, action, next_state, reward, done)

                # set current state to next state and increment timesteps
                state = next_state
                t += 1

            # print time of one rollout
            print(time.time()-time_rs)

        # return created dataset
        return dataset

    def _train_policy(self, dataset):
        """
        Train the model-based policy

        implementation details:
            (a) Train for self._training_epochs number of epochs
            (b) The dataset.random_iterator(...)  method will iterate through the dataset once in a random order
            (c) Use self._training_batch_size for iterating through the dataset
            (d) Keep track of the loss values by appending them to the losses array
        """
        timeit.start('train policy')

        # hold loss for each gradient 'step'
        losses = []

        ### PROBLEM 1
        ### YOUR CODE HERE

        # Train for self._training_epochs
        for iter in range(self._training_epochs):

            # go over dataset randomly with batches of size supplied
            for (states, actions, next_states, _, _) in dataset.random_iterator(self._training_batch_size):

                # train for one step of gradient descent on batch,
                # and append the loss
                loss = self._policy.train_step(states, actions, next_states)
                losses.append(loss)

        # Uncomment next line to print final losses array
        # print(losses)

        logger.record_tabular('TrainingLossStart', losses[0])
        logger.record_tabular('TrainingLossFinal', losses[-1])

        timeit.stop('train policy')

    def _log(self, dataset):
        # TODO: what is this?
        timeit.stop('total')
        dataset.log()
        logger.dump_tabular(print_func=logger.info)
        logger.debug('')
        for line in str(timeit).split('\n'):
            logger.debug(line)
        timeit.reset()
        timeit.start('total')

    def run_q1(self):
        """
        Train on a dataset, and see how good the learned dynamics model's predictions are.

        implementation details:
            (i) Train using the self._random_dataset
            (ii) For each rollout, use the initial state and all actions to predict the future states.
                 Store these predicted states in the pred_states list.
                 NOTE: you should *not* be using any of the states in states[1:]. Only use states[0]
            (iii) After predicting the future states, we have provided plotting code that plots the actual vs
                  predicted states and saves these to the experiment's folder. You do not need to modify this code.
        """
        # TODO: what is this?
        logger.info('Training policy....')
        ### PROBLEM 1
        ### YOUR CODE HERE

        # Train policy using initial dataset to learn dynamics
        self._train_policy(self._random_dataset)

        #raise NotImplementedError

        # TODO: what is this?
        logger.info('Evaluating predictions...')

        # iterate over dataset, one rollout at a time, getting just the current
        # state and action, with r_num corresponding to the rollout number
        for r_num, (states, actions, _, _, _) in enumerate(self._random_dataset.rollout_iterator()):

            # hold predicted next states
            pred_states = []

            ### PROBLEM 1
            ### YOUR CODE HERE

            # get the first state of the trajectory
            cur_state = states[0]

            # predict states beginning with the first state and all actions
            # provided
            for ac in actions:
                # append the next state prediction to pred states
                pred_states.append(self._policy.predict(cur_state, ac))

                # set current state to predicted next state
                cur_state = pred_states[-1]

            # convert list to numpy arrays
            # TODO: conversion for states may not be needed, already a np array
            states = np.asarray(states)
            pred_states = np.asarray(pred_states)

            # get dimension of state
            state_dim = states.shape[1]

            # TODO: what is this? (plotting related)
            rows = int(np.sqrt(state_dim))
            cols = state_dim // rows
            f, axes = plt.subplots(rows, cols, figsize=(3*cols, 3*rows))
            f.suptitle('Model predictions (red) versus ground truth (black) for open-loop predictions')
            for i, (ax, state_i, pred_state_i) in enumerate(zip(axes.ravel(), states.T, pred_states.T)):
                ax.set_title('state {0}'.format(i))
                ax.plot(state_i, color='k')
                ax.plot(pred_state_i, color='r')
            plt.tight_layout()
            plt.subplots_adjust(top=0.90)
            f.savefig(os.path.join(logger.dir, 'prediction_{0:03d}.jpg'.format(r_num)), bbox_inches='tight')

        # TODO: what is this?
        logger.info('All plots saved to folder')

    def run_q2(self):
        """
        Train the model-based policy on a random dataset, and evaluate the performance of the resulting policy
        """
        # this feeds in random initial data collected during model init,
        # and logs the statistics, as the rewards are saved in the
        # dataset object, there is no need to run the random policy again
        logger.info('Random policy')
        self._log(self._random_dataset)

        # TODO: what is this?
        logger.info('Training policy....')

        ### PROBLEM 2
        ### YOUR CODE HERE

        # Using the collected dataset from the random policy, now `train` the
        # dynamics model. Policy gets better as when we use
        # self._policy.get_action() it uses mpc on these trained dynamics
        self._train_policy(self._random_dataset)

        # TODO: what is this?
        logger.info('Evaluating policy...')

        ### PROBLEM 2
        ### YOUR CODE HERE

        # get dataset of trajectories produced by running trained
        # policy in simulator
        eval_dataset = self._gather_rollouts(self._policy,
                                            self._num_init_random_rollouts)

        # feed in the dataset collected using trained policy to evaluate
        # it's performance
        logger.info('Trained policy')
        self._log(eval_dataset)

    def run_q3(self):
        """
        Starting with the random dataset, train the policy on the dataset, gather rollouts with the policy,
        append the new rollouts to the existing dataset, and repeat
        """
        # get the initial random policy dataset
        dataset = self._random_dataset

        # TODO: what is this?
        itr = -1
        logger.info('Iteration {0}'.format(itr))
        logger.record_tabular('Itr', itr)

        # evaluate random policy by logging statistics of the dataset
        # collected using it
        self._log(dataset)

        for itr in range(self._num_onpolicy_iters + 1):
            logger.info('Iteration {0}'.format(itr))
            logger.record_tabular('Itr', itr)

            ### PROBLEM 3
            ### YOUR CODE HERE
            logger.info('Training policy...')
            # train dynamics on dataset
            self._train_policy(dataset)

            ### PROBLEM 3
            ### YOUR CODE HERE
            logger.info('Gathering rollouts...')

            # get a new dataset by rolling out policy in simulator
            # that uses mpc on trained dynamics
            new_dataset = self._gather_rollouts(self._policy,
                                                self._num_init_random_rollouts)

            ### PROBLEM 3
            ### YOUR CODE HERE
            logger.info('Appending dataset...')

            # append new_dataset to dataset to aggregate data, using this
            # the dynamics model can learn more about the state distribution
            # it encounters, improving performance when using mpc on it
            dataset.append(new_dataset)

            # log dataset stats collected using latest trained dynamics + mpc
            self._log(new_dataset)
