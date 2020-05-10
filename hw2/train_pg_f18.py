"""
Original code from John Schulman for CS294 Deep Reinforcement Learning Spring 2017
Adapted for CS294-112 Fall 2017 by Abhishek Gupta and Joshua Achiam
Adapted for CS294-112 Fall 2018 by Michael Chang and Soroush Nasiriany
"""
import numpy as np
import tensorflow as tf
import tensorflow_probability as tfp
import gym
import logz
import os
import time
import inspect
import random
from math import ceil
from multiprocessing import Process

# Utilities
def match_distribution(arr, req_mean=0., req_std=1.):
    """
    Matches the mean and standard deviation of
    given arr to provided values

    arr: array to manipulate
    req_mean: value to shift the mean to
    req_std: required spread
    """
    # zero center the array by subtracting mean and dividing by std
    arr = (arr - np.mean(arr)) / (np.std(arr) + 1e-8)

    # shift the mean and std to the target values
    arr = req_mean + (arr * (req_std + 1e-8))

    return arr

def get_batch(data, batch_no, batch_size):
    """
    Generates to batch by slicing the data

    data: data to produce batch from
    batch_no: index of batch to produce
    batch_size: size of batch to produce
    """
    return data[batch_no * batch_size : (batch_no + 1) * batch_size]

def build_mlp(input_placeholder, output_size, scope, n_layers, size,
                activation=tf.tanh, output_activation=None):
    """
        Builds a feedforward neural network

        arguments:
            input_placeholder: placeholder variable for the state (batch_size, input_size)
            output_size: size of the output layer
            scope: variable scope of the network
            n_layers: number of hidden layers
            size: dimension of the hidden layer
            activation: activation of the hidden layers
            output_activation: activation of the output layers

        returns:
            output placeholder of the network (the result of a forward pass)

        Hint: use tf.layers.dense
    """
    with tf.variable_scope(scope) as scope:
        # define array to hold layers and add input layer to it
        layer_array = []
        layer_array.append(tf.layers.dense(input_placeholder, size,
                                            activation, name='dense0'))

        # add n_layers hidden layers to it
        for layer_num in range(1,n_layers):
            # create new layer taking previous layer's output as input
            layer_array.append(tf.layers.dense(layer_array[layer_num-1], size,
                                                activation,
                                                name='dense'+str(layer_num)))

        # add the output layer having no activation
        output = tf.layers.dense(layer_array[-1], output_size,
                                output_activation, name='output')

    return output


def pathlength(path):
    """
    Get pathlength for a trajectory

    path: dict containing observations, actions
          and rewards for a trajectory
    """
    return len(path["reward"])


def setup_logger(logdir, locals_):
    # Configure output directory for logging
    logz.configure_output_dir(logdir)

    # Log experimental parameters
    args = inspect.getargspec(train_PG)[0]
    params = {k: locals_[k] if k in locals_ else None for k in args}
    logz.save_params(params)


def flatten_array(arr):
    """
    Generate flat list from list of variable length 1-d lists
    [[1,2], --> [1,2,3,4,5]
    [3,4,5]]

    arr: list to flatten
    """
    # generate flat list from list of variable length 1-d lists
    flat_list = []
    for one_d_list in arr:
        for elem in one_d_list:
            flat_list.append(elem)
    return np.asarray(flat_list)


# Class for Policy Gradient
class Agent(object):
    """
    Defines computation graph, samples trajectories,
    estimates returns, and updates policy parameters
    """
    def __init__(self, computation_graph_args,
                sample_trajectory_args, estimate_return_args):
        """
        Init the agent

        computation_graph_args: dict containing args for computation graph
        sample_trajectory_args: dict containing args for sampling trajectories
        estimate_return_args: dict containing args for estimating returns
        """

        # similar to super().__init__()
        super(Agent, self).__init__()

        # get observation and action dims
        self.ob_dim = computation_graph_args['ob_dim']
        self.ac_dim = computation_graph_args['ac_dim']

        # whether actions are discrete or continuous
        self.discrete = computation_graph_args['discrete']

        # no of hidden units in each layer and number of layers
        self.size = computation_graph_args['size']
        self.n_layers = computation_graph_args['n_layers']

        # get the learning rate for optimizer
        self.learning_rate = computation_graph_args['learning_rate']

        # whether to show simulator animations
        self.animate = sample_trajectory_args['animate']

        # get the max path length and min timesteps per batch (batch size)
        self.max_path_length = sample_trajectory_args['max_path_length']
        self.min_timesteps_per_batch = sample_trajectory_args['min_timesteps_per_batch']

        # discount factor and whether to use future rewards only
        self.gamma = estimate_return_args['gamma']
        self.reward_to_go = estimate_return_args['reward_to_go']

        # whether to use nn baselines and normalize advantages
        self.nn_baseline = estimate_return_args['nn_baseline']
        self.normalize_advantages = estimate_return_args['normalize_advantages']

        # gstep for tensorboard summaries
        self.gstep = 0


    def init_tf_sess(self):
        """Initialize the variables"""
        # set parallelism
        tf_config = tf.ConfigProto(inter_op_parallelism_threads=1,
                                    intra_op_parallelism_threads=1)

        # create tf session with chosen settings
        # now we can access session using self.sess
        self.sess = tf.Session(config=tf_config)
        self.sess.__enter__() # equivalent to `with self.sess:`

        # initialize global variables
        tf.global_variables_initializer().run() #pylint: disable=E1101

        # create a event writer and add the graph to it
        self.writer = tf.summary.FileWriter('./graphs/policy-gradient',
                                        tf.get_default_graph())


    def define_placeholders(self):
        """
            Placeholders for batch batch observations / actions / advantages in policy gradient
            loss function.

            returns:
                sy_ob_no: placeholder for observations
                sy_ac_na: placeholder for actions
                sy_adv_n: placeholder for advantages

                _no - this tensor should have shape (batch self.size /n/, observation dim)
                _na - this tensor should have shape (batch self.size /n/, action dim)
                _n  - this tensor should have shape (batch self.size /n/)

                Note: batch self.size /n/ is defined at runtime, and until then, the shape for that axis
                is None
        """
        # placeholder for observations
        sy_ob_no = tf.placeholder(shape=[None, self.ob_dim], name="ob",
                                    dtype=tf.float32)

        # placeholder for actions
        if self.discrete:
            # 1-d vector contains index of action for each query state
            sy_ac_na = tf.placeholder(shape=[None, ], name="ac", dtype=tf.int32)
        else:
            # this will contain action of dims ac_dim according
            # to env, sampled from a cont distribution
            sy_ac_na = tf.placeholder(shape=[None, self.ac_dim], name="ac",
                                        dtype=tf.float32)

        # placeholder for advantages, 1-d vector with a value for each state
        sy_adv_n = tf.placeholder(shape=[None, ], name='adv', dtype=tf.float32)

        return sy_ob_no, sy_ac_na, sy_adv_n


    def policy_forward_pass(self, sy_ob_no):
        """ Constructs the symbolic operation for the policy network outputs,
            which are the parameters of the policy distribution p(a|s)

            Takes in as input observation and gives as output parameters
            of the distribution over actions given the observation

            arguments:
                sy_ob_no: (batch_size, self.ob_dim)

            returns:
                the parameters of the policy.

                if discrete, the parameters are the logits of a categorical distribution
                    over the actions
                    sy_logits_na: (batch_size, self.ac_dim)
                    ac_dim here means no of actions

                if continuous, the parameters are a tuple (mean, log_std) of a Gaussian
                    distribution over actions. log_std should just be a trainable
                    variable, not a network output.
                    sy_mean: (batch_size, self.ac_dim)
                    sy_logstd: (self.ac_dim,)

            Hint: use the 'build_mlp' function to output the logits (in the discrete case)
                and the mean (in the continuous case).
                Pass in self.n_layers for the 'n_layers' argument, and
                pass in self.size for the 'size' argument.
        """
        if self.discrete:
            # define operation to get action logits using nn of given specs
            sy_logits_na = build_mlp(sy_ob_no, self.ac_dim, 'discrete_logits',
                                    self.n_layers, self.size) #(bs, num actions)
            return sy_logits_na
        else:
            # define operation to get mean of action space for each observation
            sy_mean = build_mlp(sy_ob_no, self.ac_dim, 'gaussian_mean',
                                 self.n_layers, self.size) #(bs, ac_dim)

            # create trainable variable for log standard deviation
            sy_logstd = tf.get_variable('logstd', dtype=tf.float32,
                                        shape=(self.ac_dim,),
                                        initializer=tf.truncated_normal_initializer(),
                                        trainable=True) #(ac_dim,)

            return (sy_mean, sy_logstd)


    def sample_action(self, policy_parameters):
        """ Constructs a symbolic operation for stochastically sampling from the policy
            distribution

            arguments:
                policy_parameters
                    if discrete: logits of a categorical distribution over actions
                        sy_logits_na: (batch_size, self.ac_dim)
                    if continuous: (mean, log_std) of a Gaussian distribution over actions
                        sy_mean: (batch_size, self.ac_dim)
                        sy_logstd: (self.ac_dim,)

            returns:
                sy_sampled_ac:
                    if discrete: (batch_size,)
                    if continuous: (batch_size, self.ac_dim)

            Hint: for the continuous case, use the reparameterization trick:
                 The output from a Gaussian distribution with mean 'mu' and std 'sigma' is

                      mu + sigma * z,         z ~ N(0, I)

                 This reduces the problem to just sampling z. (Hint: use tf.random_normal!)
        """
        if self.discrete:
            # the policy parameters correspond to raw action logits for each obs
            sy_logits_na = policy_parameters

            # choose action by sampling from distribution having probabilities
            # according to logits
            sy_sampled_ac = tf.transpose(tf.random.categorical(logits=sy_logits_na,
                                                            num_samples=1))[0]


        else:
            # unpack the policy parameters tuple to means and logstd
            sy_mean, sy_logstd = policy_parameters

            # random noise of same shape as means
            noise = tf.random_normal(shape = tf.shape(sy_mean))

            # sample using reparameterization trick
            sy_sampled_ac = sy_mean + (tf.math.exp(sy_logstd) * noise)

        return sy_sampled_ac


    def get_log_prob(self, policy_parameters, sy_ac_na):
        """ Constructs a symbolic operation for computing the log probability
            of a set of actions that were actually taken according to the policy

            arguments:
                policy_parameters
                    if discrete: logits of a categorical distribution over actions
                        sy_logits_na: (batch_size, self.ac_dim)
                    if continuous: (mean, log_std) of a Gaussian distribution over actions
                        sy_mean: (batch_size, self.ac_dim)
                        sy_logstd: (self.ac_dim,)

                sy_ac_na:
                    if discrete: (batch_size,)
                    if continuous: (batch_size, self.ac_dim)

            returns:
                sy_logprob_n: (batch_size)

            Hint:
                For the discrete case, use the log probability under a categorical distribution.
                For the continuous case, use the log probability under a multivariate gaussian.
        """
        if self.discrete:
            # get logits of dims (bs, no of actions)
            sy_logits_na = policy_parameters

            # convert max indices to their one hot encoding, feed sy_ac_na
            index_to_nd = tf.one_hot(sy_ac_na, depth=self.ac_dim)

            # get the log probability of the selected actions, multiply
            # by -ve to get it as positive (same as cont.)
            sy_logprob_n = -1 * tf.nn.softmax_cross_entropy_with_logits(
                                                            labels=index_to_nd,
                                                            logits=sy_logits_na)

            sy_logprob_n = tf.cast(sy_logprob_n, dtype=tf.float32)

        else:
            # unpack the policy parameters tuple to means and logstd
            sy_mean, sy_logstd = policy_parameters

            # create a multivariate gaussian distribution with means predicted
            # by nn and use trainable logstd to define std of each dimension
            mvn = tfp.distributions.MultivariateNormalDiag(loc=sy_mean,
                                                        scale_diag=tf.math.exp(
                                                        sy_logstd))

            # get log prob of selected actions from probability distribution
            sy_logprob_n = mvn.log_prob(sy_ac_na, name='get_log_probability')

            sy_logprob_n = tf.cast(sy_logprob_n, dtype=tf.float32)

        return sy_logprob_n

    def summary(self):
        """
        Defines summary operations for tensorboard
        Summaries for pseudo loss per update
        state dependent baseline loss per update
        and average reward per update

        note: does not work when using multiple seeds
        """
        with tf.name_scope('summaries'):
            self.pseudo_loss_summary = tf.summary.scalar('pseudo_loss',
                                                        self.pseudo_loss)
            # add operation for baseline loss summary if using baselines
            if self.nn_baseline:
                self.baseline_loss_summary = tf.summary.scalar('baseline_ loss',
                                                            self.baseline_loss)
                self.baseline_updates_summary = tf.summary.scalar('baseline_updates',
                                                            self.baseline_updates)
                self.epoch_baseline_summary = tf.summary.scalar('baseline_epochs',
                                                            self.epoch_baseline)


    def build_computation_graph(self):
        """
            Notes on notation:

            Symbolic variables have the prefix sy_, to distinguish them from the numerical values
            that are computed later in the function

            Prefixes and suffixes:
            ob - observation
            ac - action
            _no - this tensor should have shape (batch self.size /n/, observation dim)
            _na - this tensor should have shape (batch self.size /n/, action dim)
            _n  - this tensor should have shape (batch self.size /n/)

            Note: batch self.size /n/ is defined at runtime, and until then, the shape for that axis
            is None

            ----------------------------------------------------------------------------------
            loss: a function of self.sy_logprob_n and self.sy_adv_n that we will differentiate
                to get the policy gradient.
        """
        # get placeholders for observations, actions and advantages
        # action ph is used to fool network into thinking actions are not from nn
        # advantage ph is used to feed in the adv computed by compute_advantage()
        self.sy_ob_no, self.sy_ac_na, self.sy_adv_n = self.define_placeholders()
        # sy_adv_na dims: (bs, 1) #TO CHANGE BUG!!

        # policy takes in observations and produces
        # a distribution over action space
        self.policy_parameters = self.policy_forward_pass(self.sy_ob_no)

        # define operation to sample actions from this action distribution
        # called in Agent.sample_trajectory() where we generate a rollout.
        self.sy_sampled_ac = self.sample_action(self.policy_parameters)

        # define operation to compute the logprob of the actions that were
        # actually taken by the policy, This is used in the loss function.
        self.sy_logprob_n = self.get_log_prob(self.policy_parameters,
                                                self.sy_ac_na) #(bs, 1)
                                                # Potential bug, must be (bs, ) only

        # sy_adv_n is flattened advantage over all timesteps, which contains
        # many trajectories sampled, so this is an unbiased estimator of loss
        self.pseudo_loss = -1 * tf.reduce_mean(self.sy_logprob_n * self.sy_adv_n)

        # define the optimizer operation
        self.update_op = tf.train.AdamOptimizer(
                                                self.learning_rate
                                                ).minimize(self.pseudo_loss)


        #                           ----------PROBLEM 6----------
        # Optional Baseline
        #
        # Define placeholders for targets, a loss function and an update op for fitting a
        # neural network baseline. These will be used to fit the neural network baseline.

        if self.nn_baseline:
            self.baseline_prediction = tf.squeeze(build_mlp(
                                    self.sy_ob_no,
                                    1,
                                    "nn_baseline",
                                    n_layers=self.n_layers,
                                    size=self.size))


            self.sy_target_n = tf.placeholder(shape=[None, ], name='target', dtype=tf.float32)

            # mean squared difference between network's predictions and
            # the provided calculated normalized q values
            self.baseline_loss = tf.losses.mean_squared_error(
                                                            self.sy_target_n,
                                                            self.baseline_prediction
                                                            )

            # optimizer to reduce the baseline loss
            self.baseline_update_op = tf.train.AdamOptimizer(
                                                            self.learning_rate
                                                            ).minimize(
                                                            self.baseline_loss)

            # build operations for summary
            self.baseline_updates = tf.get_variable('baseline_updates', initializer=tf.constant(0))
            self.baseline_updates_add = self.baseline_updates.assign_add(1)
            self.baseline_updates_reset = tf.assign(self.baseline_updates, tf.constant(0))

            self.epoch_baseline = tf.get_variable('baseline_epochs', initializer=tf.constant(0))
            self.epoch_baseline_add = self.epoch_baseline.assign_add(1)
            self.epoch_baseline_reset = tf.assign(self.epoch_baseline, tf.constant(0))

        self.summary()

    def sample_trajectories(self, itr, env):
        """
        Collect paths until we have enough timesteps

        itr: epoch number (to periodically show simulator)
        env: env to create using gym
        """
        # hold total timesteps for which data is collected
        timesteps_this_batch = 0

        # list of dicts containing observations,
        # actions and rewards for each trajectory
        paths = []

        # run till collect enough data
        while True:

            # animate only when paths are not empty and at gaps of 10 iterations
            animate_this_episode=(len(paths)==0 and (itr % 10 == 0)
                                    and self.animate)

            # get a dict of observation, reward and actions then append to paths
            path = self.sample_trajectory(env, animate_this_episode)
            paths.append(path)

            # print pathlength
            eplength = pathlength(path)
            print('#debug eplength: ', eplength)

            # stop gathering data if total timesteps collected exceed batch size
            timesteps_this_batch += eplength
            if timesteps_this_batch > self.min_timesteps_per_batch:
                break

        # return paths and total timesteps for complete sampling
        return paths, timesteps_this_batch


    def sample_trajectory(self, env, animate_this_episode):
        """
        Sample a single trajectory till episode ends

        env: mujoco environment to use
        animate_this_episode: whether to animate this sampling
        """

        # obtain the reset state
        ob = env.reset()

        # hold observations, actions, rewards by policy and no of steps
        obs, acs, rewards = [], [], []
        steps = 0

        # run till end of episode
        while True:
            # animate the episode if required
            if animate_this_episode:
                env.render()
                time.sleep(0.1)

            # append observation on which we will do computations
            obs.append(ob)

            # get the action corresponding to the last observation
            # adding one extra dimension to the observation for batch size
            ac = self.sess.run(self.sy_sampled_ac,
                                feed_dict={self.sy_ob_no: [obs[-1]]})


            #print('#debug ac: ', ac)

            # append action to action list
            if self.discrete:
                acs.append(ac[0])
            else:
                acs.append(ac)

            # run action in simulator and get next state, reward, done status
            ob, rew, done, _ = env.step(acs[-1])

            # append reward for current action
            rewards.append(rew)

            # increment steps and exit if done or steps exceed path length
            steps += 1
            if done or steps == self.max_path_length:
                break

        # format of path dict:
        # format obs: [[obs1], ..] for both
        # format reward: [rew1, ..] for both
        # format action: [ind1, ..] (discrete), [[ac1], ..] (cont.)
        path = {"observation" : np.array(obs, dtype=np.float32),
                "reward" : np.array(rewards, dtype=np.float32),
                "action" : np.array(acs, dtype=np.float32)}

        return path

    def sum_of_rewards(self, re_n):
        """
            Monte Carlo estimation of the Q function.

            let sum_of_path_lengths be the sum of the lengths of the paths sampled from
                Agent.sample_trajectories
            let num_paths be the number of paths sampled from Agent.sample_trajectories

            arguments:
                re_n: length: num_paths. Each element in re_n is a numpy array
                    containing the rewards for the particular path

            returns:
                q_n: shape: (sum_of_path_lengths). A single vector for the estimated q values
                    whose length is the sum of the lengths of the paths

            ----------------------------------------------------------------------------------

            Your code should construct numpy arrays for Q-values which will be used to compute
            advantages (which will in turn be fed to the placeholder you defined in
            Agent.define_placeholders).

            Recall that the expression for the policy gradient PG is

                  PG = E_{tau} [sum_{t=0}^T grad log pi(a_t|s_t) * (Q_t - b_t )]

            where

                  tau=(s_0, a_0, ...) is a trajectory,
                  Q_t is the Q-value at time t, Q^{pi}(s_t, a_t),
                  and b_t is a baseline which may depend on s_t.

            You will write code for two cases, controlled by the flag 'reward_to_go':

              Case 1: trajectory-based PG

                  (reward_to_go = False)

                  Instead of Q^{pi}(s_t, a_t), we use the total discounted reward summed over
                  entire trajectory (regardless of which time step the Q-value should be for).

                  For this case, the policy gradient estimator is

                      E_{tau} [sum_{t=0}^T grad log pi(a_t|s_t) * Ret(tau)]

                  where

                      Ret(tau) = sum_{t'=0}^T gamma^t' r_{t'}.

                  Thus, you should compute

                      Q_t = Ret(tau)

              Case 2: reward-to-go PG

                  (reward_to_go = True)

                  Here, you estimate Q^{pi}(s_t, a_t) by the discounted sum of rewards starting
                  from time step t. Thus, you should compute

                      Q_t = sum_{t'=t}^T gamma^(t'-t) * r_{t'}


            Store the Q-values for all timesteps and all trajectories in a variable 'q_n',
            like the 'ob_no' and 'ac_na' above.
        """
        # if using rewards from future only
        if self.reward_to_go:
            # create a zeros array like re_n, which will hold q_values
            q_n = [np.zeros_like(one_d_arr) for one_d_arr in re_n]

            # iterate over trajectories and then timesteps in trajectories
            for trajectory in range(len(re_n)):
                for timestep in range(len(re_n[trajectory])):

                    # hold value for current timestep
                    cur_value = 0

                    # iterate from current timestep till end, to get q_value
                    # of current timestep acc to r(t) * (y ** (t - t')
                    for reward_index in range(timestep, len(re_n[trajectory])):
                        cur_value += re_n[trajectory][reward_index] * (
                                                                self.gamma ** (
                                                                reward_index -
                                                                timestep))

                    # save value calculated for current timestep
                    q_n[trajectory][timestep] = cur_value

        # if using total reward
        else:
            # create a zeros array like re_n, which will hold q_values
            q_n = [np.zeros_like(one_d_arr) for one_d_arr in re_n]

            # iterate over trajectories
            for trajectory in range(len(re_n)):

                # hold reward for a trajectory
                tr_reward = 0

                # iterate over all timesteps in trajectory, to get total reward
                # of trajectory acc to r(t) * (y ** t)
                for timestep in range(len(re_n[trajectory])):
                    tr_reward += re_n[trajectory][timestep] * (self.gamma
                                                                ** timestep)

                # copy tr_reward to all timesteps of current trajectory
                q_n[trajectory] = q_n[trajectory] + tr_reward

        # flatten q values to single dimension and return
        return flatten_array(q_n)

    def compute_advantage(self, ob_no, q_n):
        """
            Computes advantages by (possibly) subtracting a baseline from the estimated Q values

            let sum_of_path_lengths be the sum of the lengths of the paths sampled from
                Agent.sample_trajectories
            let num_paths be the number of paths sampled from Agent.sample_trajectories

            arguments:
                ob_no: shape: (sum_of_path_lengths, ob_dim)
                q_n: shape: (sum_of_path_lengths). A single vector for the estimated q values
                    whose length is the sum of the lengths of the paths

            returns:
                adv_n: shape: (sum_of_path_lengths). A single vector for the estimated
                    advantages whose length is the sum of the lengths of the paths
        """

        #                           ----------PROBLEM 6----------
        # Computing Baselines
        if self.nn_baseline:
            # If nn_baseline is True, use your neural network to predict reward-to-go
            # at each timestep for each trajectory, and save the result in a variable 'b_n'
            # like 'ob_no', 'ac_na', and 'q_n'.
            #
            # Hint #bl1: rescale the output from the nn_baseline to match the statistics
            # (mean and std) of the current batch of Q-values. (Goes with Hint
            # #bl2 in Agent.update_parameters.

            # get the values for the states from baseline prediction nn
            b_n = self.sess.run(self.baseline_prediction, feed_dict={
                                                            self.sy_ob_no:ob_no})

            # shift the mean and std to match current q values
            b_n = match_distribution(b_n, np.mean(q_n), np.std(q_n))

            # subtract baseline from the advantages
            adv_n = q_n - b_n

        else:
            # use copy, assignment does not create a new object on its own
            adv_n = q_n.copy()

        return adv_n

    def estimate_return(self, ob_no, re_n):
        """
            Estimates the returns over a set of trajectories.

            let sum_of_path_lengths be the sum of the lengths of the paths sampled from
                Agent.sample_trajectories
            let num_paths be the number of paths sampled from Agent.sample_trajectories

            arguments:
                ob_no: shape: (sum_of_path_lengths, ob_dim)
                re_n: length: num_paths. Each element in re_n is a numpy array
                    containing the rewards for the particular path

            returns:
                q_n: shape: (sum_of_path_lengths). A single vector for the estimated q values
                    whose length is the sum of the lengths of the paths
                adv_n: shape: (sum_of_path_lengths). A single vector for the estimated
                    advantages whose length is the sum of the lengths of the paths
        """
        # get q values and advantages for each timestep
        q_n = self.sum_of_rewards(re_n)
        adv_n = self.compute_advantage(ob_no, q_n)

        if self.normalize_advantages:
            # On the next line, implement a trick which is known empirically to reduce variance
            # in policy gradient methods: normalize adv_n to have mean zero and std=1.
            adv_n = match_distribution(adv_n)

        return q_n, adv_n


    def update_parameters(self, ob_no, ac_na, q_n, adv_n):
        """
            Update the parameters of the policy and (possibly) the neural network baseline,
            which is trained to approximate the value function.

            arguments:
                ob_no: shape: (sum_of_path_lengths, ob_dim)
                ac_na: shape: (sum_of_path_lengths).
                q_n: shape: (sum_of_path_lengths). A single vector for the estimated q values
                    whose length is the sum of the lengths of the paths
                adv_n: shape: (sum_of_path_lengths). A single vector for the estimated
                    advantages whose length is the sum of the lengths of the paths

            returns:
                nothing

        """

        #                           ----------PROBLEM 6----------
        # Optimizing Neural Network Baseline
        if self.nn_baseline:
            # If a neural network baseline is used, set up the targets and the inputs for the
            # baseline.
            #
            # Fit it to the current batch in order to use for the next iteration. Use the
            # baseline_update_op you defined earlier.
            #
            # Hint #bl2: Instead of trying to target raw Q-values directly, rescale the
            # targets to have mean zero and std=1. (Goes with Hint #bl1 in
            # Agent.compute_advantage.)


            '''
            ### SGD CODE ###
            # set the batch size and get total number of batches
            batch_size = 128
            no_of_batches = ceil(len(q_n) / batch_size)
            print('#debug no of batches: ', no_of_batches)
            print('#debug batch_size: ', batch_size)

            # reset the number of updates required to achieve convergence
            _upds, _eps = self.sess.run([self.baseline_updates_reset, self.epoch_baseline_reset])

            data = []
            # zip together observations and q values as tuples to shuffle
            for index in range(len(q_n)):
                data.append((ob_no[index], q_n[index]))

            # count number of epochs
            epoch = 0
            baseline_time = time.time()
            # Keep descending till termination criteria reached
            while True:
                # shuffle the dataset and generate separate arrays
                # for observations and q values
                random.shuffle(data)
                ob_no_sgd = []
                q_n_sgd = []

                for index in range(len(data)):
                    ob_no_sgd.append(data[index][0])
                    q_n_sgd.append(data[index][1])

                # iterate over batch
                for batch_no in range(no_of_batches):
                    # generate batch for both
                    ob_no_batch = np.asarray(self.get_batch(ob_no_sgd, batch_no,
                                                batch_size), np.float32)
                    q_n_batch = np.asarray(self.get_batch(q_n_sgd, batch_no,
                                                batch_size), np.float32)

                    # descend on the gradient for batch
                    target_n, baseline_preds, _, baseline_loss = self.sess.run(
                                                            [self.target_debug,
                                                            self.baseline_prediction,
                                                            self.baseline_update_op,
                                                            self.baseline_loss],
                                                            feed_dict={
                                                            self.sy_ob_no:ob_no_batch,
                                                            self.sy_target_n:q_n_batch})

                    # get summary for number of updates
                    upd, upd_summary = self.sess.run([self.baseline_updates_add,
                                                    self.baseline_updates_summary])

                    # print progress at regular intervals
                    if batch_no % (no_of_batches // 2) == 0:
                        #print('#debug target: ', target_n)
                        #print('#debug baseline_preds: ', baseline_preds)
                        #print('#debug baseline_loss: ', baseline_loss)
                        pass

                    # print raw data at end of epoch for debugging
                    if batch_no == no_of_batches - 1:

                        #print('#debug target: ', target_n)
                        #print('#debug baseline_preds: ', baseline_preds)
                        #print('#debug baseline_loss: ', baseline_loss)
                        #print('#debug q_n_batch: ', q_n_batch)
                        pass

                # get baseline loss on complete dataset to check if termination criteria reached
                baseline_loss_after, target_after, baseline_preds_after, baseline_loss_summary, epoch_baseline_add = self.sess.run(
                                                [self.baseline_loss,
                                                self.target_debug,
                                                self.baseline_prediction,
                                                self.baseline_loss_summary,
                                                self.epoch_baseline_add],
                                                feed_dict={
                                                self.sy_ob_no:ob_no,
                                                self.sy_target_n:q_n})


                print('#debug epoch: ', epoch)
                print('#debug target_after: ', target_after)
                print('#debug baseline_preds_after: ', baseline_preds_after)
                print('#debug baseline_loss_after: ', baseline_loss_after)
                #print('#debug sanity baseline loss should be: ',
                #                    np.mean((target_after-baseline_preds_after)**2))
                epoch += 1

                # stop training baseline
                if baseline_loss_after < 0.01:
                    print('Performance reached! exiting')
                    break

                if epoch > 200:
                    print('Cannot fit! exiting!')
                    break

            epoch_baseline_summary = self.sess.run(self.epoch_baseline_summary)
            self.writer.add_summary(baseline_loss_summary, global_step=self.gstep)
            self.writer.add_summary(upd_summary, global_step=self.gstep)
            self.writer.add_summary(epoch_baseline_summary, global_step=self.gstep)'''

            # normalize q_values
            normalized_q_n = match_distribution(q_n)

            # run optimizer for baseline
            _, baseline_loss, baseline_loss_summary = self.sess.run(
                                                        [self.baseline_update_op,
                                                        self.baseline_loss,
                                                        self.baseline_loss_summary],
                                                        feed_dict={self.sy_ob_no:ob_no,
                                                        self.sy_target_n:normalized_q_n})
            self.writer.add_summary(baseline_loss_summary, global_step=self.gstep)


        #                           ----------PROBLEM 3----------
        # Performing the Policy Update


        # Call the update operation necessary to perform the policy gradient update based on
        # the current batch of rollouts.
        #
        # For debug purposes, you may wish to save the value of the loss function before
        # and after an update, and then log them below.


        # run the optimizer for the policy gradient and get the loss
        _, pseudo_loss, pseudo_loss_summary, logp = self.sess.run([self.update_op,
                                                            self.pseudo_loss,
                                                            self.pseudo_loss_summary,
                                                            self.sy_logprob_n],
                                                            feed_dict={
                                                            self.sy_ob_no:ob_no,
                                                            self.sy_adv_n:adv_n,
                                                            self.sy_ac_na:ac_na})

        pseudo_loss_after = self.sess.run(self.pseudo_loss,
                                                feed_dict={
                                                self.sy_ob_no:ob_no,
                                                self.sy_adv_n:adv_n,
                                                self.sy_ac_na:ac_na})


        print("#debug pseudo_loss: ", pseudo_loss)
        print('#debug pseudo_loss_after: ', pseudo_loss_after)
        print('#debug logprob_n: ', logp)

        # add the summary for pseudo loss
        self.writer.add_summary(pseudo_loss_summary, global_step=self.gstep)


        # Uncomment to find values of all trainable variables
        variables_names = [v.name for v in tf.trainable_variables()]
        values = self.sess.run(variables_names)
        for k, v in zip(variables_names, values):
            print("Variable: ", k)
            print("Shape: ", v.shape)
            print(v)


# Function that actually runs policy gradient
def train_PG(
        exp_name,
        env_name,
        n_iter,
        gamma,
        min_timesteps_per_batch,
        max_path_length,
        learning_rate,
        reward_to_go,
        animate,
        logdir,
        normalize_advantages,
        nn_baseline,
        seed,
        n_layers,
        size):

    """
    Used to perform the actual training for policy gradient
    parameters passed specify algorithm's hyperparameters and environment

    exp_name: name of experiment
    env_name: name of mujoco environment
    n_iter: no of epochs to run
    gamma: discount
    min_timesteps_per_batch: ?
    max_path_length: set a max path length for simulation, else use default
    learning_rate: learning rate to use for optimization
    reward_to_go: whether to only use rewards from the future
    animate: whether to render the simulator
    logdir: directory to save logs in
    normalize_advantages: whether to normalize advantages
    nn_baseline: whether to use baselines
    seed: the random seed to use
    n_layers: no of hidden layers used in nn
    size: no of hidden units in each layer
    """

    # save start time and setup logger in specified directory
    start = time.time()
    setup_logger(logdir, locals())

    # Make the gym environment
    env = gym.make(env_name)

    # set random seeds for tf, numpy and mujoco
    # output of ops will be same across sessions
    tf.set_random_seed(seed)
    np.random.seed(seed)
    env.seed(seed)

    # Maximum length for episodes
    max_path_length = max_path_length or env.spec.max_episode_steps

    # check if env's action space is discrete (instanceof gym.spaces.discrete)
    discrete = isinstance(env.action_space, gym.spaces.Discrete)
    print("#debug discrete: ", discrete)

    # Observation and action sizes
    ob_dim = env.observation_space.shape[0]
    print("#debug ob_dim: ", ob_dim)
    ac_dim = env.action_space.n if discrete else env.action_space.shape[0]
    print("#debug ac_dim: ", ac_dim)
    print("debug action space: ", env.action_space)

    # Initialize Agent
    # add the arguments to separate dictionaries
    computation_graph_args = {
        'n_layers': n_layers,
        'ob_dim': ob_dim,
        'ac_dim': ac_dim,
        'discrete': discrete,
        'size': size,
        'learning_rate': learning_rate,
        }

    sample_trajectory_args = {
        'animate': animate,
        'max_path_length': max_path_length,
        'min_timesteps_per_batch': min_timesteps_per_batch,
    }

    estimate_return_args = {
        'gamma': gamma,
        'reward_to_go': reward_to_go,
        'nn_baseline': nn_baseline,
        'normalize_advantages': normalize_advantages,
    }

    # Create object of Agent class with given cli args
    agent = Agent(computation_graph_args, sample_trajectory_args,
                    estimate_return_args)

    # build computation graph
    agent.build_computation_graph()

    # tensorflow: config, session, variable initialization
    agent.init_tf_sess()

    # Training Loop
    total_timesteps = 0
    for itr in range(n_iter):
        # print epoch number
        print("********** Iteration %i ************"%itr)

        # set gstep to current itr
        agent.gstep = itr

        sampling_start_time = time.time()

        # get list of dicts containing data for each trajectory and total number
        # of timesteps for which data is collected for this epoch
        paths, timesteps_this_batch = agent.sample_trajectories(itr, env)

        # give update when sampling ends and add batch timesteps to total
        print('#debug sampling took: ', time.time()-sampling_start_time)
        print("Exited sampling!")
        total_timesteps += timesteps_this_batch

        # Build arrays for observation, action for the policy gradient
        # update by concatenating across paths
        # ob_no has form [total timesteps, ob_dim], each row containing a observation
        ob_no = np.concatenate([path["observation"] for path in paths])
        # ac_na has form [total_timesteps,] for discrete,
        # [total_timesteps, ac_dim] for cont
        ac_na = np.concatenate([path["action"] for path in paths])
        # re_n has each element an array of rewards for a trajectory
        re_n = [path["reward"] for path in paths]


        # debug info
        #print("#debug re_n: ", np.asarray(re_n))
        #print('#debug re_n.shape: ', np.asarray(re_n).shape)
        #print('#debug ob_no: ', ob_no)
        #print('#debug ob_no.shape: ', ob_no.shape)
        #print('#debug ac_na: ', ac_na)
        #print('#debug ac_na.shape: ', ac_na.shape)

        q_n, adv_n = agent.estimate_return(ob_no, re_n)
        print('#debug  q_n: ', q_n)
        print('#debug adv_n: ', adv_n)

        agent.update_parameters(ob_no, ac_na, q_n, adv_n)

        # Log diagnostics
        returns = [path["reward"].sum() for path in paths]
        ep_lengths = [pathlength(path) for path in paths]
        logz.log_tabular("Time", time.time() - start)
        logz.log_tabular("Iteration", itr)
        logz.log_tabular("AverageReturn", np.mean(returns))
        logz.log_tabular("StdReturn", np.std(returns))
        logz.log_tabular("MaxReturn", np.max(returns))
        logz.log_tabular("MinReturn", np.min(returns))
        logz.log_tabular("EpLenMean", np.mean(ep_lengths))
        logz.log_tabular("EpLenStd", np.std(ep_lengths))
        logz.log_tabular("TimestepsThisBatch", timesteps_this_batch)
        logz.log_tabular("TimestepsSoFar", total_timesteps)
        logz.dump_tabular()
        logz.pickle_tf_vars()

        print('#debug average returns: ', returns)

        average_reward = np.mean(returns)
        mean_ep_length = np.mean(ep_lengths)

        # add the summary for average return
        summary_reward = tf.Summary(value=[tf.Summary.Value(tag='average_reward',
                                                    simple_value=average_reward)])
        summary_ep_length = tf.Summary(value=[tf.Summary.Value(tag='average_ep_length',
                                                    simple_value=mean_ep_length)])

        agent.writer.add_summary(summary_reward, global_step=agent.gstep)
        agent.writer.add_summary(summary_ep_length, global_step=agent.gstep)
        agent.writer.flush()

    print('#debug total time taken: ', time.time() - start)

# Main function
def main():
    # Handle command line arguments
    import argparse
    parser = argparse.ArgumentParser()

    # get the gym environment name and experiment name
    parser.add_argument('env_name', type=str)
    parser.add_argument('--exp_name', type=str, default='vpg')

    # Whether to render the simulator and the discount to use
    parser.add_argument('--render', action='store_true')
    parser.add_argument('--discount', type=float, default=1.0)

    # number of training epochs and batch size
    parser.add_argument('--n_iter', '-n', type=int, default=100)
    parser.add_argument('--batch_size', '-b', type=int, default=1000)

    # episode length and learning rate to use
    parser.add_argument('--ep_len', '-ep', type=float, default=-1.)
    parser.add_argument('--learning_rate', '-lr', type=float, default=5e-3)

    # whether to use reward to go and normalize advantages
    parser.add_argument('--reward_to_go', '-rtg', action='store_true')
    parser.add_argument('--dont_normalize_advantages', '-dna', action='store_true')

    # Whether to use baseline
    parser.add_argument('--nn_baseline', '-bl', action='store_true')

    # the random seed, and number of experiments
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--n_experiments', '-e', type=int, default=1)

    # no of hidden layer of nn, and the no of units in each layer
    parser.add_argument('--n_layers', '-l', type=int, default=2)
    parser.add_argument('--size', '-s', type=int, default=64)

    # parse arguments
    args = parser.parse_args()

    # Create directory to save log file
    if not(os.path.exists('data')):
        os.makedirs('data')
    logdir = args.exp_name + '_' + args.env_name + '_' + time.strftime("%d-%m-%Y_%H-%M-%S")
    logdir = os.path.join('data', logdir)
    if not(os.path.exists(logdir)):
        os.makedirs(logdir)

    # get path length from cli if specified, else set to none
    max_path_length = args.ep_len if args.ep_len > 0 else None


    # array for processes
    processes = []

    # run experiment with different seeds
    # in parallel
    #for e in range(args.n_experiments):

    # set to one to first debug
    for e in range(1):
        seed = args.seed + 10*e
        print('Running experiment with seed %d'%seed)

        def train_func():
            train_PG(
                exp_name=args.exp_name,
                env_name=args.env_name,
                n_iter=args.n_iter,
                gamma=args.discount,
                min_timesteps_per_batch=args.batch_size,
                max_path_length=max_path_length,
                learning_rate=args.learning_rate,
                reward_to_go=args.reward_to_go,
                animate=args.render,
                logdir=os.path.join(logdir,'%d'%seed),
                normalize_advantages=not(args.dont_normalize_advantages),
                nn_baseline=args.nn_baseline,
                seed=seed,
                n_layers=args.n_layers,
                size=args.size
                )

        # # Awkward hacky process runs, because Tensorflow does not like
        # # repeatedly calling train_PG in the same thread.
        p = Process(target=train_func, args=tuple())
        p.start()
        processes.append(p)
        # if you comment in the line below, then the loop will block
        # until this process finishes
        # p.join()

    for p in processes:
        p.join()

if __name__ == "__main__":
    main()
