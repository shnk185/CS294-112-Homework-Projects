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
from multiprocessing import Process
import math

# Utilities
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
            output_activation: activation of the ouput layers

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
        for i in range(1,n_layers+1):
            # create new layer taking previous layer's output as input
            layer_array.append(tf.layers.dense(layer_array[i-1], size,
                                                activation, name='dense'+str(i)))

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

    def init_tf_sess(self):
        """Initialize the variables"""
        # set parallelism
        tf_config = tf.ConfigProto(inter_op_parallelism_threads=1, intra_op_parallelism_threads=1)

        # create tf session with chosen settings
        # now we can access session using self.sess
        self.sess = tf.Session(config=tf_config)
        self.sess.__enter__() # equivalent to `with self.sess:`

        # initialize global variables
        tf.global_variables_initializer().run() #pylint: disable=E1101

        # save graph
        saver = tf.train.Saver()
        saver.save(self.sess, 'mymodel')
        writer = tf.summary.FileWriter('./graphs/policy-gradient', tf.get_default_graph())


    #                           ----------PROBLEM 2----------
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
        sy_ob_no = tf.placeholder(shape=[None, self.ob_dim], name="ob", dtype=tf.float32)

        # placeholder for actions
        if self.discrete:
            # this will just contain index of action for each query state
            sy_ac_na = tf.placeholder(shape=[None, 1], name="ac", dtype=tf.int32)
        else:
            # this will contain action of ac_dim according
            # to env, sampled from a cont distribution
            sy_ac_na = tf.placeholder(shape=[None, self.ac_dim], name="ac", dtype=tf.float32)

        # placeholder for advantages, a single number for each state
        sy_adv_n = tf.placeholder(shape=[None, 1], name='adv', dtype=tf.float32)

        return sy_ob_no, sy_ac_na, sy_adv_n



    #                           ----------PROBLEM 2----------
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
                                    self.n_layers, self.size) #(bs, no of actions)
            return sy_logits_na
        else:
            # define operation to get mean of action space for each observation
            sy_mean = build_mlp(sy_ob_no, self.ac_dim, 'gaussian_mean',
                                 self.n_layers, self.size) #(bs, ac_dim)

            # create a trainable variable for log standard deviation
            # this does not depend on the input fed, rather is trained
            # separately to make sampling better
            # use truncated normal mean = 0 std = 1 for the log of the std
            # this means std has centre at 1 and std = e (e ** logstd)

            #sy_std = tf.get_variable('std', dtype=tf.float32,
            #                                shape=(self.ac_dim,),
            #                                initializer=tf.random_uniform_initializer(minval=0),
            #                                trainable=True)
            #sy_logstd = tf.math.log(sy_std)
            sy_logstd = -1 * tf.get_variable('logstd', dtype=tf.float32,
                                        shape=(self.ac_dim,),
                                        initializer=tf.random_uniform_initializer(minval=0),
                                        trainable=True) #(ac_dim,)

            return (sy_mean, sy_logstd)
            #return (sy_mean, sy_std)

    #                           ----------PROBLEM 2----------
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

            # the best action corresponds to the index of max logit for each obs
            best_action_logit, best_action_index = tf.nn.top_k(sy_logits_na, k=1)

            # sampled action is the index of max logit
            sy_sampled_ac = best_action_index
        else:
            # unpack the policy parameters tuple to means and logstd
            sy_mean, sy_logstd = policy_parameters

            # use same z across action dimension and do elementwise multiplication
            # with exponentiated log standard deviation, then take it's
            # transpose to broadcast along batch axis
            #self.random_num = tf.random_normal(shape=())
            #sy_sampled_ac = sy_mean + tf.transpose(tf.ones_like(sy_logstd) * self.random_num)
            #sy_sampled_ac = sy_mean + tf.transpose(sy_logstd * self.random_num)

            mvn = tf.contrib.distributions.MultivariateNormalDiag(loc=sy_mean,
                                                                scale_diag=tf.math.exp(sy_logstd))
            sy_sampled_ac = mvn.sample()

        return sy_sampled_ac


    #                           ----------PROBLEM 2----------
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
            self.logits_na = sy_logits_na

            # get the logit corresponding to the max value
            best_action_value, _ = tf.nn.top_k(sy_logits_na, k=1)
            self.best_action_value = best_action_value

            # exponentiate to normalize numerator
            num = tf.math.exp(best_action_value)
            self.num = num

            # sum of exponentiated logits forms denominator of probability
            denum = tf.reduce_sum(tf.math.exp(sy_logits_na),
                                    axis=1, keepdims=True)
            self.denum = denum

            # divide the above num by denum and take log to get logprob
            # here log e is taken
            sy_logprob_n = tf.math.log(num / denum) #(bs, )
            #self.logprob_n = sy_logprob_n #(bs, )

        else:
            sy_mean, sy_logstd = policy_parameters

            mvn = tf.contrib.distributions.MultivariateNormalDiag(loc=sy_mean,
                                                                scale_diag=tf.math.exp(sy_logstd))
            sy_logprob_n = tf.transpose([mvn.log_prob(sy_ac_na, name='get_log_probability')])

            #sy_logprob_n = tf.transpose([tf.math.log(tf.losses.mean_squared_error(labels=sy_ac_na, predictions=sy_mean))])

            #sy_logprob_n = mvn.log_prob(sy_mean + tf.transpose(tf.math.exp(sy_logstd) * tf.random_normal(shape=())),
            #                            name='get_log_probability')

            #sy_logprob_n = (sy_ac_na + sy_mean) * tf.random_normal(shape=())

            ## SY_MEAN GETTING CANCELLED!!
            '''num = tf.math.exp((-0.5)*(((sy_mean+tf.transpose(sy_logstd*tf.random_normal()))-sy_mean)/sy_logstd) ** 2)
            denum = sy_logstd * ((2 * math.pi) ** 0.5)
            sy_logprob_n = tf.math.log(num/denum)'''

        return sy_logprob_n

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
        # TODO: find purpose of defining a placeholder for action
        # advantage placeholder is used to feed in the adv computed by self.compute_advantage()
        self.sy_ob_no, self.sy_ac_na, self.sy_adv_n = self.define_placeholders()

        # policy takes in observations and produces
        # a distribution over action space
        self.policy_parameters = self.policy_forward_pass(self.sy_ob_no)


        # define operation to sample actions from this action distribution.
        # This will be called in Agent.sample_trajectory()
        #  where we generate a rollout.
        self.sy_sampled_ac = self.sample_action(self.policy_parameters)


        # define operation to compute the logprob of the actions that were
        # actually taken by the policy, This is used in the loss function.
        self.sy_logprob_n = self.get_log_prob(self.policy_parameters,
                                                self.sy_ac_na)


        #                           ----------PROBLEM 2----------
        # Loss Function and Training Operation

        # sy_adv_n is [batch_size, 1] and sy_logprob_n is [batch_size, 1]
        # sy_adv_n is flattened advantage over all timesteps, which contains
        # many trajectories sampled, so this is an unbiased estimator of
        # current loss, and reduce mean is used just to remove extra outer
        # dimension
        self.loss =  -1 * tf.matmul(tf.transpose(self.sy_logprob_n),
                                                self.sy_adv_n)[0][0]

        #self.loss = -1 * tf.reduce_mean(self.sy_logprob_n)

        # define the optimizer operation
        self.update_op = tf.train.AdamOptimizer(self.learning_rate).minimize(self.loss)


        #                           ----------PROBLEM 6----------
        # Optional Baseline
        #
        # Define placeholders for targets, a loss function and an update op for fitting a
        # neural network baseline. These will be used to fit the neural network baseline.

        if self.nn_baseline:
            raise NotImplementedError
            # tf.squeeze removes dimensions that are 1
            self.baseline_prediction = tf.squeeze(build_mlp(
                                    self.sy_ob_no,
                                    1,
                                    "nn_baseline",
                                    n_layers=self.n_layers,
                                    size=self.size))
            # YOUR_CODE_HERE
            self.sy_target_n = None
            baseline_loss = None
            self.baseline_update_op = tf.train.AdamOptimizer(self.learning_rate).minimize(baseline_loss)

    def sample_trajectories(self, itr, env):
        """
        Collect paths until we have enough timesteps

        itr: epoch number (to periodically show simulator)
        env:
        """

        # hold total timesteps for which data is collected
        timesteps_this_batch = 0

        # list of dicts containing observations,
        # actions and rewards for each trajectory
        paths = []

        # run till collect enough data
        while True:
            # animate only when paths are not empty and at gaps of 10 iterations
            animate_this_episode=(len(paths)==0 and (itr % 10 == 0) and self.animate)

            # get a dict of observation, reward and actions and append it to paths
            path = self.sample_trajectory(env, animate_this_episode)
            paths.append(path)

            # stop collecting data if total timesteps collected
            # exceed the batch size
            timesteps_this_batch += pathlength(path)
            if timesteps_this_batch > self.min_timesteps_per_batch:
                break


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

            # append observation on which
            # we will do computations
            obs.append(ob)

        #                           ----------PROBLEM 3----------

            # get the action corresponding to the last observation
            # adding one extra dimension to the observation for batch size
            ac, pp = self.sess.run([self.sy_sampled_ac,
                                            self.policy_parameters],
                                            feed_dict={self.sy_ob_no: [obs[-1]]})

            #print('#debug mean value of gaussian: ', np.asarray(pp[0]))
            #print('#debug pp means value of gaussian shape: ', np.asarray(pp[0]).shape)
            #print('#debug pp log standard deviation: ', np.asarray(pp[1]))
            #print('#debug pp log standard deviation shape: ', np.asarray(pp[1]).shape)
            #print('#debug pp standard deviation: ', np.exp(np.asarray(pp[1])))
            #print('#debug pp standard deviation shape: ', np.exp(np.asarray(pp[1])).shape)

            #print('#debug ac: ', np.asarray(ac))
            #print('#debug ac.shape: ', np.asarray(ac).shape)
            #print('#debug logprob: ', logprob_n)
            #print('#debug logprob shape: ', np.asarray(logprob_n).shape)

            '''if np.exp(np.asarray(pp[1]))[0] < 0:
                print('#debug ERROR!: std out of range!')
                exit()'''

            # as we are getting action for one observation at a time,
            # form a function that supports getting a batch, remove
            # the extra batch size dimension from action
            ac = ac[0]

            # append action suggested by policy
            if self.discrete:
                # simulator for discrete is not accepting
                # [index], instead needs index only
                # hence, only keep index if discrete
                acs.append(ac[0])
            else:
                # copy action as it is
                acs.append(ac)

            # run the action in simulator and get next state,
            # reward, done status
            ob, rew, done, _ = env.step(np.asarray(acs[-1]))

            # append reward for current action
            rewards.append(rew)

            # increment steps to print sampling progress at regular intervals
            # and exit if done or steps exceed path length
            steps += 1
            if steps % 15 == 0:
                print("#debug steps: ", steps)
            if done or steps == self.max_path_length:
                break

        # format obs: [[obs1], ..] for both
        # format reward: [rew1, ..] for both
        # format action: [ind1, ..] (discrete), [[ac1], ..] (cont.)
        path = {"observation" : np.array(obs, dtype=np.float32),
                "reward" : np.array(rewards, dtype=np.float32),
                "action" : np.array(acs, dtype=np.float32)}

        return path

    #                           ----------PROBLEM 3----------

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

            # hold q_values in same format as re_n
            q_n = []

            # create a zeros array like re_n
            for index, reward_arr in enumerate(re_n):
                q_n.append(np.zeros_like(reward_arr))

            # iterate over all trajectories in re_n
            for trajectory in range(len(re_n)):

                # iterate over all timesteps in trajectory
                for timestep in range(len(re_n[trajectory])):

                    # hold value for current timestep
                    cur_value = 0

                    # iterate from current timestep till end
                    for reward_index in range(timestep, len(re_n[trajectory])):

                        # update cur value acc to r(t) * (y ** (t - t')
                        cur_value += re_n[trajectory][reward_index] * (self.gamma ** (reward_index - timestep))

                    q_n[trajectory][timestep] = cur_value

            # hold q values flattened to one dimension
            q_n_single = []

            # flatten q values to single dimension
            for trajectory in q_n:
                for q_value in trajectory:
                    q_n_single.append(q_value)

        # if using total reward
        else:
            # hold q_values in same format as re_n
            q_n = []

            # create a zeros array like re_n
            for index, reward_arr in enumerate(re_n):
                q_n.append(np.zeros_like(reward_arr))

            # iterate over trajectories
            for trajectory in range(len(re_n)):

                # hold reward for a trajectory
                tr_reward = 0

                # iterate over all timesteps in trajectory
                for timestep in range(len(re_n[trajectory])):

                    # get reward of trajectory acc to r(t) * (y ** t)
                    tr_reward += re_n[trajectory][timestep] * (self.gamma ** timestep)

                # copy tr_reward to all timesteps of current trajectory
                q_n[trajectory] = q_n[trajectory] + tr_reward

            # hold q values flattened to one dimension
            q_n_single = []

            # flatten q values to single dimension
            for trajectory in q_n:
                for q_value in trajectory:
                    q_n_single.append(q_value)

        return np.asarray(q_n_single)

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
            raise NotImplementedError
            b_n = None # YOUR CODE HERE
            adv_n = q_n - b_n
        else:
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

        #                           ----------PROBLEM 3----------
        # Advantage Normalization

        if self.normalize_advantages:
            # On the next line, implement a trick which is known empirically to reduce variance
            # in policy gradient methods: normalize adv_n to have mean zero and std=1.
            adv_n = adv_n - np.mean(adv_n)
            adv_n = adv_n / np.std(adv_n)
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

            # YOUR_CODE_HERE
            raise NotImplementedError
            target_n = None


        #                           ----------PROBLEM 3----------
        # Performing the Policy Update


        # Call the update operation necessary to perform the policy gradient update based on
        # the current batch of rollouts.
        #
        # For debug purposes, you may wish to save the value of the loss function before
        # and after an update, and then log them below.

        #logits, num, denum, logprob, _, loss = self.sess.run([self.logits_na, self.num, self.denum, self.sy_logprob_n, self.update_op, self.loss], feed_dict={self.sy_ob_no:ob_no,self.sy_adv_n:np.transpose([adv_n])})
        logprob, _, loss, adv = self.sess.run([self.sy_logprob_n,
                                        self.update_op,
                                         self.loss,
                                         self.sy_adv_n],
                                          feed_dict={self.sy_ob_no:ob_no,
                                          self.sy_adv_n:np.transpose([adv_n]),
                                          self.sy_ac_na:ac_na})

        print('#debug logprob: ', logprob)
        print('#debug adv: ', adv)
        print('#debug logprob.shape: ', logprob.shape)
        print('#debug adv.shape: ', adv.shape)
        print("#debug loss: ", loss)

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

    # Is this env continuous, or self.discrete?
    # will return true if env's action space is
    # discrete (an instance of gym.spaces.discrete)
    discrete = isinstance(env.action_space, gym.spaces.Discrete)
    #print("#debug discrete: ", discrete)

    # Observation and action sizes
    ob_dim = env.observation_space.shape[0]
    #print("#debug ob_dim: ", ob_dim)
    ac_dim = env.action_space.n if discrete else env.action_space.shape[0]
    #print("#debug ac_dim: ", ac_dim)
    #print("debug action space: ", env.action_space)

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
        # time.sleep(2)
        # print epoch number
        print("********** Iteration %i ************"%itr)

        # get list of dicts containing data for each trajectory and total number
        # of timesteps for which data is collected for this epoch
        paths, timesteps_this_batch = agent.sample_trajectories(itr, env)

        # give update when sampling ends and add batch timesteps to total
        print("Exited sampling!")
        total_timesteps += timesteps_this_batch

        # Build arrays for observation, action for the policy gradient
        # update by concatenating across paths

        # ob_no is of form [total timesteps, ob_dim], each row containing a observation
        ob_no = np.concatenate([path["observation"] for path in paths])
        # ac_na is of form [total_timesteps] for discrete DEBUG FOR CONT!!!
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
        #print('#debug  q_n: ', q_n)
        #print('#debug adv_n: ', adv_n)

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

    print('#debug time taken: ', time.time() - start)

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
    # for e in range(args.n_experiments):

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
