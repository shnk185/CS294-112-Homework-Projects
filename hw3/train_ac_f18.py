"""
Original code from John Schulman for CS294 Deep Reinforcement Learning Spring 2017
Adapted for CS294-112 Fall 2017 by Abhishek Gupta and Joshua Achiam
Adapted for CS294-112 Fall 2018 by Soroush Nasiriany, Sid Reddy, and Greg Kahn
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

#============================================================================================#
# Utilities
#============================================================================================#

def build_mlp(input_placeholder, output_size, scope, n_layers, size, activation=tf.tanh, output_activation=None):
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
    # YOUR HW2 CODE HERE
    # raise NotImplementedError

    with tf.variable_scope(scope) as scope:
        # define array to hold layers and add one hidden layer after input
        layer_array = []
        layer_array.append(tf.layers.dense(input_placeholder, size,
                                            activation, name='dense0'))

        # add n_layers-1 hidden layers to it
        for layer_num in range(1,n_layers):
            # create new layer taking previous layer's output as input
            layer_array.append(tf.layers.dense(layer_array[layer_num-1], size,
                                                activation,
                                                name='dense'+str(layer_num)))

        # add the output layer having no activation
        output_placeholder = tf.layers.dense(layer_array[-1], output_size,
                                output_activation, name='output')

    return output_placeholder

def pathlength(path):
    return len(path["reward"])

def setup_logger(logdir, locals_):
    # Configure output directory for logging
    logz.configure_output_dir(logdir)
    # Log experimental parameters
    args = inspect.getargspec(train_AC)[0]
    params = {k: locals_[k] if k in locals_ else None for k in args}
    logz.save_params(params)

# get the smallest number s.t. 1 + eps != 1.0
eps = np.finfo(np.float32).eps.item()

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
    arr = (arr - np.mean(arr)) / (np.std(arr) + eps)

    # shift the mean and std to the target values
    arr = req_mean + (arr * (req_std + eps))

    return arr

#============================================================================================#
# Actor Critic
#============================================================================================#

class Agent(object):
    def __init__(self, computation_graph_args, sample_trajectory_args,
                estimate_advantage_args):
        """
        Init the agent

        computation_graph_args: dict containing args for computation graph
        sample_trajectory_args: dict containing args for sampling trajectories
        estimate_return_args: dict containing args for estimating advantages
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

        # number of target updates and gradient steps after single target update
        self.num_target_updates = computation_graph_args['num_target_updates']
        self.num_grad_steps_per_target_update = computation_graph_args['num_grad_steps_per_target_update']

        # whether to show simulator animations
        self.animate = sample_trajectory_args['animate']

        # get the max path length and min timesteps per batch (batch size)
        self.max_path_length = sample_trajectory_args['max_path_length']
        self.min_timesteps_per_batch = sample_trajectory_args['min_timesteps_per_batch']

        # discount factor and whether to normalize advantages
        self.gamma = estimate_advantage_args['gamma']
        self.normalize_advantages = estimate_advantage_args['normalize_advantages']

    def init_tf_sess(self):
        """Initialize the variables"""
        # set parallelism
        tf_config = tf.ConfigProto(inter_op_parallelism_threads=1,
                                    intra_op_parallelism_threads=1)
        tf_config.gpu_options.allow_growth = True # may need if using GPU

        # create tf session with chosen settings
        # now we can access session using self.sess
        self.sess = tf.Session(config=tf_config)
        self.sess.__enter__() # equivalent to `with self.sess:`

        # initialize global variables
        tf.global_variables_initializer().run() #pylint: disable=E1101

    def define_placeholders(self):
        """
            Placeholders for batch batch observations / actions / advantages in actor critic
            loss function.
            See Agent.build_computation_graph for notation

            returns:
                sy_ob_no: placeholder for observations
                sy_ac_na: placeholder for actions
                sy_adv_n: placeholder for advantages
        """
        #raise NotImplementedError

        # placeholder for observations
        sy_ob_no = tf.placeholder(shape=[None, self.ob_dim], name="ob",
                                    dtype=tf.float32)

        # placeholder for actions
        if self.discrete:
            # 1-d vector contains index of action for each query state
            sy_ac_na = tf.placeholder(shape=[None], name="ac", dtype=tf.int32)
        else:
            # this will contain action of dims ac_dim according
            # to env, sampled from a cont distribution
            sy_ac_na = tf.placeholder(shape=[None, self.ac_dim], name="ac",
                                        dtype=tf.float32)

        # YOUR HW2 CODE HERE
        # placeholder for advantages, 1-d vector with a value for each state
        sy_adv_n = tf.placeholder(shape=[None, ], name='adv', dtype=tf.float32)

        return sy_ob_no, sy_ac_na, sy_adv_n

    def policy_forward_pass(self, sy_ob_no):
        """ Constructs the symbolic operation for the policy network outputs,
            which are the parameters of the policy distribution p(a|s)

            arguments:
                sy_ob_no: (batch_size, self.ob_dim)

            returns:
                the parameters of the policy.

                if discrete, the parameters are the logits of a categorical distribution
                    over the actions
                    sy_logits_na: (batch_size, self.ac_dim)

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
        #raise NotImplementedError

        if self.discrete:
            # YOUR_HW2 CODE_HERE
            # define operation to get action logits using nn of given specs
            sy_logits_na = build_mlp(sy_ob_no, self.ac_dim, 'discrete_logits',
                                    self.n_layers, self.size) #(bs, num actions)
            return sy_logits_na
        else:
            # YOUR_HW2 CODE_HERE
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
                    if discrete: (batch_size)
                    if continuous: (batch_size, self.ac_dim)

            Hint: for the continuous case, use the reparameterization trick:
                 The output from a Gaussian distribution with mean 'mu' and std 'sigma' is

                      mu + sigma * z,         z ~ N(0, I)

                 This reduces the problem to just sampling z. (Hint: use tf.random_normal!)
        """
        #raise NotImplementedError
        if self.discrete:
            # the policy parameters correspond to raw action logits for each obs
            sy_logits_na = policy_parameters
            # YOUR_HW2 CODE_HERE
            # choose action by sampling from distribution having probabilities
            # according to logits
            sy_sampled_ac = tf.transpose(tf.random.categorical(logits=sy_logits_na,
                                                            num_samples=1))[0]
        else:
            # unpack the policy parameters tuple to means and logstd
            sy_mean, sy_logstd = policy_parameters

            # YOUR_HW2 CODE_HERE

            # random noise of same shape as means
            noise = tf.random_normal(shape = tf.shape(sy_mean))

            # sample using reparameterization trick
            sy_sampled_ac = sy_mean + (tf.math.exp(sy_logstd) * noise)

        return sy_sampled_ac

    def get_log_prob(self, policy_parameters, sy_ac_na):
        """ Constructs a symbolic operation for computing the log probability of a set of actions
            that were actually taken according to the policy

            arguments:
                policy_parameters
                    if discrete: logits of a categorical distribution over actions
                        sy_logits_na: (batch_size, self.ac_dim)
                    if continuous: (mean, log_std) of a Gaussian distribution over actions
                        sy_mean: (batch_size, self.ac_dim)
                        sy_logstd: (self.ac_dim,)

                sy_ac_na: (batch_size, self.ac_dim)

            returns:
                sy_logprob_n: (batch_size)

            Hint:
                For the discrete case, use the log probability under a categorical distribution.
                For the continuous case, use the log probability under a multivariate gaussian.
        """
        #raise NotImplementedError

        if self.discrete:
            # get logits of dims (bs, no of actions)
            sy_logits_na = policy_parameters
            # YOUR_HW2 CODE_HERE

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

            # YOUR_HW2 CODE_HERE

            # create a multivariate gaussian distribution with means predicted
            # by nn and use trainable logstd to define std of each dimension
            mvn = tfp.distributions.MultivariateNormalDiag(loc=sy_mean,
                                                        scale_diag=tf.math.exp(
                                                        sy_logstd))

            # get log prob of selected actions from probability distribution
            sy_logprob_n = mvn.log_prob(sy_ac_na, name='get_log_probability')

            sy_logprob_n = tf.cast(sy_logprob_n, dtype=tf.float32)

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
        self.sy_ob_no, self.sy_ac_na, self.sy_adv_n = self.define_placeholders()

        # The policy takes in an observation and produces a distribution over
        # the action space
        self.policy_parameters = self.policy_forward_pass(self.sy_ob_no)

        # We can sample actions from this action distribution.
        # This will be called in Agent.sample_trajectory() where we generate a rollout.
        self.sy_sampled_ac = self.sample_action(self.policy_parameters)

        # We can also compute the logprob of the actions that were actually taken by the policy
        # This is used in the loss function.
        self.sy_logprob_n = self.get_log_prob(self.policy_parameters,
                                                self.sy_ac_na)

        actor_loss = tf.reduce_sum(-self.sy_logprob_n * self.sy_adv_n)
        self.actor_update_op = tf.train.AdamOptimizer(
                                                    self.learning_rate
                                                    ).minimize(actor_loss)

        # define the critic
        self.critic_prediction = tf.squeeze(build_mlp(
                                self.sy_ob_no,
                                1,
                                "nn_critic",
                                n_layers=self.n_layers,
                                size=self.size))

        self.sy_target_n = tf.placeholder(shape=[None], name="critic_target", dtype=tf.float32)
        self.critic_loss = tf.losses.mean_squared_error(
                                                        self.sy_target_n,
                                                        self.critic_prediction)
        self.critic_update_op = tf.train.AdamOptimizer(
                                                        self.learning_rate/2
                                                        ).minimize(
                                                        self.critic_loss)

    def sample_trajectories(self, itr, env):
        """
        Collect paths until we have enough timesteps

        itr: epoch number (to periodically show simulator)
        env: gym env to use
        """
        # Collect paths until we have enough timesteps
        timesteps_this_batch = 0

        # list of dicts containing observations,
        # actions and rewards for each trajectory
        paths = []

        # run till collect enough data
        while True:
            # animate first path of episode at gaps of 10 epochs when animate True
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
        Sample a single trajectory till it ends

        env: gym environment to use
        animate_this_episode: whether to animate this episode
        """
        # obtain the reset state
        ob = env.reset()

        # hold obs, actions, rewards, next obs and terminal status by policy
        # and no of steps
        obs, acs, rewards, next_obs, terminals = [], [], [], [], []
        steps = 0

        # run till end of episode
        while True:
            # animate the episode if required
            if animate_this_episode:
                env.render()
                time.sleep(0.1)

            # append observation on which we will do computations
            obs.append(ob)

            #raise NotImplementedError

            # get the action corresponding to the last observation
            # adding one extra dimension to the observation for batch size
            ac = self.sess.run(self.sy_sampled_ac,
                                feed_dict={self.sy_ob_no: [obs[-1]]}) # YOUR HW2 CODE HERE

            #print('#debug ac: ', ac)

            # append action to action list
            ac = ac[0]

            acs.append(ac)

            ob, rew, done, _ = env.step(ac)

            # add the observation after taking a step to next_obs
            # YOUR CODE HERE
            # raise NotImplementedError
            next_obs.append(ob)

            # append reward for current action
            rewards.append(rew)

            # increment steps
            steps += 1

            # If the episode ended, the corresponding terminal value is 1
            # otherwise, it is 0
            # YOUR CODE HERE
            terminals.append(1 if done else 0)

            # TODO: (potential bug) Why is there an else statement here?
            # TODO: why are we terminating one step before, is it to prevent
            # last_state from occuring in the obs?
            if done or steps > self.max_path_length:
                #raise NotImplementedError
                break
            #else:
            #    raise NotImplementedError

        # format of path dict:
        # format obs: [[obs1], ..] for both
        # format reward: [rew1, ..] for both
        # format action: [ind1, ..] (discrete), [[ac1], ..] (cont.)
        # format next_obs: [[obs1], ..] for both
        # format terminal: [ter1, ..] for both (possible values 1 or 0)
        path = {"observation" : np.array(obs, dtype=np.float32),
                "reward" : np.array(rewards, dtype=np.float32),
                "action" : np.array(acs, dtype=np.float32),
                "next_observation": np.array(next_obs, dtype=np.float32),
                "terminal": np.array(terminals, dtype=np.float32)}
        return path

    def estimate_advantage(self, ob_no, next_ob_no, re_n, terminal_n):
        """
            Estimates the advantage function value for each timestep.

            let sum_of_path_lengths be the sum of the lengths of the paths sampled from
                Agent.sample_trajectories

            arguments:
                ob_no: shape: (sum_of_path_lengths, ob_dim)
                next_ob_no: shape: (sum_of_path_lengths, ob_dim). The observation after taking one step forward
                re_n: length: sum_of_path_lengths. Each element in re_n is a scalar containing
                    the reward for each timestep
                terminal_n: length: sum_of_path_lengths. Each element in terminal_n is either 1 if the episode ended
                    at that timestep of 0 if the episode did not end

            returns:
                adv_n: shape: (sum_of_path_lengths). A single vector for the estimated
                    advantages whose length is the sum of the lengths of the paths
        """
        # First, estimate the Q value as Q(s, a) = r(s, a) + gamma*V(s')
        # To get the advantage, subtract the V(s) to get A(s, a) = Q(s, a) - V(s)
        # This requires calling the critic twice --- to obtain V(s') when calculating Q(s, a),
        # and V(s) when subtracting the baseline
        # Note: don't forget to use terminal_n to cut off the V(s') term when computing Q(s, a)
        # otherwise the values will grow without bound.
        # YOUR CODE HERE

        # get estimated value of next states
        vals_next = self.sess.run(self.critic_prediction,
                                    feed_dict={self.sy_ob_no:next_ob_no})

        # get q values of s,a pairs
        q_values = re_n + self.gamma * (vals_next * (1-terminal_n))

        # get estimated value of current states
        vals_now = self.sess.run(self.critic_prediction,
                                    feed_dict={self.sy_ob_no:ob_no})

        #raise NotImplementedError

        adv_n = q_values - vals_now

        if self.normalize_advantages:
            #raise NotImplementedError
            adv_n = adv_n = match_distribution(adv_n) # YOUR_HW2 CODE_HERE
        return adv_n

    def update_critic(self, ob_no, next_ob_no, re_n, terminal_n):
        """
            Update the parameters of the critic.

            let sum_of_path_lengths be the sum of the lengths of the paths sampled from
                Agent.sample_trajectories
            let num_paths be the number of paths sampled from Agent.sample_trajectories

            arguments:
                ob_no: shape: (sum_of_path_lengths, ob_dim)
                next_ob_no: shape: (sum_of_path_lengths, ob_dim). The observation after taking one step forward
                re_n: length: sum_of_path_lengths. Each element in re_n is a scalar containing
                    the reward for each timestep
                terminal_n: length: sum_of_path_lengths. Each element in terminal_n is either 1 if the episode ended
                    at that timestep of 0 if the episode did not end

            returns:
                nothing
        """
        # Use a bootstrapped target values to update the critic
        # Compute the target values r(s, a) + gamma*V(s') by calling the critic to compute V(s')
        # In total, take n=self.num_grad_steps_per_target_update*self.num_target_updates gradient update steps
        # Every self.num_grad_steps_per_target_update steps, recompute the target values
        # by evaluating V(s') on the updated critic
        # Note: don't forget to use terminal_n to cut off the V(s') term when computing the target
        # otherwise the values will grow without bound.
        # YOUR CODE HERE

        # iterate num_target_updates * num_grad_steps_per_target_update times
        for critic_update in range(self.num_grad_steps_per_target_update * \
                                    self.num_target_updates):

            # recompute target using updated net periodically
            # note: this runs at initial iteration also, as required
            if critic_update % self.num_grad_steps_per_target_update == 0:
                # get next state value estimates
                value_next = self.sess.run(self.critic_prediction,
                                            feed_dict={self.sy_ob_no:next_ob_no})

                # compute targets by adding rewards to discounted value of next state
                # value estimates (masked by terminal_n)
                target = re_n + (self.gamma * (value_next * (1-terminal_n)))

            # get state value estimates of current observations
            # TODO: (potential bug) Need not compute separately, feed in obs now instead
            #value_now = self.sess.run(self.critic_prediction,
            #                            feed_dict={self.sy_ob_no:ob_no})


            # take a gradient step using latest predicted value of current state
            # and target estimated periodically
            critic_loss, _ = self.sess.run([self.critic_loss,
                                            self.critic_update_op],
                                            feed_dict={
                                            self.sy_target_n:target,
                                            self.sy_ob_no:ob_no})



        #raise NotImplementedError

    def update_actor(self, ob_no, ac_na, adv_n):
        """
            Update the parameters of the policy.

            arguments:
                ob_no: shape: (sum_of_path_lengths, ob_dim)
                ac_na: shape: (sum_of_path_lengths).
                adv_n: shape: (sum_of_path_lengths). A single vector for the estimated
                    advantages whose length is the sum of the lengths of the paths

            returns:
                nothing

        """
        self.sess.run(self.actor_update_op,
            feed_dict={self.sy_ob_no: ob_no, self.sy_ac_na: ac_na, self.sy_adv_n: adv_n})

# Function that actually runs actor critic
def train_AC(
        exp_name,
        env_name,
        n_iter,
        gamma,
        min_timesteps_per_batch,
        max_path_length,
        learning_rate,
        num_target_updates,
        num_grad_steps_per_target_update,
        animate,
        logdir,
        normalize_advantages,
        seed,
        n_layers,
        size):
    """
    Used to perform the actual training for actor critic
    parameters passed specify algorithm's hyperparameters and environment

    exp_name: name of experiment
    env_name: name of mujoco environment
    n_iter: no of epochs to run
    gamma: discount
    min_timesteps_per_batch: no of points to collect per actor critic update
    max_path_length: set a max path length for simulation, else use default
    learning_rate: learning rate to use for optimization
    TODO: Not sure
    num_target_updates: how many times to compute new targets for critic
    num_grad_steps_per_target_update: no of critic steps to take per tgt update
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
    #========================================================================================#
    # Set Up Logger
    #========================================================================================#
    setup_logger(logdir, locals())

    #========================================================================================#
    # Set Up Env
    #========================================================================================#

    # Make the gym environment
    env = gym.make(env_name)

    # set random seeds for tf, numpy and gym
    tf.set_random_seed(seed)
    np.random.seed(seed)
    env.seed(seed)

    # Maximum length for episodes
    max_path_length = max_path_length or env.spec.max_episode_steps

    # check if env's action space is discrete (instance of gym.spaces.discrete)
    discrete = isinstance(env.action_space, gym.spaces.Discrete)

    # Observation and action sizes
    ob_dim = env.observation_space.shape[0]
    print("#debug ob_dim: ", ob_dim)
    ac_dim = env.action_space.n if discrete else env.action_space.shape[0]
    print("#debug ac_dim: ", ac_dim)
    print("debug action space: ", env.action_space)


    #========================================================================================#
    # Initialize Agent
    #========================================================================================#
    # add the arguments to separate dictionaries
    computation_graph_args = {
        'n_layers': n_layers,
        'ob_dim': ob_dim,
        'ac_dim': ac_dim,
        'discrete': discrete,
        'size': size,
        'learning_rate': learning_rate,
        'num_target_updates': num_target_updates,
        'num_grad_steps_per_target_update': num_grad_steps_per_target_update,
        }

    sample_trajectory_args = {
        'animate': animate,
        'max_path_length': max_path_length,
        'min_timesteps_per_batch': min_timesteps_per_batch,
    }

    estimate_advantage_args = {
        'gamma': gamma,
        'normalize_advantages': normalize_advantages,
    }

    # Create object of Agent class with given cli args
    agent = Agent(computation_graph_args, sample_trajectory_args,
                estimate_advantage_args) #estimate_return_args

    # build computation graph
    agent.build_computation_graph()

    # tensorflow: config, session, variable initialization
    agent.init_tf_sess()

    #========================================================================================#
    # Training Loop
    #========================================================================================#

    total_timesteps = 0
    for itr in range(n_iter):
        # print epoch number
        print("********** Iteration %i ************"%itr)

        sampling_start_time = time.time()

        # get list of dicts containing data for each trajectory and total number
        # of timesteps for which data is collected for this epoch
        paths, timesteps_this_batch = agent.sample_trajectories(itr, env)
        total_timesteps += timesteps_this_batch
        print("Exited sampling!")
        print('#debug sampling took: ', time.time()-sampling_start_time)


        # Build arrays for observation, action for the policy gradient update by concatenating
        # across paths
        # ob_no, next_ob_no has form [total timesteps, ob_dim], each row
        # containing a observation
        ob_no = np.concatenate([path["observation"] for path in paths])
        next_ob_no = np.concatenate([path["next_observation"] for path in paths])

        # ac_na has form [total_timesteps,] for discrete,
        # [total_timesteps, ac_dim] for cont
        ac_na = np.concatenate([path["action"] for path in paths])

        # re_n has each element an array of rewards for a trajectory
        re_n = np.concatenate([path["reward"] for path in paths])

        # terminal_n has form [total_timesteps, ] for both
        terminal_n = np.concatenate([path["terminal"] for path in paths])

        # Call tensorflow operations to:
        # (1) update the critic, by calling agent.update_critic
        # (2) use the updated critic to compute the advantage by, calling agent.estimate_advantage
        # (3) use the estimated advantage values to update the actor, by calling agent.update_actor
        # YOUR CODE HERE

        # update the critic
        agent.update_critic(ob_no, next_ob_no, re_n, terminal_n)



        # compute advantage
        adv_n = agent.estimate_advantage(ob_no, next_ob_no, re_n, terminal_n)

        # update actor
        agent.update_actor(ob_no, ac_na, adv_n)


        #raise NotImplementedError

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

# Main function
def main():
    # Handle command line arguments
    import argparse
    parser = argparse.ArgumentParser()

    # get the gym environment name and experiment name
    parser.add_argument('env_name', type=str)
    parser.add_argument('--exp_name', type=str, default='vac')

    # Whether to render the simulator and the discount to use
    parser.add_argument('--render', action='store_true')
    parser.add_argument('--discount', type=float, default=1.0)

    # no of training epochs and no of points fed to actor per update
    parser.add_argument('--n_iter', '-n', type=int, default=100)
    parser.add_argument('--batch_size', '-b', type=int, default=1000)

    # episode length and learning rate to use
    parser.add_argument('--ep_len', '-ep', type=float, default=-1.)
    parser.add_argument('--learning_rate', '-lr', type=float, default=5e-3)

    # whether to normalize advantages
    parser.add_argument('--dont_normalize_advantages', '-dna', action='store_true')

    # number of target updates and no of steps per update
    # TODO: not completely sure
    parser.add_argument('--num_target_updates', '-ntu', type=int, default=10)
    parser.add_argument('--num_grad_steps_per_target_update', '-ngsptu', type=int, default=10)

    # number used to set seed (steps of 10), and no of experiments
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--n_experiments', '-e', type=int, default=1)

    # no of hidden layer of nn, and the no of units in each layer
    parser.add_argument('--n_layers', '-l', type=int, default=2)
    parser.add_argument('--size', '-s', type=int, default=64)

    # parse arguments
    args = parser.parse_args()

    # get path to data directory, essentially ./data
    data_path = os.path.join(os.path.dirname(os.path.realpath(__file__)), 'data')

    # Create directory to save log file
    if not (os.path.exists(data_path)):
        os.makedirs(data_path)
    logdir = 'ac_' + args.exp_name + '_' + args.env_name + '_' + time.strftime("%d-%m-%Y_%H-%M-%S")
    logdir = os.path.join(data_path, logdir)
    if not(os.path.exists(logdir)):
        os.makedirs(logdir)

    # get path length from cli if specified, else set to none
    max_path_length = args.ep_len if args.ep_len > 0 else None

    # array for processes
    processes = []

    # run experiment with different seeds in parallel
    for e in range(args.n_experiments):
        seed = args.seed + 10*e
        print('Running experiment with seed %d'%seed)

        def train_func():
            train_AC(
                exp_name=args.exp_name,
                env_name=args.env_name,
                n_iter=args.n_iter,
                gamma=args.discount,
                min_timesteps_per_batch=args.batch_size,
                max_path_length=max_path_length,
                learning_rate=args.learning_rate,
                num_target_updates=args.num_target_updates,
                num_grad_steps_per_target_update=args.num_grad_steps_per_target_update,
                animate=args.render,
                logdir=os.path.join(logdir,'%d'%seed),
                normalize_advantages=not(args.dont_normalize_advantages),
                seed=seed,
                n_layers=args.n_layers,
                size=args.size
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


if __name__ == "__main__":
    main()
