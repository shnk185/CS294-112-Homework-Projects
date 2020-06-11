import uuid
import time
import pickle
import sys
import gym.spaces
import itertools
import numpy as np
import random
import tensorflow                as tf
import tensorflow.contrib.layers as layers
import tensorflow_probability as tfp
from collections import namedtuple
from dqn_utils import *

OptimizerSpec = namedtuple("OptimizerSpec", ["constructor", "kwargs", "lr_schedule"])

class QLearner(object):

  def __init__(
    self,
    env,
    q_func,
    optimizer_spec,
    session,
    exploration=LinearSchedule(1000000, 0.1),
    stopping_criterion=None,
    replay_buffer_size=1000000,
    batch_size=32,
    gamma=0.99,
    learning_starts=50000,
    learning_freq=4,
    frame_history_len=4,
    target_update_freq=10000,
    grad_norm_clipping=10,
    rew_file=None,
    double_q=True,
    lander=False,
    polyak=0.995):
    """Run Deep Q-learning algorithm.

    You can specify your own convnet using q_func.

    All schedules are w.r.t. total number of steps taken in the environment.

    Parameters
    ----------
    env: gym.Env
        gym environment to train on.
    q_func: function
        Model to use for computing the q function. It should accept the
        following named arguments:
            img_in: tf.Tensor
                tensorflow tensor representing the input image
            num_actions: int
                number of actions
            scope: str
                scope in which all the model related variables
                should be created
            reuse: bool
                whether previously created variables should be reused.
    optimizer_spec: OptimizerSpec
        Specifying the constructor and kwargs, as well as learning rate schedule
        for the optimizer
    session: tf.Session
        tensorflow session to use.
    exploration: rl_algs.deepq.utils.schedules.Schedule
        schedule for probability of chosing random action.

        here: LinearSchedule class from dqn_utils.py
        default: Go from 1.0 to 0.1 in 1 million timesteps
        note: a different schedule is used than default, fed in from
              run_dqn_atari.atari_learn
    stopping_criterion: (env, t) -> bool
        should return true when it's ok for the RL algorithm to stop.
        takes in env and the number of steps executed so far.

        default: None
    replay_buffer_size: int
        How many memories to store in the replay buffer.

        default: 1 million
    batch_size: int
        How many transitions to sample each time experience is replayed.

        default: 32
    gamma: float
        Discount Factor

        default: 0.99
    learning_starts: int
        After how many environment steps to start replaying experiences

        To enhance exploration, random actions are taken initially
        default: 50 thousand
    learning_freq: int
        How many steps of environment to take between every experience replay

        Take a step on bellman error when total timesteps is a multiple of this
        default: 4
    frame_history_len: int
        How many past frames to include as input to the model.

        This is enabled by the replay buffer.encode_recent_observation defined
        in dqn_utils.py
        default: 4
    target_update_freq: int
        How many experience replay rounds (not steps!) to perform between
        each update to the target Q network

        Current q net is copied to target when current net updates is a multiple
        of this number
        default: 10 thousand
    grad_norm_clipping: float or None
        If not None gradients' norms are clipped to this value.

        default: 10
    double_q: bool
        If True, then use double Q-learning to compute target values. Otherwise, use vanilla DQN.
        https://papers.nips.cc/paper/3964-double-q-learning.pdf

        default: True

    rew_file: Name of file to pickle rewards obtained

    lander: specify if lander task used
    """
    # enforce that observation is a list of real numbers
    # and action space is discrete
    assert type(env.observation_space) == gym.spaces.Box
    assert type(env.action_space)      == gym.spaces.Discrete

    # save target update frequency, optimizer spec and batch size for replay
    self.target_update_freq = target_update_freq
    self.optimizer_spec = optimizer_spec
    self.batch_size = batch_size

    # save learning frequency, learning start and stopping criterion
    self.learning_freq = learning_freq
    self.learning_starts = learning_starts
    self.stopping_criterion = stopping_criterion

    # save gym environment (with wrapper), tf.Session() and exploration schedule
    self.env = env
    self.session = session
    self.exploration = exploration

    # reward file name to pickle rewards obtained
    self.rew_file = str(uuid.uuid4()) + '.pkl' if rew_file is None else rew_file

    ###############
    # BUILD MODEL #
    ###############

    # env.observation_space is (dim, ) for usual envs (non-image) like HalfCheetah
    # or in this case the state of emulator, while for images it is
    # (height, width, channels) so this is used to find if images are being used
    if len(self.env.observation_space.shape) == 1:
        # This means we are running on low-dimensional observations (e.g. RAM)
        input_shape = self.env.observation_space.shape
    else:
        # unpack height width and channel size
        img_h, img_w, img_c = self.env.observation_space.shape

        # set the input shape with the channel dimension multiplied by frame
        # history size
        input_shape = (img_h, img_w, frame_history_len * img_c)

    # get the number of discrete actions
    self.num_actions = self.env.action_space.n

    # set up placeholders
    # placeholders for current and next observation (or state)
    # dims: [None(for batch size), rest of dims]
    # also use 8 bit int instead of float for tasks other than lander
    self.obs_t_ph              = tf.placeholder(
        tf.float32 if lander else tf.uint8, [None] + list(input_shape))
    self.obs_tp1_ph            = tf.placeholder(
        tf.float32 if lander else tf.uint8, [None] + list(input_shape))

    # placeholders for current action and reward
    # dims: [None(for batch size)]
    self.act_t_ph              = tf.placeholder(tf.int32,   [None])
    self.rew_t_ph              = tf.placeholder(tf.float32, [None])


    # placeholder for end of episode mask
    # this value is 1 if the next state corresponds to the end of an episode,
    # in which case there is no Q-value at the next state; at the end of an
    # episode, only the current state reward contributes to the target, not the
    # next state Q-value (i.e. target is just rew_t_ph, not rew_t_ph + gamma * q_tp1)

    # this mask can be used to mask values of next state when action in current
    # state led to termination when it was sampled, so tgt = reward only
    self.done_mask_ph          = tf.placeholder(tf.float32, [None])

    # casting to float on GPU ensures lower data transfer times.
    if lander:
      # if lander, just copy obs_t and obs_t'
      obs_t_float = self.obs_t_ph
      obs_tp1_float = self.obs_tp1_ph
    else:
      # if other, type cast to float and convert values [0, 255] -> [0, 1]
      obs_t_float   = tf.cast(self.obs_t_ph,   tf.float32) / 255.0
      obs_tp1_float = tf.cast(self.obs_tp1_ph, tf.float32) / 255.0

    # Here, you should fill in your own code to compute the Bellman error. This requires
    # evaluating the current and next Q-values and constructing the corresponding error.
    # TensorFlow will differentiate this error for you, you just need to pass it to the
    # optimizer. See assignment text for details.
    # Your code should produce one scalar-valued tensor: total_error
    # This will be passed to the optimizer in the provided code below.
    # Your code should also produce two collections of variables:
    # q_func_vars
    # target_q_func_vars
    # These should hold all of the variables of the Q-function network and target network,
    # respectively. A convenient way to get these is to make use of TF's "scope" feature.
    # For example, you can create your Q-function network with the scope "q_func" like this:
    # <something> = q_func(obs_t_float, num_actions, scope="q_func", reuse=False)
    # And then you can obtain the variables like this:
    # q_func_vars = tf.get_collection(tf.GraphKeys.GLOBAL_VARIABLES, scope='q_func')
    # Older versions of TensorFlow may require using "VARIABLES" instead of "GLOBAL_VARIABLES"
    # Tip: use huber_loss (from dqn_utils) instead of squared error when defining self.total_error

    # create self.total_error, a scalar to minimize
    # create / get all parameters of q func and target q func
    # self.total_loss should use huber_loss defined in dqn_utils.py
    # huber loss is used as unlike mse, it does not have a quadratic error when
    # difference between prediction and target is large
    ######

    # YOUR CODE HERE

    # define current and target q net
    # both will give q values of all actions when in obs s'
    q_curr = q_func(obs_tp1_float, num_actions=self.num_actions, scope=
                    "q_curr", reuse=False)
    q_tgt = q_func(obs_tp1_float, num_actions=self.num_actions, scope=
                    "q_tgt", reuse=False)

    # get best state action value for obs s'
    if double_q:
      # note: double dqn uses current q net for action selection
      # and target net for retrieving the q value
      # https://arxiv.org/abs/1509.06461

      # get the max action index by current q net
      _, ac_next = tf.nn.top_k(q_curr, k=1) #(bs, 1)

      # convert indices to row vector
      ac_next = tf.squeeze(tf.transpose(ac_next), axis=0) #(bs, )

      # get one hot encoding of ac_next and then use this mask to
      # get q values from target net
      one_hot = tf.one_hot(ac_next, depth=self.num_actions) #(bs, ac_dim)
      q_vals_next = tf.boolean_mask(q_tgt, one_hot) #(bs, )
      print('#debug double dqn mode!')

    else:
      # note: vanilla dqn uses only the target net in both action selection
      # and retrieving the q value
      # https://arxiv.org/abs/1312.5602

      # get the max value given by q_tgt
      q_vals_next, _ = tf.nn.top_k(q_tgt, k=1)

      # convert q values to 1d vector
      q_vals_next = tf.squeeze(tf.transpose(q_vals_next), axis=0)

      print('#debug vanilla dqn mode!')

    # uncomment for debugging
    #self.q_vals_next = q_vals_next

    # compute the target value as reward + discount * next_q
    # apply boolean mask to q_vals_next by multiplying with done_mask_ph
    # multiply by 1 - mask as mask has 1 for terminal obs (which are not needed)
    targets = self.rew_t_ph + (gamma * (q_vals_next * (1-self.done_mask_ph)))

    # TODO: as q_func_vars is fed in minimize and clip in train_fn, is this
    # unnecessary? did this as cannot allow gradient to flow through target
    targets = tf.stop_gradient(targets)

    # note: using same scope and reuse true to use same convnet as q_curr
    # feed in current obs to get q values for all actions possible
    q_curr_pred = q_func(obs_t_float, num_actions=self.num_actions, scope=
                    "q_curr", reuse=True)
    self.q_curr_pred = q_curr_pred # expose to self.step()

    # get q values for actions selected only (accc to buffer)
    # assuming act_t_ph dims (bs, )
    one_hot_pred = tf.one_hot(self.act_t_ph, depth=self.num_actions)
    predictions = tf.boolean_mask(q_curr_pred, one_hot_pred) #(bs, )


    # get the scalar total error
    # can use either sum or mean here, results in same update
    # note: no need to do abs here as it is done in defined huber loss func
    self.total_error = tf.reduce_mean(huber_loss(predictions-targets))

    # get collection of variables defined in scope q_curr and q_tgt
    q_func_vars = tf.get_collection(tf.GraphKeys.GLOBAL_VARIABLES,
                                    scope='q_curr')
    target_q_func_vars = tf.get_collection(tf.GraphKeys.GLOBAL_VARIABLES,
                                    scope='q_tgt')
    ######

    # construct optimization op (with gradient clipping)
    # scalar placeholder for lr
    self.learning_rate = tf.placeholder(tf.float32, (), name="learning_rate")

    # invoke optimizer defined in spec with lr placeholder and kwargs epsilon
    # and lr_schedule
    optimizer = self.optimizer_spec.constructor(learning_rate=self.learning_rate, **self.optimizer_spec.kwargs)

    # change the current q function variables (supplied as q_func_vars)
    # to minimize total_error, using optimizer defined above and clipping the gradient
    self.train_fn = minimize_and_clip(optimizer, self.total_error,
                 var_list=q_func_vars, clip_val=grad_norm_clipping)

    # update_target_fn will be called periodically to copy Q network to target Q network
    # this array holds the assign operations for all target net variables to
    # `copy` value of current net variables
    # note: non uniform lag (no averaging)
    # note2: there is available dqn_utils.compute_exponential_averages that can
    # be used for polyak averaging (skipped this as no decay rate given to use)
    update_target_fn = []

    # sort both target net and current q net variables by their name and zip them
    # Uncomment to use normal replace
    '''for var, var_target in zip(sorted(q_func_vars,        key=lambda v: v.name),
                               sorted(target_q_func_vars, key=lambda v: v.name)):
        # append assign ops from current q net variable to target net variable
        update_target_fn.append(var_target.assign(var))'''

    self.target_updates = 0
    # code for polyak averaging (exponential decay moving average)
    for var, var_target in zip(sorted(q_func_vars,        key=lambda v: v.name),
                               sorted(target_q_func_vars, key=lambda v: v.name)):
        # append assign ops from current q net variable to target net variable
        update_target_fn.append(var_target.assign(polyak * var_target +\
                                                (1 - polyak) * var))

    # create a single op to update the target net by grouping all variable
    # assign operations created earlier in update target fn
    self.update_target_fn = tf.group(*update_target_fn)

    # construct the replay buffer object using class in dqn_utils.py
    self.replay_buffer = ReplayBuffer(replay_buffer_size, frame_history_len, lander=lander)

    # Used after storing obs, to keep the index to later store ac, r, and done
    self.replay_buffer_idx = None

    ###############
    # RUN ENV     #
    ###############
    # whether q learning net has been initialized (first 50k it is not used)
    self.model_initialized = False

    # number of param updates to current q net
    self.num_param_updates = 0

    # mean episode reward is mean reward from last 100 episodes
    # best mean episode reward is the best mean obtained till now
    self.mean_episode_reward      = -float('nan')
    self.best_mean_episode_reward = -float('inf')

    # reset the simulator
    self.last_obs = self.env.reset()
    # to log progress periodically
    self.log_every_n_steps = 10000

    # hold start time to print time when logging progress
    self.start_time = None
    # used to record total number of timesteps that have passed
    self.t = 0

  # if there is a stopping criterion and it is satisfied, return 1
  def stopping_criterion_met(self):
    return self.stopping_criterion is not None and self.stopping_criterion(self.env, self.t)


  def step_env(self):
    ### 2. Step the env and store the transition
    # At this point, "self.last_obs" contains the latest observation that was
    # recorded from the simulator. Here, your code needs to store this
    # observation and its outcome (reward, next observation, etc.) into
    # the replay buffer while stepping the simulator forward one step.
    # At the end of this block of code, the simulator should have been
    # advanced one step, and the replay buffer should contain one more
    # transition.
    # Specifically, self.last_obs must point to the new latest observation.
    # Useful functions you'll need to call:
    # obs, reward, done, info = env.step(action)
    # this steps the environment forward one step
    # obs = env.reset()
    # this resets the environment if you reached an episode boundary.
    # Don't forget to call env.reset() to get a new observation if done
    # is true!!
    # Note that you cannot use "self.last_obs" directly as input
    # into your network, since it needs to be processed to include context
    # from previous frames. You should check out the replay buffer
    # implementation in dqn_utils.py to see what functionality the replay
    # buffer exposes. The replay buffer has a function called
    # encode_recent_observation that will take the latest observation
    # that you pushed into the buffer and compute the corresponding
    # input that should be given to a Q network by appending some
    # previous frames.
    # Don't forget to include epsilon greedy exploration!
    # And remember that the first time you enter this loop, the model
    # may not yet have been initialized (but of course, the first step
    # might as well be random, since you haven't trained your net...)

    # self.last_obs contains last obs of simulator, i.e. the last frame encountered
    # store this observation into replay buffer defined earlier,
    # take a step using this observation (eps greedy) Use env.step(action)
    # then store this obs, reward and action taken in the buffer
    # using replay buffer api provided. point self.last_obs to the new obs
    # if done, use env.reset() to get next obs
    # Don't use self.last_obs directly as input to q value pred net, as we need
    # 4 frame history to compute it.
    ####


    # YOUR CODE HERE
    # given the last obs, store that obs
    # check if acting randomly, else
    # get observation corresponding to that
    # in form of history, find the q value, using this find the action?
    # take a step using action to get next obs, reward, and done status
    # save obs, reward, done in replay buffer
    # if done, reset simulator, else save next obs in last obs
    # random actions are taken at start to fill the buffer and maybe also to
    # prevent perforamance loss that is impossible to recover from

    # save latest observation in buffer, and get it's index
    self.replay_buffer_idx = self.replay_buffer.store_frame(self.last_obs)

    # get epsilon
    epsilon = self.exploration.value(self.t)

    # odds of exploring epsilon
    explore = np.random.binomial(1, epsilon)

    # act randomly if model is not initialized or exploring, else act greedily
    if explore or not(self.model_initialized):
      # get a random action from [0, self.num_actions)
      # alternatively just env.sample() can be used
      ac_next = np.random.randint(self.num_actions)
    else:
      # retrieve input for obs, by getting recent mem from replay buffer
      # note: assumes that current obs is already stored in buffer
      valid_obs = self.replay_buffer.encode_recent_observation()

      # get q values of each action for current obs using current q net
      q_vals = self.session.run(self.q_curr_pred,
                              feed_dict={self.obs_t_ph:[valid_obs]})

      # remove batch dim from retrieved q values
      q_vals = np.squeeze(q_vals, axis=0)

      # action is the index of maximum q value
      ac_next = np.argmax(q_vals)

      # uncomment for debugging
      #print(ac_next)

    # take this action in the environment
    obs, rew, done, _ = self.env.step(ac_next)

    # store rest of the info in replay buffer at same index as obs was stored
    self.replay_buffer.store_effect(self.replay_buffer_idx, ac_next, rew, done)

    # if terminated, reset observation, else copy it
    if done:
      self.last_obs = self.env.reset()
    else:
      self.last_obs = obs


  def update_model(self):
    ### 3. Perform experience replay and train the network.
    # note that this is only done if the replay buffer contains enough samples
    # for us to learn something useful -- until then, the model will not be
    # initialized and random actions should be taken

    # if no of timesteps have exceeded learning starts (default: 50 k)
    # and this timestep is a multiple of learning freq (default: 4)
    # and batch size number of points can be sampled from the buffer
    if (self.t > self.learning_starts and \
        self.t % self.learning_freq == 0 and \
        self.replay_buffer.can_sample(self.batch_size)):
      # Here, you should perform training. Training consists of four steps:
      # 3.a: use the replay buffer to sample a batch of transitions (see the
      # replay buffer code for function definition, each batch that you sample
      # should consist of current observations, current actions, rewards,
      # next observations, and done indicator).
      # 3.b: initialize the model if it has not been initialized yet; to do
      # that, call
      #    initialize_interdependent_variables(self.session, tf.global_variables(), {
      #        self.obs_t_ph: obs_t_batch,
      #        self.obs_tp1_ph: obs_tp1_batch,
      #    })
      # where obs_t_batch and obs_tp1_batch are the batches of observations at
      # the current and next time step. The boolean variable model_initialized
      # indicates whether or not the model has been initialized.
      # Remember that you have to update the target network too (see 3.d)!
      # 3.c: train the model. To do this, you'll need to use the self.train_fn and
      # self.total_error ops that were created earlier: self.total_error is what you
      # created to compute the total Bellman error in a batch, and self.train_fn
      # will actually perform a gradient step and update the network parameters
      # to reduce total_error. When calling self.session.run on these you'll need to
      # populate the following placeholders:
      # self.obs_t_ph
      # self.act_t_ph
      # self.rew_t_ph
      # self.obs_tp1_ph
      # self.done_mask_ph
      # (this is needed for computing self.total_error)
      # self.learning_rate -- you can get this from self.optimizer_spec.lr_schedule.value(t)
      # (this is needed by the optimizer to choose the learning rate)
      # 3.d: periodically update the target network by calling
      # self.session.run(self.update_target_fn)
      # you should update every target_update_freq steps, and you may find the
      # variable self.num_param_updates useful for this (it was initialized to 0)

      # first, use replay buffer to sample batch_size number of random transitions
      # use replay buffer api to get this (dqn_utils.py)

      # second, initialize both tgt net and q net if not initialized already
      # using initialize_interdependent_variables (dqn_utils.py)
      # model_initialized can be used to check status

      # third, update the current q net using samples from buffer
      # use self.train_fn (minimize total error) and
      # self.total_error (find error on experience sampled)
      # need to populate placeholders for obs, obs+1, ac, rew, done, and lr

      # fourth, periodically update the target net
      # using self.update_target_fn
      #####

      # YOUR CODE HERE
      # get batch_size number of obs, obs_n, ac, rew and done
      obs_batch, act_batch, rew_batch, next_obs_batch, done_mask = self.replay_buffer.sample(self.batch_size)

      # if convnets not initialized, initialize them and set model init status
      if not(self.model_initialized):
        initialize_interdependent_variables(self.session, tf.global_variables(),
                                            {self.obs_t_ph: obs_batch,
                                            self.obs_tp1_ph: next_obs_batch})
        self.model_initialized = True

      # get the learning rate from piecewise schedule
      learning_rate = self.optimizer_spec.lr_schedule.value(self.t)

      # compute the bellman error and take gradient step on it
      bellman_error, _ = self.session.run([self.total_error, self.train_fn],
                                        feed_dict={self.obs_t_ph:obs_batch,
                                                    self.act_t_ph:act_batch,
                                                    self.rew_t_ph:rew_batch,
                                                    self.obs_tp1_ph:next_obs_batch,
                                                    self.done_mask_ph:done_mask,
                                                    self.learning_rate:learning_rate})

      # increment number of parameter updates
      self.num_param_updates += 1

      # copy current q net to target net periodically
      if self.num_param_updates % self.target_update_freq == 0:
        _ = self.session.run(self.update_target_fn)
        self.target_updates += 1

    # time incremented regardless
    self.t += 1

  # TODO: what is this?
  def log_progress(self):
    episode_rewards = get_wrapper_by_name(self.env, "Monitor").get_episode_rewards()

    if len(episode_rewards) > 0:
      self.mean_episode_reward = np.mean(episode_rewards[-100:])

    if len(episode_rewards) > 100:
      self.best_mean_episode_reward = max(self.best_mean_episode_reward, self.mean_episode_reward)

    if self.t % self.log_every_n_steps == 0 and self.model_initialized:
      print("Timestep %d" % (self.t,))
      print("mean reward (100 episodes) %f" % self.mean_episode_reward)
      print("best mean reward %f" % self.best_mean_episode_reward)
      print("episodes %d" % len(episode_rewards))
      print("exploration %f" % self.exploration.value(self.t))
      print("learning_rate %f" % self.optimizer_spec.lr_schedule.value(self.t))
      if self.start_time is not None:
        print("running time %f" % ((time.time() - self.start_time) / 60.))
      print('target updates: ', self.target_updates)
      print('target update freq: ', self.target_update_freq)

      self.start_time = time.time()

      sys.stdout.flush()

      with open(self.rew_file, 'wb') as f:
        pickle.dump(episode_rewards, f, pickle.HIGHEST_PROTOCOL)

      # write out progess to file, tab separated
      with open('log_'+self.rew_file[:2]+'.txt', 'a') as f:
        f.write(str(self.t))
        f.write('\t')
        f.write(str(self.mean_episode_reward))
        f.write('\t')
        f.write(str(self.best_mean_episode_reward))
        f.write('\t')
        f.write(str(len(episode_rewards)))
        f.write('\t')
        f.write(str(self.exploration.value(self.t)))
        f.write('\t')
        f.write(str(self.optimizer_spec.lr_schedule.value(self.t)))
        f.write('\t')
        f.write(str((time.time() - self.start_time) / 60.))
        f.write('\t')
        f.write(str(self.target_updates))
        f.write('\t')
        f.write(str(self.target_update_freq))
        f.write('\n')


def learn(*args, **kwargs):
  # Create a Qlearner object by supplying args and kwargs,
  # args refer to positional arguments, while kwargs are named arguments
  alg = QLearner(*args, **kwargs)
  print('#debug init ended well!')

  while not alg.stopping_criterion_met():
    alg.step_env()
    # at this point, the environment should have been advanced one step (and
    # reset if done was true), and self.last_obs should point to the new latest
    # observation
    alg.update_model()
    alg.log_progress()
