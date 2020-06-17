import time

import tensorflow as tf
import numpy as np
import tensorflow_probability as tfp
import utils


class ModelBasedPolicy(object):
    """
    This is a policy class that has it's own dynamics model,
    facilities to train that model provided data,
    predicting best action for provided state by generating random sequence
    of actions using random shooting method and selecting action sequence
    according to how well it performs in it's model
    (model predictive control)
    """

    def __init__(self,
                 env,
                 init_dataset,
                 horizon=15,
                 num_random_action_selection=4096,
                 nn_layers=1):
        """
        Saves a reference to cost function of gym environment,
        action and state dimensions, range of actions,
        initial dataset, horizon and number of random sequences for mpc.
        hyperparameters of nn, and placeholders, tensorflow operations
        related to graph

        env: gym env to use
        init_dataset: initial dataset collected using some random policy
        horizon: horizon length for planning via mpc
        num_random_action_selection: length of random sequence to evaluate with
                                    model
        nn_layers: number of layers in nn
        """
        # save the cost function of env
        self._cost_fn = env.cost_fn

        # save state and action dimensions
        self._state_dim = env.observation_space.shape[0]
        self._action_dim = env.action_space.shape[0]

        # save lowest and highest possible values for action space
        self._action_space_low = env.action_space.low
        self._action_space_high = env.action_space.high

        # save initial dataset
        self._init_dataset = init_dataset

        # save horizon and number of action sequences to evaluate for mpc
        self._horizon = horizon
        self._num_random_action_selection = num_random_action_selection

        # number of layers in nn and learning rate
        self._nn_layers = nn_layers
        self._learning_rate = 1e-3

        # These are the attributes that can be used in functions other
        # than _setup_graph to modularize the code
        self._sess, self._state_ph, self._action_ph, self._next_state_ph,\
            self._next_state_pred, self._loss, self._optimizer, self._best_action = self._setup_graph()

    def _setup_placeholders(self):
        """
            Creates the placeholders used for training, prediction, and action selection

            returns:
                state_ph: current state
                action_ph: current_action
                next_state_ph: next state

            implementation details:
                (a) the placeholders should have 2 dimensions,
                    in which the 1st dimension is variable length (i.e., None)
        """
        ### PROBLEM 1
        ### YOUR CODE HERE

        # define placeholder for state and action, with their respective
        # second dimension as supplied
        state_ph = tf.placeholder(shape=[None, self._state_dim],
                                name='state_ph',
                                dtype=tf.float32)
        action_ph = tf.placeholder(shape=[None, self._action_dim],
                                name='action_ph',
                                dtype=tf.float32)

        # define placeholder for next state
        next_state_ph = tf.placeholder(shape=[None, self._state_dim],
                                        name= 'next_state_ph',
                                        dtype=tf.float32)

        return state_ph, action_ph, next_state_ph

    def _dynamics_func(self, state_ph, action_ph, reuse):
        """
            Takes as input a state and action, and predicts the next state

            returns:
                next_state_pred: predicted next state

            implementation details (in order):
                (a) Normalize both the state and action by using the statistics of self._init_dataset and
                    the utils.normalize function
                (b) Concatenate the normalized state and action
                (c) Pass the concatenated, normalized state-action tensor through a neural network with
                    self._nn_layers number of layers using the function utils.build_mlp. The resulting output
                    is the normalized predicted difference between the next state and the current state
                (d) Unnormalize the delta state prediction, and add it to the current state in order to produce
                    the predicted next state
            Args:
            state_ph: state placeholder
            action_ph: action placeholder
            reuse: whether to declare a new neural net for dynamics, or just
                    use an already defined one. set as needed.

        """
        ### PROBLEM 1
        ### YOUR CODE HERE

        # operations to normalize the states and actions,
        # using the statistics of initial dataset
        # critical: at evaluation also, this uses same mean, std as is necessary
        normalized_states = utils.normalize(state_ph, self._init_dataset.state_mean,
                                            self._init_dataset.state_std)
        normalized_actions = utils.normalize(action_ph, self._init_dataset.action_mean,
                                            self._init_dataset.action_std)

        # operation to concatenate normalized state and actions, along axis 1
        normalized_state_actions = tf.concat([normalized_states,
                                            normalized_actions], axis=1)

        # get the normalized predicted difference between current state and
        # next state by building a nn with normalized state action as input
        normalized_pred_difference = utils.build_mlp(normalized_state_actions,
                                                    self._state_dim,
                                                    'dynamics_delta_model',
                                                    self._nn_layers,
                                                    reuse=reuse)

        # unnormalize the output of nn to get delta
        # critical: at evaluation also, this uses same mean, std as is necessary
        unnormalize_pred_difference = utils.unnormalize(normalized_pred_difference,
                                                        self._init_dataset.delta_state_mean,
                                                        self._init_dataset.delta_state_std)

        # add unnormalized pred difference to the states to get next state preds
        next_state_pred = state_ph + unnormalize_pred_difference

        return next_state_pred

    def _setup_training(self, state_ph, next_state_ph, next_state_pred):
        """
            Takes as input the current state, next state, and predicted next state, and returns
            the loss and optimizer for training the dynamics model

            returns:
                loss: Scalar loss tensor
                optimizer: Operation used to perform gradient descent

            implementation details (in order):
                (a) Compute both the actual state difference and the predicted state difference
                (b) Normalize both of these state differences by using the statistics of self._init_dataset and
                    the utils.normalize function
                (c) The loss function is the mean-squared-error between the normalized state difference and
                    normalized predicted state difference
                (d) Create the optimizer by minimizing the loss using the Adam optimizer with self._learning_rate

        """
        ### PROBLEM 1
        ### YOUR CODE HERE

        # operations for actual state difference and predicted state difference
        actual_diff = next_state_ph - state_ph
        pred_diff = next_state_pred - state_ph

        # operations to normalize both actual diff and pred diff
        normalized_actual_diff = utils.normalize(actual_diff,
                                                self._init_dataset.delta_state_mean,
                                                self._init_dataset.delta_state_std)
        normalized_pred_diff = utils.normalize(pred_diff,
                                                self._init_dataset.delta_state_mean,
                                                self._init_dataset.delta_state_std)

        # loss is mse between normalized actual and predicted diff
        loss = tf.losses.mean_squared_error(normalized_actual_diff,
                                        normalized_pred_diff)

        # define optimizer to minimize this loss (note: this is the train_fn)
        optimizer = tf.train.AdamOptimizer(self._learning_rate).minimize(loss)

        return loss, optimizer

    def _setup_action_selection(self, state_ph):
        """
            Computes the best action from the current state by using randomly sampled action sequences
            to predict future states, evaluating these predictions according to a cost function,
            selecting the action sequence with the lowest cost, and returning the first action in that sequence

            returns:
                best_action: the action that minimizes the cost function (tensor with shape [self._action_dim])

            implementation details (in order):
                (a) We will assume state_ph has a batch size of 1 whenever action selection is performed
                (b) Randomly sample uniformly self._num_random_action_selection number of action sequences,
                    each of length self._horizon
                (c) Starting from the input state, unroll each action sequence using your neural network
                    dynamics model
                (d) While unrolling the action sequences, keep track of the cost of each action sequence
                    using self._cost_fn
                (e) Find the action sequence with the lowest cost, and return the first action in that sequence

            Hints:
                (i) self._cost_fn takes three arguments: states, actions, and next states. These arguments are
                    2-dimensional tensors, where the 1st dimension is the batch size and the 2nd dimension is the
                    state or action size
                (ii) You should call self._dynamics_func and self._cost_fn a total of self._horizon times
                (iii) Use tf.random_uniform(...) to generate the random action sequences

        """
        ### PROBLEM 2
        ### YOUR CODE HERE
        print(state_ph.get_shape())

        # duplicate state_ph (assumed to be of dims [1, state_dim]) rows
        # number of random sequences times.
        # i.e. get tensor of dims [no of random sequences, state_dim]
        # note: this allows to do both: unroll all sequences and evaluate
        # cost at together for all sequences
        state_ph = tf.matmul(tf.ones([self._num_random_action_selection,1]),
                                     state_ph)

        # create a 1-d array of zeros to hold the accumulated cost
        # for each random sequence of actions from current state
        # stored as [cost_seq1, cost_seq2 ... cost_seqn]
        cost = tf.zeros([self._num_random_action_selection,], dtype=tf.float32)

        # operation to generate provided number of random action sequences,
        # of length horizon, with these random numbers being within provided env
        # range. output will be rows having a sequence, and each element in the
        # row is a 1-d vector corresponding to the action of dims _action_dim
        random_action_sequences = tf.random.uniform(shape=[self._num_random_action_selection,
                                                    self._horizon,
                                                    self._action_dim],
                                                    minval=self._action_space_low,
                                                    maxval=self._action_space_high)

        # get another reference to state_ph,
        # note: this is unnecessary in random shooting but provides
        # clarity to the code
        cur_state = state_ph

        # perform the unrolling provided horizon number of times,
        # cost is evaluated these number of timesteps, by rolling forward
        # using learnt dynamics model
        # TODO: the code below will add horizon number of operations
        for unroll in range(self._horizon):

            # get operations to get next states for all the random sequences of
            # actions, by feeding in the current state, action which is
            # proposed to take in the current state, and reuse set to true
            # note: reuse here is true to use same nn as defined in
            # self._next_state_pred
            next_state_pred = self._dynamics_func(cur_state,
                                                random_action_sequences[:, unroll, :],
                                                reuse=True)

            # Uncomment next three lines to get shapes
            #print(random_action_sequences[:, unroll, :].get_shape())
            #print(cur_state.get_shape())
            #print(next_state_pred.get_shape())

            # get operations to get cost for the current state, action and next
            # state for all random sequences of actions, by feeding in the
            # current state, action which is proposed for the current state,
            # and next state got by rolling forward learnt dynamics model.
            # note: cost here is subtracted, so that later taking it's max
            # gives the best sequence (one with lowest cost)
            # note2: cost is a 1-d array because cost_fn returns a 1-d array
            cost -= self._cost_fn(cur_state,
                                random_action_sequences[:, unroll, :],
                                 next_state_pred)

            # Uncomment next line to get shape of cost
            # print(cost.get_shape())

            # set current states to be next states predicted by model
            # for each random sequence of actions
            cur_state = next_state_pred

        # taking the max on the cost (1-d array), now gives the `least` cost
        min_cost, min_index = tf.nn.top_k(cost, k=1)

        # min_index should just be a scalar now
        min_index = tf.squeeze(min_index)

        # go to the sequence suggested by min_index, and then retrieve only
        # the first action, expected dims: (self._ac_dim, )
        best_action = random_action_sequences[min_index][0]

        return best_action, cost

    def _setup_graph(self):
        """
        Sets up the tensorflow computation graph for training, prediction, and action selection

        The variables returned will be set as class attributes (see __init__)
        """
        # Get a tf.Session() object
        sess = tf.Session()

        ### PROBLEM 1
        ### YOUR CODE HERE

        # get state, action and next state placeholders
        state_ph, action_ph, next_state_ph = self._setup_placeholders()

        # operation for next state predictions
        next_state_pred = self._dynamics_func(state_ph, action_ph, reuse=False)

        # get the loss and optimizer operations by feeding in the state and
        # action placeholders along with the next state prediction operation
        loss, optimizer = self._setup_training(state_ph,
                                        next_state_ph,
                                        next_state_pred)

        ### PROBLEM 2
        ### YOUR CODE HERE

        # get best action by random shooting and cost of all sequences
        best_action, self._cost = self._setup_action_selection(state_ph)

        # initialize all global variables
        sess.run(tf.global_variables_initializer())

        # Uncomment next line to save graph structure to disk
        # self.writer = tf.summary.FileWriter('./graphs/rs/', tf.get_default_graph())

        return sess, state_ph, action_ph, next_state_ph, \
                next_state_pred, loss, optimizer, best_action

    def train_step(self, states, actions, next_states):
        """
        Performs one step of gradient descent

        returns:
            loss: the loss from performing gradient descent
        """
        ### PROBLEM 1
        ### YOUR CODE HERE

        # run the optimizer and loss op to train the dynamics using provided
        # state, action and next state tuples
        _, loss = self._sess.run([self._optimizer, self._loss], feed_dict={self._state_ph:states,
                                                    self._action_ph:actions,
                                                    self._next_state_ph:next_states})

        return loss

    def predict(self, state, action):
        """
        Predicts the next state given the current state and action

        returns:
            next_state_pred: predicted next state

        implementation detils:
            (i) The state and action arguments are 1-dimensional vectors (NO batch dimension)
        """
        assert np.shape(state) == (self._state_dim,)
        assert np.shape(action) == (self._action_dim,)

        ### PROBLEM 1
        ### YOUR CODE HERE

        # get next state pred by feeding in current state and action
        next_state_pred = self._sess.run(self._next_state_pred, feed_dict={
                                                                self._state_ph:[state],
                                                                self._action_ph:[action]})

        # remove batch dim from next state
        next_state_pred = next_state_pred[0]

        assert np.shape(next_state_pred) == (self._state_dim,)
        return next_state_pred

    def get_action(self, state):
        """
        Computes the action that minimizes the cost function given the current state

        returns:
            best_action: the best action
        """
        assert np.shape(state) == (self._state_dim,)

        ### PROBLEM 2
        ### YOUR CODE HERE

        best_action,cost = self._sess.run([self._best_action,self._cost], feed_dict={
                                                                self._state_ph:[state]})

        # Uncomment next three lines to get best, worst average and top 25 cost
        #print('#debug best cost: {}, worst cost: {}'.format(-1*max(cost), -1*min(cost)))
        #print('#debug average cost: ', -1 * np.mean(cost))
        #print('#debug elites cost: ', -1* np.sort(cost)[-25:])

        assert np.shape(best_action) == (self._action_dim,)
        return best_action

class CrossEntropyPolicy(object):
    """
    This is a policy class that has it's own dynamics model,
    facilities to train that model provided data,
    predicting best action for provided state by generating random
    sequence of actions using cross entropy method and selecting the best
    according to how well it performs in it's model
    (model predictive control)
    """

    def __init__(self,
                 env,
                 init_dataset,
                 horizon=15,
                 num_random_action_selection=4096,
                 nn_layers=1):
        """
        Saves a reference to cost function of gym environment,
        action and state dimensions, range of actions,
        initial dataset, horizon and number of random sequences for mpc.
        hyperparameters of nn, and placeholders, tensorflow operations
        related to graph

        env: gym env to use
        init_dataset: initial dataset collected using some random policy
        horizon: horizon length for planning via mpc
        num_random_action_selection: length of random sequence to evaluate with
                                    model
        nn_layers: number of layers in nn
        """
        # save the cost function of env
        self._cost_fn = env.cost_fn

        # save state and action dimensions
        self._state_dim = env.observation_space.shape[0]
        self._action_dim = env.action_space.shape[0]

        # save lowest and highest possible values for action space
        self._action_space_low = env.action_space.low
        self._action_space_high = env.action_space.high

        # save initial dataset
        self._init_dataset = init_dataset

        # save horizon and number of action sequences to evaluate for mpc
        self._horizon = horizon
        self._num_random_action_selection = num_random_action_selection

        # number of layers in nn and learning rate
        self._nn_layers = nn_layers
        self._learning_rate = 1e-3

        # add this percent of the new stats to old, 0.4 < x < 1 works well
        # used in cross entropy method, here a value close to 1 is preferred
        self._alpha = 1

        # Number of sample points to evaluate per iteration, and number
        # of elites to select, p% are selected (here 20%)
        self._sample_size = 256
        self._elite_samples = int(0.2 * self._sample_size)

        # These are the attributes that can be used in functions other
        # than _setup_graph to modularize the code
        self._sess, self._state_ph, self._action_ph, self._next_state_ph,\
            self._next_state_pred, self._loss, self._optimizer, self._best_action = self._setup_graph()

    def _setup_placeholders(self):
        """
            Creates the placeholders used for training, prediction, and action selection

            returns:
                state_ph: current state
                action_ph: current_action
                next_state_ph: next state

            implementation details:
                (a) the placeholders should have 2 dimensions,
                    in which the 1st dimension is variable length (i.e., None)
        """
        ### PROBLEM 1
        ### YOUR CODE HERE

        # define placeholder for state and action, with their respective
        # second dimension as supplied
        state_ph = tf.placeholder(shape=[None, self._state_dim],
                                name='state_ph',
                                dtype=tf.float32)
        action_ph = tf.placeholder(shape=[None, self._action_dim],
                                name='action_ph',
                                dtype=tf.float32)

        # define placeholder for next state
        next_state_ph = tf.placeholder(shape=[None, self._state_dim],
                                        name= 'next_state_ph',
                                        dtype=tf.float32)

        return state_ph, action_ph, next_state_ph

    def _dynamics_func(self, state_ph, action_ph, reuse):
        """
            Takes as input a state and action, and predicts the next state

            returns:
                next_state_pred: predicted next state

            implementation details (in order):
                (a) Normalize both the state and action by using the statistics of self._init_dataset and
                    the utils.normalize function
                (b) Concatenate the normalized state and action
                (c) Pass the concatenated, normalized state-action tensor through a neural network with
                    self._nn_layers number of layers using the function utils.build_mlp. The resulting output
                    is the normalized predicted difference between the next state and the current state
                (d) Unnormalize the delta state prediction, and add it to the current state in order to produce
                    the predicted next state
            Args:
            state_ph: state placeholder
            action_ph: action placeholder
            reuse: whether to declare a new neural net for dynamics, or just
                    use an already defined one. set as needed.

        """
        ### PROBLEM 1
        ### YOUR CODE HERE

        # operations to normalize the states and actions,
        # using the statistics of initial dataset
        # critical: at evaluation also, this uses same mean, std as is necessary
        normalized_states = utils.normalize(state_ph, self._init_dataset.state_mean,
                                            self._init_dataset.state_std)
        normalized_actions = utils.normalize(action_ph, self._init_dataset.action_mean,
                                            self._init_dataset.action_std)

        # operation to concatenate normalized state and actions, along axis 1
        normalized_state_actions = tf.concat([normalized_states,
                                            normalized_actions], axis=1)

        # get the normalized predicted difference between current state and
        # next state by building a nn with normalized state action as input
        normalized_pred_difference = utils.build_mlp(normalized_state_actions,
                                                    self._state_dim,
                                                    'dynamics_delta_model',
                                                    self._nn_layers,
                                                    reuse=reuse)

        # unnormalize the output of nn to get delta
        # critical: at evaluation also, this uses same mean, std as is necessary
        unnormalize_pred_difference = utils.unnormalize(normalized_pred_difference,
                                                        self._init_dataset.delta_state_mean,
                                                        self._init_dataset.delta_state_std)

        # add unnormalized pred difference to the states to get next state preds
        next_state_pred = state_ph + unnormalize_pred_difference

        return next_state_pred

    def _setup_training(self, state_ph, next_state_ph, next_state_pred):
        """
            Takes as input the current state, next state, and predicted next state, and returns
            the loss and optimizer for training the dynamics model

            returns:
                loss: Scalar loss tensor
                optimizer: Operation used to perform gradient descent

            implementation details (in order):
                (a) Compute both the actual state difference and the predicted state difference
                (b) Normalize both of these state differences by using the statistics of self._init_dataset and
                    the utils.normalize function
                (c) The loss function is the mean-squared-error between the normalized state difference and
                    normalized predicted state difference
                (d) Create the optimizer by minimizing the loss using the Adam optimizer with self._learning_rate

        """
        ### PROBLEM 1
        ### YOUR CODE HERE

        # operations for actual state difference and predicted state difference
        actual_diff = next_state_ph - state_ph
        pred_diff = next_state_pred - state_ph

        # operations to normalize both actual diff and pred diff
        normalized_actual_diff = utils.normalize(actual_diff,
                                                self._init_dataset.delta_state_mean,
                                                self._init_dataset.delta_state_std)
        normalized_pred_diff = utils.normalize(pred_diff,
                                                self._init_dataset.delta_state_mean,
                                                self._init_dataset.delta_state_std)

        # loss is mse between normalized actual and predicted diff
        loss = tf.losses.mean_squared_error(normalized_actual_diff,
                                        normalized_pred_diff)

        # define optimizer to minimize this loss (note: this is the train_fn)
        optimizer = tf.train.AdamOptimizer(self._learning_rate).minimize(loss)

        return loss, optimizer

    def _setup_action_selection(self, state_ph):
        """
            Computes the best action from the current state by using randomly sampled action sequences
            to predict future states, evaluating these predictions according to a cost function,
            selecting the action sequence with the lowest cost, and returning the first action in that sequence

            returns:
                best_action: the action that minimizes the cost function (tensor with shape [self._action_dim])

            implementation details (in order):
                (a) We will assume state_ph has a batch size of 1 whenever action selection is performed
                (b) Randomly sample uniformly self._num_random_action_selection number of action sequences,
                    each of length self._horizon
                (c) Starting from the input state, unroll each action sequence using your neural network
                    dynamics model
                (d) While unrolling the action sequences, keep track of the cost of each action sequence
                    using self._cost_fn
                (e) Find the action sequence with the lowest cost, and return the first action in that sequence

            Hints:
                (i) self._cost_fn takes three arguments: states, actions, and next states. These arguments are
                    2-dimensional tensors, where the 1st dimension is the batch size and the 2nd dimension is the
                    state or action size
                (ii) You should call self._dynamics_func and self._cost_fn a total of self._horizon times
                (iii) Use tf.random_uniform(...) to generate the random action sequences

        """
        ### PROBLEM 2
        ### YOUR CODE HERE
        print(state_ph.get_shape())

        # duplicate state_ph (assumed to be of dims [1, state_dim]) rows
        # sample size dimes.
        # i.e. get tensor of dims [no of samples, state_dim]
        # note: this allows to do both: unroll all sequences and evaluate
        # cost at together for all sequences
        state_ph = tf.matmul(tf.ones([self._sample_size ,1]), state_ph)

        # this tensor will concatenate costs for every ce iteration,
        # can be useful in seeing whether action selection is improving
        cost2 = tf.zeros([1, self._sample_size], dtype=tf.float32)

        # mean and std to create gaussian dist from initially,
        # note: this is a flattened dist, actions are extracted after sampling
        # and splitting
        mu = tf.zeros([self._action_dim * self._horizon,], dtype=tf.float32)
        sigma = tf.ones([self._action_dim * self._horizon,], dtype=tf.float32)

        # this tensor will concatenate sigma for every ce iteration,
        # can be useful in seeing whether it is converging too fast
        sigma2 = tf.ones([1, self._action_dim * self._horizon], dtype=tf.float32)

        # run cross entropy method for total samples / sample size times
        for ce_iter in range(self._num_random_action_selection  //\
                            self._sample_size):

            # hold costs of the trajectories
            # critical: needs to be zero before start of each ce iteration
            cost = tf.zeros([self._sample_size,], dtype=tf.float32)

            # create a truncated normal dist, using current mu and sigma,
            # high and low according to the environment
            dist = tfp.distributions.TruncatedNormal(mu,
                                                    sigma,
                                                    np.tile(self._action_space_low, self._horizon),
                                                    np.tile(self._action_space_high, self._horizon))

            # Uncomment next two lines to see the dimensions of sampling
            # d = dist.sample([self._sample_size])
            # print(d.get_shape())

            # sample from the distribution and split it's output to get
            # sample_horizon different columns, each corresponding to action
            # at timestep t
            random_action_sequences = tf.split(dist.sample([self._sample_size]),
                                            num_or_size_splits=self._horizon, axis=1)

            # Uncomment next line to see shape of a batch of actions at timestep t
            #print('#debug one batch_action: ', random_action_sequences[0].get_shape())

            # set current state to start state before unrolling action sequences
            cur_state = state_ph

            # unroll provided horizon number of times
            for unroll in range(self._horizon):

                # get the next state preds from dynamics,
                # reuse set to true to use same nn as defined earlier
                next_state_pred = self._dynamics_func(cur_state,
                                                    random_action_sequences[unroll],
                                                    reuse=True)

                # get cost for state action next state tuple
                cost -= self._cost_fn(cur_state,
                                    random_action_sequences[unroll],
                                     next_state_pred)

                # set current state to next state
                cur_state = next_state_pred

            # get best action
            min_cost, min_index = tf.nn.top_k(cost, k=1)

            # min_index should just be a scalar now
            min_index = tf.squeeze(min_index)

            # go to the sequence suggested by min_index, and then retrieve only
            # the first action, expected dims: (self._ac_dim, )
            best_action = random_action_sequences[0][min_index]

            # get elite sample number of best costs
            min_cost, min_index = tf.nn.top_k(cost, k=self._elite_samples)

            # using the indices get the elite action sequences
            # sequences are concatenated to get flattened 1-d tensor
            elites = tf.gather(tf.concat(random_action_sequences, axis=1), min_index)

            # compute new mean and std
            mu = self._alpha * (tf.reduce_mean(elites, axis=0)) + mu * (1-self._alpha)
            sigma = self._alpha * (tf.math.reduce_std(elites, axis=0)) + sigma * (1-self._alpha)

            # concatenate the debugging outputs, cost and standard deviations
            # at every iteration
            cost2 = tf.concat([cost2, [cost]], axis=0)
            sigma2 = tf.concat([sigma2, [sigma]], axis=0)

            # debugging output to get all the action sequences at last iteration
            actions = random_action_sequences

        return best_action, cost2, sigma2, actions

    def _setup_graph(self):
        """
        Sets up the tensorflow computation graph for training, prediction, and action selection

        The variables returned will be set as class attributes (see __init__)
        """
        # Get a tf.Session() object
        sess = tf.Session()

        ### PROBLEM 1
        ### YOUR CODE HERE

        # get state, action and next state placeholders
        state_ph, action_ph, next_state_ph = self._setup_placeholders()

        # operation for next state predictions
        next_state_pred = self._dynamics_func(state_ph, action_ph, reuse=False)

        # get the loss and optimizer operations by feeding in the state and
        # action placeholders along with the next state prediction operation
        loss, optimizer = self._setup_training(state_ph,
                                        next_state_ph,
                                        next_state_pred)

        ### PROBLEM 2
        ### YOUR CODE HERE

        # get the best action, ce cost and sigma, actions at last ce iter
        # note: only the best action is needed, others are for debugging
        best_action, self.cost2, self.sigma, self.actions = self._setup_action_selection(state_ph)

        # initialize all global variables
        sess.run(tf.global_variables_initializer())

        # Uncomment next line to save graph structure to disk
        #self.writer = tf.summary.FileWriter('./graphs/ce/', tf.get_default_graph())

        return sess, state_ph, action_ph, next_state_ph, \
                next_state_pred, loss, optimizer, best_action

    def train_step(self, states, actions, next_states):
        """
        Performs one step of gradient descent

        returns:
            loss: the loss from performing gradient descent
        """
        ### PROBLEM 1
        ### YOUR CODE HERE

        # run the optimizer and loss op to train the dynamics using provided
        # state, action and next state tuples
        _, loss = self._sess.run([self._optimizer, self._loss], feed_dict={self._state_ph:states,
                                                    self._action_ph:actions,
                                                    self._next_state_ph:next_states})

        return loss

    def predict(self, state, action):
        """
        Predicts the next state given the current state and action

        returns:
            next_state_pred: predicted next state

        implementation detils:
            (i) The state and action arguments are 1-dimensional vectors (NO batch dimension)
        """
        assert np.shape(state) == (self._state_dim,)
        assert np.shape(action) == (self._action_dim,)

        ### PROBLEM 1
        ### YOUR CODE HERE

        # get next state pred by feeding in current state and action
        next_state_pred = self._sess.run(self._next_state_pred, feed_dict={
                                                                self._state_ph:[state],
                                                                self._action_ph:[action]})
        # remove batch dim from next state
        next_state_pred = next_state_pred[0]

        assert np.shape(next_state_pred) == (self._state_dim,)
        return next_state_pred

    def get_action(self, state):
        """
        Computes the action that minimizes the cost function given the current state

        returns:
            best_action: the best action
        """
        assert np.shape(state) == (self._state_dim,)

        ### PROBLEM 2
        ### YOUR CODE HERE

        start_time = time.time()
        best_action, cost, sigma, actions = self._sess.run([self._best_action, self.cost2, self.sigma, self.actions], feed_dict={
                                                                self._state_ph:[state]})

        # Uncomment next four lines to get comparisons between first and last ce
        # iter
        #print('#debug initially best cost: {}, worst cost {}'.format(-1 * max(cost[1]),-1 * min(cost[1])))
        #print('#debug finally best cost:{}, worst cost {} '.format(-1 * max(cost[-1]), -1 * min(cost[-1])))
        #print('#debug average cost at start: ', -1 * np.mean(cost[1]))
        #print('#debug average cost at end: ', -1 * np.mean(cost[-1]))

        # sort cost for each ce iter
        cost_sort=np.sort(cost, axis=1)

        # Uncomment next two lines to get the top performance initially and finally
        #print('#debug elites cost initially ', -1* cost_sort[1][-self._elite_samples:])
        #print('#debug elites cost finally: ', -1 * cost_sort[-1][-self._elite_samples:])

        # Print debugging output if cost of best action finally is not less
        # than the cost of best action at first ce iter
        if -1 * cost_sort[1][-1] < -1 * cost_sort[-1][-1]:
            print('ERROR')
            print('Adjust cross entropy hyperparameters, Best performance has not improved after ce iterations')

            for i in range(1, len(cost_sort)):
                print('#debug iter: ', i)
                print('#debug best: {}, worst: {}'.format(-1*max(cost[i]), -1*min(cost[i])))
                print('#debug sigma: ', sigma)

        # Uncomment next two lines to get time to select an action and
        # the action value
        #print('#debug time to select one action: ', time.time()- start_time)
        #print('output action: ', best_action)

        assert np.shape(best_action) == (self._action_dim,)
        return best_action
