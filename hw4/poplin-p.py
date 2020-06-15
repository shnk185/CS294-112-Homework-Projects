import tensorflow as tf
import numpy as np
import tensorflow_probability as tfp
import utils

#np.random.seed(10)
#tf.set_random_seed(10)


class ModelBasedPolicy(object):
    """
    This is a policy class that has it's own dynamics model,
    facilities to train that model provided data,
    predicting best action for provided state by picking the best random
    sequence of actions according to how well it performs in it's model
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

        # get placeholders? TODO: what is this?
        # TODO: Implementation pending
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
        # raise NotImplementedError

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
        # raise NotImplementedError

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
        #raise NotImplementedError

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
        print(state_ph.get_shape())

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
        # note: this is unnecessary but provides clarity to the code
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

            # DEBUG
            #print(random_action_sequences[:, unroll, :].get_shape())
            #print(cur_state.get_shape())
            #print(next_state_pred.get_shape())

            # get operations to get cost for the current state, action and next
            # state for all random sequences of actions, by feeding in the
            # current state, action which is propsed to take in the cureent state,
            # and next state got by rolling forward learnt dynamics model.
            # note: cost here is subtracted, so that later taking it's max
            # gives the best sequence (one with lowest cost)
            # note2: cost is a 1-d array because cost_fn returns a 1-d array
            cost -= self._cost_fn(cur_state,
                                random_action_sequences[:, unroll, :],
                                 next_state_pred)
            #print(cost.get_shape())



            # set current states to be next states predicted by model
            # for each random sequence of actions
            cur_state = next_state_pred

        # taking the max on the cost (1-d array), now gives the best sequence
        min_cost, min_index = tf.nn.top_k(cost, k=1)

        # min_index should just be a scalar now
        min_index = tf.squeeze(min_index)

        # go to the sequence suggested by min_index, and then retrieve only
        # the first action, expected dims: (self._ac_dim, )
        best_action = random_action_sequences[min_index][0]

        return best_action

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
        best_action = self._setup_action_selection(state_ph)

        # initialize all global variables
        sess.run(tf.global_variables_initializer())

        # Uncomment next line to save graph structure to disk
        #self.writer = tf.summary.FileWriter('./graphs/', tf.get_default_graph())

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
        #raise NotImplementedError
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
        #raise NotImplementedError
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
        #raise NotImplementedError
        best_action = self._sess.run(self._best_action, feed_dict={
                                                                self._state_ph:[state]})
        print(best_action)

        assert np.shape(best_action) == (self._action_dim,)
        return best_action

class CrossEntropyPolicy(object):
    """
    This is a policy class that has it's own dynamics model,
    facilities to train that model provided data,
    predicting best action for provided state by picking the best random
    sequence of actions according to how well it performs in it's model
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

        self.first_action = 0
        # cem params
        self.global_timesteps = 0
        self.beta = 0.9
        self.q = 7

        # get placeholders? TODO: what is this?
        # TODO: Implementation pending
        self._sess, self._state_ph, self._action_ph, self._next_state_ph,\
            self._next_state_pred, self._loss, self._optimizer,\
            self._pred_action_ent, self._pred_action_ent_vars, \
            self._get_means, self._get_stds, \
            self._means_ph, self._stds_ph,\
            self._change_params, self._params_applied, self._policy_cost, self._initial_action = self._setup_graph()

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
        # raise NotImplementedError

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
        # raise NotImplementedError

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
        #raise NotImplementedError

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

    '''def _setup_action_selection(self, state_ph):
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
        for random_policy in range(self._num_random_action_selection):
            cur_state = state_ph

            # assign random to policy

            for unroll in range(self._horizon):
                action_selected = self._pred_action_ent

                next_state_pred = self._dynamics_func(cur_state,
                                                    action_selected,
                                                    reuse=True)
                cost -= self._cost_fn(cur_state,
                                    action_selected,
                                     next_state_pred)
                cur_state = next_state_pred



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
        # note: this is unnecessary but provides clarity to the code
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

            # get operations to get cost for the current state, action and next
            # state for all random sequences of actions, by feeding in the
            # current state, action which is propsed to take in the cureent state,
            # and next state got by rolling forward learnt dynamics model.
            # note: cost here is subtracted, so that later taking it's max
            # gives the best sequence (one with lowest cost)
            # note2: cost is a 1-d array because cost_fn returns a 1-d array
            cost -= self._cost_fn(cur_state,
                                random_action_sequences[:, unroll, :],
                                 next_state_pred)

            # set current states to be next states predicted by model
            # for each random sequence of actions
            cur_state = next_state_pred

        # taking the max on the cost (1-d array), now gives the best sequence
        min_cost, min_index = tf.nn.top_k(cost, k=1)

        # min_index should just be a scalar now
        min_index = tf.squeeze(min_index)

        # go to the sequence suggested by min_index, and then retrieve only
        # the first action, expected dims: (self._ac_dim, )
        best_action = random_action_sequences[min_index][0]

        return best_action'''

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

        # get policy that takes in state and gives action, and it's parameters
        pred_action_ent, pred_action_ent_vars = self._setup_policy_random(state_ph, reuse=False) #* self._action_space_high
        pred_action_ent = pred_action_ent * self._action_space_high

        # get means and stds of all parameters of policy
        get_means, get_stds = self._setup_policy_mean_std(pred_action_ent_vars)
        p = get_means.get_shape()
        #print(p)
        means_ph = tf.placeholder(shape=p, dtype=tf.float32)
        stds_ph = tf.placeholder(shape=p, dtype=tf.float32)

        # get an operation that assigns parameters according to means and stds
        change_params, params_applied = self._assign_random_param(pred_action_ent_vars, means_ph, stds_ph)

        # policy cost
        policy_cost, initial_action = self._evaluate_policy(state_ph)

        # get the loss and optimizer operations by feeding in the state and
        # action placeholders along with the next state prediction operation
        loss, optimizer = self._setup_training(state_ph,
                                        next_state_ph,
                                        next_state_pred)

        ### PROBLEM 2
        ### YOUR CODE HERE
        #best_action = self._setup_action_selection(state_ph)

        # initialize all global variables
        sess.run(tf.global_variables_initializer())

        # Uncomment next line to save graph structure to disk
        #self.writer = tf.summary.FileWriter('./graphs/', tf.get_default_graph())

        return sess, state_ph, action_ph, next_state_ph, \
                next_state_pred, loss, optimizer, \
                pred_action_ent, pred_action_ent_vars, \
                get_means, get_stds, \
                means_ph, stds_ph,\
                change_params, params_applied, policy_cost, initial_action

    def train_step(self, states, actions, next_states):
        """
        Performs one step of gradient descent

        returns:
            loss: the loss from performing gradient descent
        """
        ### PROBLEM 1
        ### YOUR CODE HERE
        #raise NotImplementedError
        _, loss = self._sess.run([self._optimizer, self._loss], feed_dict={self._state_ph:states,
                                                    self._action_ph:actions,
                                                    self._next_state_ph:next_states})

        return loss

    def _setup_policy_random(self, states, reuse):
        # create a nn that takes in the state and produces the action,
        # tanh activation is used to keep the output bounded
        # TODO: use scaling here itself
        pred_action_ent = utils.build_mlp(states,
                                    self._action_dim,
                                    'cross_ent_policy',
                                    reuse=reuse,
                                    activation=tf.nn.relu,
                                    output_activation=tf.nn.tanh)

        # get the collection of variables under cross ent scope,
        # to change the value of network parameters when needed
        pred_action_ent_vars = tf.get_collection(tf.GraphKeys.GLOBAL_VARIABLES,
                                                scope='cross_ent_policy')

        return pred_action_ent, pred_action_ent_vars

    def _setup_policy_mean_std(self, pred_action_ent_vars):
        # concatenate all the parameters 1of nn as a 1-d array
        # TODO: maybe sorted can create a bug here
        for var in sorted(pred_action_ent_vars, key=lambda v: v.name):
            means = tf.concat([tf.reshape(x,(-1,)) for x in pred_action_ent_vars], axis=0)

        # get stds of same dims as means
        stds = tf.ones_like(means)

        return means, stds

    def _assign_random_param(self, pred_action_ent_vars, means, stds):
        # a lambda function that gives product of dims of a tensor
        flat_size = lambda p : int(np.prod(p.shape.as_list()))

        # defines a separate normal distribution for all parameters,
        # with provided means and stds
        dist = tfp.distributions.Normal(loc=means, scale=stds)

        # sample from the distribution to get the parameters to apply
        params_applied = tf.squeeze(dist.sample(1))

        #print(params_applied.get_shape())
        #print([flat_size(p) for p in pred_action_ent_vars])

        # split sampled parameters into sizes of variables in nn
        splits = tf.split(tf.squeeze(params_applied), [flat_size(p) for p in pred_action_ent_vars])

        # reshape the splits to be of same shape as the nn
        new_params = [tf.reshape(p_new, p.shape) for p, p_new in zip(pred_action_ent_vars, splits)]

        # operation to assign the random parameters to nn
        assign_op = tf.group([tf.assign(p, p_new) for p, p_new in zip(pred_action_ent_vars, new_params)])

        return assign_op , params_applied

    def _evaluate_policy(self, states):
        # convert (?, state_dim) to (1, state_dim)
        states = tf.matmul(tf.ones([1,1]), states)

        # set cur state to state
        cur_state = states

        # a 1-d zeros vector to hold the cost of policy
        policy_cost = tf.zeros(shape=(1,), dtype=tf.float32)

        self.t = tf.get_variable('y', shape=(1,), dtype=tf.float32,initializer=tf.zeros_initializer())

        # repeat horizon times
        for unroll in range(self._horizon):
            # select action by feeding in the current state to the policy
            action_selected, _ = self._setup_policy_random(cur_state, reuse=True)

            # save the first action
            if unroll == 0:
                initial_action = tf.squeeze(action_selected)

            # get next state by feeding in the current state and action
            next_state_pred = self._dynamics_func(cur_state,
                                                action_selected,
                                                reuse=True)
            #print(action_selected.get_shape())
            #print(cur_state.get_shape())
            #print(next_state_pred.get_shape())

            # get cost of state, action, next state tuple
            t = self._cost_fn(cur_state, action_selected, next_state_pred)

            #print(t.get_shape())
            #exit()
            self.t = tf.concat([self.t, t], axis=0)

            policy_cost += t

            # set current state to next state
            cur_state = next_state_pred

        # convert cost to a scalar
        policy_cost = tf.squeeze(policy_cost)

        return policy_cost, initial_action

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
        #raise NotImplementedError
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

        # if get_action is run for the first time, get the means and std's from
        # already initialized nn
        if self.first_action == 0:
            self.means, self.stds = self._sess.run([self._get_means, self._get_stds],
                                                    feed_dict={self._state_ph:[state]})
            #self.means = np.zeros_like(self.means)
            self.stds = np.random.uniform(low=-0.1,high=0.1, size=np.shape(self.stds))
            #self.stds = np.ones_like(self.means)
            ##print('#debug: first action!')
            #print(self.means)
            #print(self.stds)
            self.first_action = 1

        #print('#debug means: ', self.means)
        #print('#debug stds: ', self.stds)

        # hold costs, first actions, parameters of randomly initialized policy nn
        all_costs = []
        all_actions = []
        all_params = []

        #for trials in range(self._num_init_random_rollouts):
        for trials in range(70):
            # change the weights of nn using supplied mean and std
            _, params = self._sess.run([self._change_params, self._params_applied],
                                        feed_dict={self._means_ph:self.means,
                                                    self._stds_ph:self.stds})

            # append parameters, to retrieve the best form later
            all_params.append(params)

            #print('#debug params: ', params)

            '''if trials == 3:
                print('#debug all params: ', all_params)
                exit()'''



            cost, action, t = self._sess.run([self._policy_cost, self._initial_action, self.t], feed_dict={self._state_ph:[state]})

            #print('#debug cost: ', cost)
            #print('#debug t:', t)
            #print('#debug cost_calculated: ', np.sum(t))

            # append cost and first action of randomly initialized nn
            all_costs.append(cost)
            all_actions.append(action)
        self.global_timesteps+=1

        #print(all_costs)
        #print('#debug all actions: ', all_actions)

        # get top 20 inidices (lowest cost)
        best_sequence_index = np.argsort(all_costs)[:15]
        cost_sort = np.sort(all_costs)
        #print('#debug all_costs: ', cost_sort)
        #print('#debug best action: ', all_costs[best_sequence_index[0]])
        #print('#debug worst action: ', cost_sort[-1])
        #print('all params: ', all_params)
        #print(best_sequence_index)

        # get the best action (one with lowest cost trajectory)
        best_action = all_actions[best_sequence_index[0]]
        #print('#debug best_action: ', best_action)

        #print(best_action)
        ##print(np.asarray(all_params)[best_sequence_index])
        self.beta = self.beta - self.beta * (1-(1/self.global_timesteps)) ** self.q
        # save the mean and std of the nn, by taking mean and std of the
        # top p% parameters
        self.means = 0.3 * self.means + 0.7 * np.mean(np.asarray(all_params)[best_sequence_index], axis=0)
        self.stds = (1 - self.beta)* self.stds + self.beta * np.std(np.asarray(all_params)[best_sequence_index], axis=0)
        #print('#debug avg std: ', sum(self.stds)/len(self.stds))

        assert np.shape(best_action) == (self._action_dim,)
        return best_action
