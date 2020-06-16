import numpy as np
import tensorflow as tf

from logger import logger


############
### Data ###
############

class Dataset(object):

    def __init__(self):
        # create empty lists for state, action, next_state, reward and done
        self._states = []
        self._actions = []
        self._next_states = []
        self._rewards = []
        self._dones = []

    @property
    def is_empty(self):
        return len(self) == 0

    def __len__(self):
        return len(self._states)

    ##################
    ### Statistics ###
    ##################

    @property
    def state_mean(self):
        """ Stores mean as [mean_dim1, mean_dim2 ... mean_dimn] """
        return np.mean(self._states, axis=0)

    @property
    def state_std(self):
        """ Stores std as [std_dim1, std_dim2 ... std_dimn] """
        return np.std(self._states, axis=0)

    @property
    def action_mean(self):
        """ Stores mean as [mean_dim1, mean_dim2 ... mean_dimn] """
        return np.mean(self._actions, axis=0)

    @property
    def action_std(self):
        """ Stores std as [std_dim1, std_dim2 ... std_dimn] """
        return np.std(self._actions, axis=0)

    @property
    def delta_state_mean(self):
        """
        Stores mean as [mean_dim1, mean_dim2 ... mean_dimn]
        where each element is difference between next_state and state
        """
        return np.mean(np.array(self._next_states) - np.array(self._states), axis=0)

    @property
    def delta_state_std(self):
        """
        Stores std as [std_dim1, std_dim2 ... std_dimn]
        where each element is difference between next_state and state
        """
        return np.std(np.array(self._next_states) - np.array(self._states), axis=0)

    ###################
    ### Adding data ###
    ###################

    def add(self, state, action, next_state, reward, done):
        """
        Add (s, a, r, s') to this dataset
        """
        # only check if dataset is non empty
        if not self.is_empty:
            # ensure the state, action, next_state are of the same dimension

            # convert state, actions and next_states to 1-d and then check
            # if they have same dimensions as last thing added
            # TODO: is this an unnecessary check?
            assert len(self._states[-1]) == len(np.ravel(state))
            assert len(self._actions[-1]) == len(np.ravel(action))
            assert len(self._next_states[-1]) == len(np.ravel(next_state))

        # convert state, action and next state to 1-d and append this
        # 1-d list to dataset as an element to dataset (because these can be
        # multi-dimensional, ie [[state_1], [state_2], ..])
        self._states.append(np.ravel(state))
        self._actions.append(np.ravel(action))
        self._next_states.append(np.ravel(next_state))

        # append reward and done status to dataset
        self._rewards.append(reward)
        self._dones.append(done)

    def append(self, other_dataset):
        """
        Append other_dataset to this dataset
        """
        if not self.is_empty and not other_dataset.is_empty:
            # ensure the state, action, next_state are of the same dimension
            assert len(self._states[-1]) == len(other_dataset._states[-1])
            assert len(self._actions[-1]) == len(other_dataset._actions[-1])
            assert len(self._next_states[-1]) == len(other_dataset._next_states[-1])

        self._states += other_dataset._states
        self._actions += other_dataset._actions
        self._next_states += other_dataset._next_states
        self._rewards += other_dataset._rewards
        self._dones += other_dataset._dones

    ############################
    ### Iterate through data ###
    ############################

    def rollout_iterator(self):
        """
        Iterate through all the rollouts in the dataset sequentially
        """
        # get index corresponding to start of every rollout except the first one
        # this happens by first getting index of state in which taking action
        # led to termination, then incremented by one
        end_indices = np.nonzero(self._dones)[0] + 1

        # convert states, actions, next_states, rewards and done status buffers
        # in dataset to numpy arrays
        states = np.asarray(self._states)
        actions = np.asarray(self._actions)
        next_states = np.asarray(self._next_states)
        rewards = np.asarray(self._rewards)
        dones = np.asarray(self._dones)

        # set start index as zero
        start_idx = 0
        for end_idx in end_indices:
            # get indices corresponding to a rollout
            indices = np.arange(start_idx, end_idx)

            # return states, actions, next_states, rewards, and done status
            # corresponding to a single rollout in dataset
            yield states[indices], actions[indices], next_states[indices], rewards[indices], dones[indices]

            # set start index to next rollout's start index
            start_idx = end_idx

    def random_iterator(self, batch_size):
        """
        Iterate once through all (s, a, r, s') in batches in a random order
        """
        # get all indices that are not the last state in their respective
        # trajectories ([0] is used as np.nonzero by default gets nonzero
        # indices for all dimensions, but done is a 1-d array)
        all_indices = np.nonzero(np.logical_not(self._dones))[0]

        # shuffle indices
        np.random.shuffle(all_indices)

        # convert states, actions, next_states, rewards and done status stored
        # in dataset to numpy arrays
        states = np.asarray(self._states)
        actions = np.asarray(self._actions)
        next_states = np.asarray(self._next_states)
        rewards = np.asarray(self._rewards)
        dones = np.asarray(self._dones)

        # iterate from zero till len(all_indices)-1
        i = 0
        while i < len(all_indices):
            # slice inidices from i to i+batch size
            indices = all_indices[i:i+batch_size]

            # return this 'batch'
            yield states[indices], actions[indices], next_states[indices], rewards[indices], dones[indices]

            # increment i by batch size
            i += batch_size

    ###############
    ### Logging ###
    ###############

    def log(self):
        """
        Logs performance of policies using the dataset that they produce,
        which s, a, s', r, d saved in this object's buffer
        """
        # this is end index of the slice, but start index of all trajectories
        # except the first
        end_idxs = np.nonzero(self._dones)[0] + 1

        # list to hold sum return for the trajectory
        # note: the 'sum' is stored, no discounting here
        returns = []

        start_idx = 0
        for end_idx in end_idxs:
            # get all rewards received in a trajectory
            rewards = self._rewards[start_idx:end_idx]


            # append sum of rewards to returns array
            returns.append(np.sum(rewards))

            start_idx = end_idx

        print('#debug returns: ', returns)
        
        # record to file
        logger.record_tabular('ReturnAvg', np.mean(returns))
        logger.record_tabular('ReturnStd', np.std(returns))
        logger.record_tabular('ReturnMin', np.min(returns))
        logger.record_tabular('ReturnMax', np.max(returns))

##################
### Tensorflow ###
##################

def build_mlp(input_layer,
              output_dim,
              scope,
              n_layers=1,
              hidden_dim=500,
              activation=tf.nn.relu,
              output_activation=None,
              reuse=False):
    layer = input_layer

    # fix compatibility with tf 1.13x
    reuse = tf.AUTO_REUSE if reuse == True else None

    with tf.variable_scope(scope, reuse=reuse):
        # add n_layers number of hidden layers with provided activation
        for _ in range(n_layers):
            layer = tf.layers.dense(layer, hidden_dim, activation=activation)
        # add the output layer to the nn
        layer = tf.layers.dense(layer, output_dim, activation=output_activation)

    return layer

def normalize(x, mean, std, eps=1e-8):
    """
    normalize an array by subtracting mean and dividing by standard deviation,
    in context of this program, it is used to return 'operations'.
    """
    return (x - mean) / (std + eps)

def unnormalize(x, mean, std):
    """
    unnormalize an array miltiplying std and adding mean,
    in context of this program, it is used to return 'operations'.
    """
    return x * std + mean

################
### Policies ###
################

class RandomPolicy(object):

    def __init__(self, env):
        """
        env: gym environment to use
        """
        # retrieve highest and lowest possible values for action space
        self._action_space_low = env.action_space.low
        self._action_space_high = env.action_space.high

    def get_action(self, state):
        # returns a random no between highest and lowest values for action space
        return np.random.uniform(self._action_space_low, self._action_space_high)
