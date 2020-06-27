import numpy as np
import tensorflow as tf
from tensorflow.keras import layers
from tensorflow_probability import distributions
from tensorflow.python import keras
from tensorflow.python.keras.engine.network import Network


class QFunction(Network):
    """
    Contains graph components related to calculation of q values
    Used to get instances of q functions
    """
    def __init__(self, hidden_layer_sizes, **kwargs):
        """
        Initializes parent class, feeding in the name and saves hidden sizes
        """
        # init keras network class with supplied keyword args
        # TODO: what is this Network class?
        # is the name fed in here?
        super(QFunction, self).__init__(**kwargs)

        # save hidden layer sizes
        self._hidden_layer_sizes = hidden_layer_sizes

    def build(self, input_shape):
        """
        Creates a nn that takes in the observation and action and returns
        q value of this pair
        """
        # define inputs to model
        inputs = [
            layers.Input(batch_shape=input_shape[0], name='observations'),
            layers.Input(batch_shape=input_shape[1], name='actions')
        ]

        # concatenate states and actions
        x = layers.Concatenate(axis=1)(inputs)

        # add hidden layers to inputs
        for hidden_units in self._hidden_layer_sizes:
            x = layers.Dense(hidden_units, activation='relu')(x)
        # add output layer
        q_values = layers.Dense(1, activation=None)(x)


        self._init_graph_network(inputs, q_values)
        super(QFunction, self).build(input_shape)


class ValueFunction(Network):
    """
    Contains graph components related to calculation of state values
    Used to get instances of state value functions
    """
    def __init__(self, hidden_layer_sizes, **kwargs):
        """
        Initializes parent class, feeding in the name and saves hidden sizes
        """
        # init keras network class
        super(ValueFunction, self).__init__(**kwargs)

        # save hidden layer sizes
        self._hidden_layer_sizes = hidden_layer_sizes

    def build(self, input_shape):
        """
        Creates a nn with observation as input and state value as output
        """
        # define input to nn
        inputs = layers.Input(batch_shape=input_shape, name='observations')

        # add hidden layers and output dense layer
        x = inputs
        for hidden_units in self._hidden_layer_sizes:
            x = layers.Dense(hidden_units, activation='relu')(x)
        values = layers.Dense(1, activation=None)(x)

        self._init_graph_network(inputs, values)
        super(ValueFunction, self).build(input_shape)

class GaussianPolicy(Network):
    """
    Defines a policy using a nn to output the mean and std of actions given
    the state, and then sample from a gaussian having these parameters
    """
    def __init__(self, action_dim, hidden_layer_sizes, reparameterize, **kwargs):
        """
        Initialize parent class with name, save action dim, hidden layer sizes
        and whther to reparameterize of use reinforce
        """
        # init keras network class
        super(GaussianPolicy, self).__init__(**kwargs)

        # save action dim, hidden layer sizes and reparameterize bool
        self._action_dim = action_dim
        self._hidden_layer_sizes = hidden_layer_sizes
        self._reparameterize = reparameterize

        # TODO: what is this?
        self._f = None

    def build(self, input_shape):
        """
        Creates a nn that takes in obs and returns mean and log std for
        every dimension of action. Then samples an action from gaussian
        having these parameters, and applies squash correction to sampled
        actions
        """
        inputs = layers.Input(batch_shape=input_shape, name='observations')

        # add hidden layers and output layer
        x = inputs
        for hidden_units in self._hidden_layer_sizes:
            x = layers.Dense(hidden_units, activation='relu')(x)

        mean_and_log_std = layers.Dense(self._action_dim * 2, activation=None)(x)

        def create_distribution_layer(mean_and_log_std):
            # get mean and log std by spliiting columns equally
            #print(mean_and_log_std.get_shape())
            mean, log_std = tf.split(mean_and_log_std, num_or_size_splits=2,
                                    axis=1)

            log_std = tf.clip_by_value(log_std, -20., 2.)

            # Create a multivariate dist
            distribution = distributions.MultivariateNormalDiag(loc=mean,
                                                    scale_diag=tf.exp(log_std))

            # sample raw actions from the dist
            raw_actions = distribution.sample()

            if not self._reparameterize:
                ### Problem 1.3.A
                ### YOUR CODE HERE
                # raise NotImplementedError
                #TODO: why is this?
                raw_action = tf.stop_gradient(raw_actions)

            # find logprobs from dist, and apply squash correction
            log_probs = distribution.log_prob(raw_actions)
            log_probs -= self._squash_correction(raw_actions)

            print('#debug logprob shape: ', log_probs.get_shape())
            #exit()

            actions = tf.nn.tanh(raw_actions)

            print('#debug actions shape: ', actions.get_shape())
            #exit()
            combined_action_log_prob = tf.concat([actions, tf.transpose([log_probs])], axis=1)
            ### Problem 2.A
            ### YOUR CODE HERE
            #raise NotImplementedError
            return combined_action_log_prob


        combined_action_log_prob = layers.Lambda(create_distribution_layer)(
            mean_and_log_std)
        #print(combined_action_log_prob.get_shape())

        self._init_graph_network(inputs=inputs, outputs=combined_action_log_prob)

        super(GaussianPolicy, self).build(input_shape)

    def _squash_correction(self, raw_actions):
        """ Applies squash correction to sampled actions """
        ### Problem 2.B
        ### YOUR CODE HERE
        #raise NotImplementedError
        return tf.math.reduce_sum(tf.math.log(1-tf.math.square(tf.nn.tanh(
                                                        raw_actions)) + 1e-8))

    def eval(self, observation):
        """
        Retrieves action given the state
        """
        # assert that policy built and only one observation is given
        # TODO: is built an attribute of keras network class?
        assert self.built and observation.ndim == 1

        if self._f is None:
            self._f = keras.backend.function(self.inputs, [self.outputs])

        action, = self._f([observation[None]])
        '''print(type(action))
        print(action[0][0][:-1])
        print(action)
        print(np.squeeze(action)[:-1])'''

        return np.squeeze(action)[:-1]
