import tensorflow as tf
import time

class SAC:
    """Soft Actor-Critic (SAC)
    Original code from Tuomas Haarnoja, Soroush Nasiriany, and Aurick Zhou for CS294-112 Fall 2018

    References
    ----------
    [1] Tuomas Haarnoja, Aurick Zhou, Pieter Abbeel, and Sergey Levine, "Soft
        Actor-Critic: Off-Policy Maximum Entropy Deep Reinforcement Learning
        with a Stochastic Actor," ICML 2018.
    """

    def __init__(self,
                 alpha=1.0,
                 batch_size=256,
                 discount=0.99,
                 epoch_length=1000,
                 learning_rate=3e-3,
                 reparameterize=False,
                 tau=0.01,
                 **kwargs):
        """
        Args:
        """
        # save temperature, batch size, discount, epoch length, lr,
        # reparameterize bool, tau
        self._alpha = alpha
        self._batch_size = batch_size
        self._discount = discount
        self._epoch_length = epoch_length
        self._learning_rate = learning_rate
        self._reparameterize = reparameterize
        self._tau = tau

        # create empty list for training ops of all nns
        self._training_ops = []

        # print whether using reinforce estimator or reparameterize
        if self._reparameterize:
            print('#debug reparameterize mode!')
        else:
            print('#debug reinforce mode!')

    def build(self, env, policy, q_function, q_function2, value_function,
              target_value_function):
        """
        Creates placeholder for inputs in graph, defines policy, q fn and value
        fn losses using these placeholders and their train ops, defines op for
        polyak style update of target value function using source and
        initializes all global variables in graph
        """

        # create placeholders by feeding in the environment object
        self._create_placeholders(env)

        # get policy loss operation by feeding in policy object, both q function
        # objects and value function object
        policy_loss = self._policy_loss_for(policy, q_function, q_function2,
                                            value_function)

        # get value function loss operation by feeding in policy object, both q
        # function objects and value function object
        value_function_loss = self._value_function_loss_for(policy, q_function,
                                                            q_function2,
                                                            value_function)

        # get q function loss operation by feeding in q function object and
        # target value function object
        q_function_loss = self._q_function_loss_for(q_function,
                                                    target_value_function)

        # if q function 2 is required, get loss corresponding to it by
        # feeding in q function 2 object and target value function object
        if q_function2 is not None:
            q_function2_loss = self._q_function_loss_for(q_function2,
                                                        target_value_function)

        # get adam optimizer with specified learning rate
        # TODO: why a single optimizer
        optimizer = tf.train.AdamOptimizer(self._learning_rate,
                                            name='optimizer')

        # TODO: object.trainable_variables seems like a keras feature?
        # get op to apply gradient of policy loss to trainable variables in
        # policy object
        policy_training_op = optimizer.minimize(loss=policy_loss,
                                            var_list=policy.trainable_variables)

        # get op to apply gradient of value function loss to trainable variables
        # in value function object
        value_training_op = optimizer.minimize(loss=value_function_loss,
                                    var_list=value_function.trainable_variables)

        # get op to apply gradient of q function loss to trainable variables in
        # q function object
        q_function_training_op = optimizer.minimize(loss=q_function_loss,
                                        var_list=q_function.trainable_variables)

        # if q function 2 is required, get op to apply gradient of q function 2
        # loss to trainable variables in q function 2 object
        if q_function2 is not None:
            q_function2_training_op = optimizer.minimize(loss=q_function2_loss,
                                        var_list=q_function2.trainable_variables)

        # add policy, value fn and q fn training ops to training ops list
        self._training_ops = [
            policy_training_op, value_training_op, q_function_training_op
        ]
        # add q fn 2 training op if q fn 2 required
        if q_function2 is not None:
            self._training_ops += [q_function2_training_op]

        # get op to update target value function with current value function
        # using polyak style updates
        self._target_update_ops = self._create_target_update(
                                                    source=value_function,
                                                    target=target_value_function)

        # run tensorflow global variables initializer
        # get_default_session works as this method was called after with
        # tf.Session()
        tf.get_default_session().run(tf.global_variables_initializer())

    def _create_placeholders(self, env):
        """ Creates placeholders for inputs in graph """
        # get the observation and action space dims from environment object
        observation_dim = env.observation_space.shape[0]
        action_dim = env.action_space.shape[0]

        # create the obs and next obs placeholders of dims [bs, obs_dim]
        self._observations_ph = tf.placeholder(tf.float32,
                                                shape=(None, observation_dim),
                                                name='observation',)
        self._next_observations_ph = tf.placeholder(tf.float32,
                                                    shape=(None, observation_dim),
                                                    name='next_observation',)

        # create action placeholder of dims [bs, ac_dim]
        self._actions_ph = tf.placeholder(tf.float32, shape=(None, action_dim),
                                            name='actions',)

        # create a placeholder for rewards of dims [bs, ]
        self._rewards_ph = tf.placeholder(tf.float32, shape=(None, ),
                                            name='rewards',)

        # create a placeholder for terminal status of dims [bs, ]
        self._terminals_ph = tf.placeholder(tf.float32, shape=(None, ),
                                            name='terminals',)

    def _separate_action_logprob(self, combined_action_log_prob):
        """
        Separates the last column from a 2d input
        """
        return tf.split(combined_action_log_prob, num_or_size_splits=[-1,1],
                                                                    axis=1)

    def _policy_loss_for(self, policy, q_function, q_function2, value_function):
        """ Implement policy loss of both kind, reparameterize and reinforce """
        # Implement REINFORCE loss here
        if not self._reparameterize:
            ### Problem 1.3.A
            ### YOUR CODE HERE

            # get actions and their logprobability for current batch of states
            # that was sampled from pool

            # note: they arrive concatenated as [bs, ac_dim+ac_logprob]
            # and are separated using _separate_action_logprob
            actions, logprob = self._separate_action_logprob(policy(
                                self._observations_ph))
            #actions, logprob = policy(self._observations_ph)
            #logprob = tf.transpose([logprob])

            # get q values of current batch states and actions picked by policy
            q_values = q_function([self._observations_ph, actions])

            # state values are used as baseline
            baseline =  value_function(self._observations_ph)

            # for single q function, q value in target is just value of this
            if q_function2 is None:
                # target is alpha * logprob - qvalue + baseline, apply stop grad
                targets = tf.stop_gradient((self._alpha * logprob) - q_values +\
                                                                        baseline)
            # for double q function, q value in target is min of both
            else:
                # get q values from second nn
                q_values2 = q_function2([self._observations_ph, actions])

                # get minimum q values across columns, reshape this row vector
                # back to column vector
                q_value_corr = tf.reduce_min(tf.concat([q_values, q_values2],
                                                        axis=1), axis=1)
                q_value_corr = tf.reshape(q_value_corr, shape=[-1,1])

                # target is alpha * logprob - qvalue_corr + baseline
                targets = tf.stop_gradient((self._alpha * logprob) -\
                                            q_value_corr + baseline)

            # loss is mean of elementwise product of logprob and targets
            return tf.reduce_mean(logprob * targets)
        # Implement reparameterize loss here
        else:
            ### Problem 1.3.B
            ### YOUR CODE HERE
            # get actions and their logprobability for current batch of states
            # that was sampled from pool
            #actions, logprob = policy(self._observations_ph)
            #logprob = tf.transpose([logprob])

            actions, logprob = self._separate_action_logprob(policy(
                                                       self._observations_ph))
            #logprob = tf.transpose([logprob])
            #actions, logprob = policy(self._observations_ph)

            # get q values of current batch states and actions picked by policy
            q_values = q_function([self._observations_ph, actions])

            # if single q, loss is alpha * logprob - q values
            if q_function2 is None:
                return tf.reduce_mean(self._alpha * logprob - q_values)

            # if double q loss is alpha * logprob - min q
            else:
                # get q values from second nn
                q_values2 = q_function2([self._observations_ph, actions])

                # get minimum q values across columns, reshape this row vector
                # back to column vector
                q_value_corr = tf.reduce_min(tf.concat([q_values, q_values2],
                                                        axis=1), axis=1)
                q_value_corr = tf.reshape(q_value_corr, shape=[-1,1])

                return tf.reduce_mean(self._alpha * logprob - q_value_corr)

    def _value_function_loss_for(self, policy, q_function, q_function2, value_function):
        """ Implements value fn loss """
        # Implement value function loss here
        ### Problem 1.2.A
        ### YOUR CODE HERE

        # get estimated state values of states sampled from buffer
        state_values = value_function(self._observations_ph)

        # get action suggested by policy to take on sampled states, and their
        # logprobabilities
        #actions, logprob = policy(self._observations_ph)

        actions, logprob = self._separate_action_logprob(policy(
                                                       self._observations_ph))
        #logprob = tf.transpose([logprob])

        # get q value of sampled state form buffer and action selected
        q_values = q_function([self._observations_ph, actions])

        # if single q, target is q_value - alpha * logprob
        if q_function2 is None:
            targets = q_values - (self._alpha * logprob)

        # if double q, q value is min of two q networks
        else:
            # get q values from second nn
            q_values2 = q_function2([self._observations_ph, actions])

            # get minimum q values across columns, reshape this row vector
            # back to column vector
            q_value_corr = tf.reduce_min(tf.concat([q_values, q_values2],
                                                    axis=1), axis=1)
            q_value_corr = tf.reshape(q_value_corr, shape=[-1,1])

            # target is min q - alpha * logprob
            targets = q_value_corr - (self._alpha * logprob)

        # loss is mse of state predictions and target values
        return tf.losses.mean_squared_error(state_values, targets)

    def _q_function_loss_for(self, q_function, target_value_function):
        """ Implements q fn loss """
        # Implement q value function loss here
        ### Problem 1.1.A
        ### YOUR CODE HERE

        # predict q values for states and actions sampled from buffer
        q_values = q_function([self._observations_ph, self._actions_ph])

        # predict value of next states sampled from buffer
        state_values = target_value_function(self._next_observations_ph)

        # target is (discount * next state value * terminal status) + reward
        targets = self._discount * state_values *\
                        (1 - tf.transpose([self._terminals_ph])) +\
                        tf.transpose([self._rewards_ph])

        # loss is mse of q value predictions and target values
        return tf.losses.mean_squared_error(q_values, targets)
        

    def _create_target_update(self, source, target):
        """
        Creates tensorflow operations for updating target value function
        using polyak style assign ops
        """
        # returns list of polyak style assign ops to update target using source
        return [
            tf.assign(target, (1 - self._tau) * target + self._tau * source)
            for target, source in zip(target.trainable_variables, source.
                                      trainable_variables)
        ]

    def train(self, sampler, n_epochs=1000):
        """Return a generator that performs RL training.

        Args:
            env (`rllab.Env`): Environment used for training
            policy (`Policy`): Policy used for training
            initial_exploration_policy ('Policy'): Policy used for exploration
                If None, then all exploration is done using policy
            pool (`PoolBase`): Sample pool to add samples to
        """
        # save start time of training
        self._start = time.time()

        # run n_epochs times
        for epoch in range(n_epochs):
            # run _epoch_length times
            for t in range(self._epoch_length):
                # sample a single step using policy specified in sampler object,
                # and also save the step in pool
                sampler.sample()

                # get a dict of format field_name: [bs, data_point] for each
                # field in pool, where data points are sampled randomly from
                # current data in pool
                batch = sampler.random_batch(self._batch_size)

                # create a feed_dict using data sampled from pool
                feed_dict = {
                    self._observations_ph: batch['observations'],
                    self._actions_ph: batch['actions'],
                    self._next_observations_ph: batch['next_observations'],
                    self._rewards_ph: batch['rewards'],
                    self._terminals_ph: batch['terminals'],
                }

                # run training ops feeding in the sampled obs, ac, next obs,
                # rewards and terminal status
                tf.get_default_session().run(self._training_ops, feed_dict)

                # run polyak style update to copy current value function params
                # to target value function params
                tf.get_default_session().run(self._target_update_ops)

            # after sampling, adding to pool and training
            # epoch_length number of steps, return epoch number
            yield epoch

    def get_statistics(self):
        statistics = {
            'Time': time.time() - self._start,
            'TimestepsThisBatch': self._epoch_length,
        }

        return statistics
