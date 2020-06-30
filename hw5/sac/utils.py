import numpy as np
import os
import tensorflow as tf


class Logger:
    def __init__(self, log_dir):
        self._summary_writer = tf.summary.FileWriter(
            os.path.expanduser(log_dir))

        self._rows = []

    def log_value(self, tag, value, step):
        summary = tf.Summary()
        summary.value.add(tag=tag, simple_value=value)
        self._summary_writer.add_summary(summary, step)

        self._rows.append("{tag:.<25} {value}".format(tag=tag, value=value))

    def log_values(self, dictionary, step):
        for tag, value in dictionary.items():
            self.log_value(tag, value, step)

    def flush(self):
        self._summary_writer.flush()
        print(format("", "_<25"))
        print("\n".join(self._rows))

        self._rows = []


class ReplayPool:
    """
    Stores multiple fields in buffer, where fields are flexible in name,
    datatype and dimension. Ability to add samples, sample random batches
    from pool and return stats
    """
    def __init__(self, max_size, fields):
        """
        Set max size, field dict and field names, add field buffers,
        and set initial pointer location and size

        Args:
        max_size: maximum number of samples to store in pool
        fields: dict having shape and dtype of obs, next_obs, ac, rew, terminal
        """
        # save max size of pool as attribute
        max_size = int(max_size)
        self._max_size = max_size

        # create an empty dict of fields and empty list for field names
        self.fields = {}
        self.field_names = []

        # feed in the fields dict to add_fields function, after this, above 2
        # variables get populated and object has array buffers for all fields
        self.add_fields(fields)

        # set overwrite location and size to zero
        self._pointer = 0
        self._size = 0

    @property
    def size(self):
        return self._size

    def add_fields(self, fields):
        """
        Saves raw field dict, field names and creates numpy arrays for things
        specified in fields having specified shapes that are saved as attributes

        Args:
        fields: dict containing shape and dtype of everything to store in pool
        """
        # add all key value pairs in fields to self.fields dict
        self.fields.update(fields)

        # set field names to all keys in fields dict
        self.field_names += list(fields.keys())

        # iterate over each thing to store in pool specified in fields dict
        for field_name, field_attrs in fields.items():

            # get shape of buffer as [max_size, *unrolled shape of field]
            field_shape = [self._max_size] + list(field_attrs['shape'])

            # if initializer is specified use it else use np.zeros
            initializer = field_attrs.get('initializer', np.zeros)

            # do self.field_name = initializer(field_shape)
            # note: for example, self.observations = np.zeros(obs_shape)
            setattr(self, field_name, initializer(field_shape))

    def _advance(self, count=1):
        """ Advances pointer and buffer size according to number of samples """
        # increment overwite location by number of samples and modulo it
        # so that overwrite index not exceed max size
        self._pointer = (self._pointer + count) % self._max_size

        # set size to min of max size and current size + samples added, so
        # that size never exceeds max size
        self._size = min(self._size + count, self._max_size)

    def add_sample(self, **kwargs):
        """ Driver function for add_samples when a single sample is added """
        # adds a single sample
        self.add_samples(1, **kwargs)

    def add_samples(self, num_samples=1, **kwargs):
        """
        Adds data supplied as a dict in keyword args to pool, and advances
        pointer location and buffer size using _advance
        """
        # iterate over all fields stored in pool
        for field_name in self.field_names:
            # get indexes to store the data in, by generating a sequence
            # of indices from current overwrite location to overwrite location
            # + number of samples to save, modulo by max size so that start
            # writing from beginning if exceed size
            idx = np.arange(self._pointer,
                            self._pointer + num_samples) % self._max_size

            # set the values at the indices computed to ones supplied
            # in keyword args for current field name
            # eg: self.field_name[idxs] = field_data
            getattr(self, field_name)[idx] = kwargs.pop(field_name)

        # update overwrite location and pool size according to number of samples
        # added
        self._advance(num_samples)

    def random_indices(self, batch_size):
        """ Returns random indices between zero and size of buffer """
        # return empty list if current size of pool is zero
        if self._size == 0: return []
        # else return batch size number of random integers between zero and
        # current pool size
        return np.random.randint(0, self._size, batch_size)

    def random_batch(self, batch_size, field_name_filter=None):
        """
        Generates a random batch of samples from buffer

        Args:
        batch_size: size of batch to generate
        field_name_filter: bool dict to mask fields
        """
        # get batch number of random indices
        random_indices = self.random_indices(batch_size)
        # return a dict containing sampled data for random indices as a dict
        return self.batch_by_indices(random_indices, field_name_filter)

    def batch_by_indices(self, indices, field_name_filter=None):
        """
        Given indices, retrieves data from buffer in form of  a dict
        of form field_name: [no_of_indices, data_point]

        Args:
        indices: indices to retrieve
        fielf_name_filter: bool dict to mask fields (set to false to not get)
        """
        # get list of field names with which pool was initialized
        field_names = self.field_names

        # if field name filter is supplied
        if field_name_filter is not None:
            field_names = [
                # this will keep only field names that have True in filter
                field_name for field_name in field_names
                if field_name_filter(field_name)
            ]

        # return a dict of field_name: [bs, data_point]
        return {
            field_name: getattr(self, field_name)[indices]
            for field_name in field_names
        }

    def get_statistics(self):
        """ Returns pool size as a dict """
        return {
            'PoolSize': self._size,
        }


class SimpleReplayPool(ReplayPool):
    """
    Utilizes ReplayPool as parent to create a pool that is customized to
    the gym environment training is being done for
    """
    def __init__(self, observation_shape, action_shape, *args, **kwargs):
        """
        Creates a fields dict which contains datatype and shape for each
        field to be stored in buffer, then uses it to init parent class

        Args:
        observation_shape: observation dims
        action_shape: ac dims
        """
        # save observation and action shape as attributes
        self._observation_shape = observation_shape
        self._action_shape = action_shape

        # this dict specifies shape and datatype of things to store in pool
        fields = {
            # dict containing shape and datatype of obs
            'observations': {
                'shape': self._observation_shape,
                'dtype': 'float32'
            },
            # It's a bit memory inefficient to save the observations twice,
            # but it makes the code *much* easier since you no longer have
            # to worry about termination conditions.

            # dict containing shape and datatype of next_obs
            'next_observations': {
                'shape': self._observation_shape,
                'dtype': 'float32'
            },

            # dict containing shape and datatype of actions
            'actions': {
                'shape': self._action_shape,
                'dtype': 'float32'
            },

            # dict containing empty shape (rewards are scalars) and datatype
            'rewards': {
                'shape': [],
                'dtype': 'float32'
            },
            # self.terminals[i] = a terminal was received at time i
            # dict containing empty shape (terminal is scalar) and datatype
            # TODO: this datatype is bogus here, as np.zeros initializer is used,
            # which results in float32 values anyway
            'terminals': {
                'shape': [],
                'dtype': 'bool'
            },
        }

        # init parent class by feeding in args, fields and keyword args
        super(SimpleReplayPool, self).__init__(*args, fields=fields, **kwargs)


class Sampler(object):
    """
    Has access to env, policy and pool. Initializes pool using random policy
    to get steps. Functionality to change policy, sample from simulator using
    saved or custom policy, get random batches using random batch method of
    pool and terminate
    """
    def __init__(self, max_episode_length, prefill_steps):
        """
        Saves max episode length allowed and number of random steps to fill pool
        also sets env, policy and pool to None
        """
        # save max episode length and prefill steps
        self._max_episode_length = max_episode_length
        self._prefill_steps = prefill_steps

        # set gym environment, policy and pool to none
        self.env = None
        self.policy = None
        self.pool = None

    def initialize(self, env, policy, pool):
        """
        Used to set env, policy and pool to use for sampler,
        and adds self._prefill_steps number of random transitions to pool
        """
        # save env, policy object and pool object in sampler
        self.env = env
        self.policy = policy
        self.pool = pool

        # defines a policy with random actions
        class UniformPolicy:
            def __init__(self, action_dim):
                # save action dim as attribute
                self._action_dim = action_dim

            def eval(self, _):
                return np.random.uniform(-1, 1, self._action_dim)

        # get an instance of UniformPolicy by feeding in the action space dim
        uniform_exploration_policy = UniformPolicy(env.action_space.shape[0])

        # sample prefill_steps transitions from the simulator by running
        # random uniform exploration policy. This also saves these datapoints
        # to pool
        for _ in range(self._prefill_steps):
            self.sample(uniform_exploration_policy)

    def set_policy(self, policy):
        """
        Used to set policy being used by sampler
        """
        self.policy = policy

    def sample(self):
        raise NotImplementedError

    def random_batch(self, batch_size):
        """
        Returns random batch of transitions from pool being used by sampler

        Args:
        batch_size: Number of random datapoints to retrieve from pool
        """
        return self.pool.random_batch(batch_size)

    def terminate(self):
        self.env.terminate()


class SimpleSampler(Sampler):
    """
    Maintains statistics of policy runs, runs the policy in simulator
    and adds samples to pool, and returns statistics of training till now
    """
    def __init__(self, **kwargs):
        """
        Sets statistics to their initial values and current obs to None
        """
        # TODO: init parent class?
        super(SimpleSampler, self).__init__(**kwargs)

        # set episode length, return and last episode return to zero
        self._episode_length = 0
        self._episode_return = 0
        self._last_episode_return = 0 # return of last complete sampled episode

        # set max episode return got till now to -inf
        self._max_episode_return = -np.inf

        # set number of episodes sampled and total samples to zero
        self._n_episodes = 0
        self._total_samples = 0

        # set current observation to none
        self._current_observation = None


    def sample(self, policy=None):
        """
        Sample a single step from the simulator using supplied policy or
        policy being used by sampler. Maintains current obs, return and length
        so as to maintain continuity within a trajectory
        """
        # use supplied policy if given, else use policy supplied to
        # Sampler.initialize
        policy = self.policy if policy is None else policy

        # get reset observation if current is none
        if self._current_observation is None:
            self._current_observation = self.env.reset()

        # get action for current observation by sampling from policy
        action = policy.eval(self._current_observation)

        # take a step in the simulator and get next obs, rew, terminal and info
        next_observation, reward, terminal, info = self.env.step(action)

        # update episode length, episode return and total samples
        self._episode_length += 1
        self._episode_return += reward
        self._total_samples += 1

        # add current and next observation, actions, rewards and terminal status
        # to pool
        self.pool.add_sample(
            observations=self._current_observation,
            actions=action,
            rewards=reward,
            terminals=terminal,
            next_observations=next_observation)

        # if simulator ended or trajectory size exceed max episode length
        if terminal or self._episode_length >= self._max_episode_length:
            # set current obs to reset state
            self._current_observation = self.env.reset()

            # set episode length to zero
            self._episode_length = 0

            # update the max episode return got till now if exceed current best
            self._max_episode_return = max(self._max_episode_return,
                                           self._episode_return)

            # set last episode return to return of current episode
            self._last_episode_return = self._episode_return

            # set current episode return to zero, and increment number of
            # sampled episodes
            self._episode_return = 0
            self._n_episodes += 1
        # if did not terminate, current observation to next observation
        else:
            self._current_observation = next_observation

    def get_statistics(self):
        statistics = {
            'MaxEpReturn': self._max_episode_return,
            'LastEpReturn': self._last_episode_return,
            'Episodes': self._n_episodes,
            'TimestepsSoFar': self._total_samples,
        }

        return statistics
