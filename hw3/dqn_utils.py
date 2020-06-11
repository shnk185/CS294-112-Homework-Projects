"""This file includes a collection of utility functions that are useful for
implementing DQN."""
import gym
import tensorflow as tf
import numpy as np
import random

# A loss function used in robust regression, less sensitive to outliers than mse
def huber_loss(x, delta=1.0):
    """
    huber loss is quadratic when difference is small  and linear when difference
    is large. This makes it robust to large values of difference compared to mse

    x: difference between prediction and target
    note: this is operating on a vector (bs, ), so results will be `per` element
    """

    # this does the following:
    # if diff is less than delta, return 0.5 * (square(diff))
    # else return delta * (abs(diff) - 0.5 * delta)

    return tf.where(
        tf.abs(x) < delta,
        tf.square(x) * 0.5,
        delta * (tf.abs(x) - 0.5 * delta)
    )

def sample_n_unique(sampling_f, n):
    """Helper function. Given a function `sampling_f` that returns
    comparable objects, sample n such unique objects.

    sampling_f: a lamda function for random numbers
    n: number of points to sample
    """
    # hold results
    res = []
    while len(res) < n:
        # get a random integer
        candidate = sampling_f()
        # if not already present, append
        if candidate not in res:
            res.append(candidate)
    return res

class Schedule(object):
    def value(self, t):
        """Value of the schedule at time t"""
        raise NotImplementedError()

class ConstantSchedule(object):
    def __init__(self, value):
        """Value remains constant over time.
        Parameters
        ----------
        value: float
            Constant value of the schedule
        """
        self._v = value

    def value(self, t):
        """See Schedule.value"""
        return self._v

def linear_interpolation(l, r, alpha):
    """
    function to do linear interpolation
    l: start point
    r: end point
    alpha: fraction of interval passed
    """
    return l + alpha * (r - l)

class PiecewiseSchedule(object):
    def __init__(self, endpoints, interpolation=linear_interpolation, outside_value=None):
        """Piecewise schedule.
        endpoints: [(int, int)]
            list of pairs `(time, value)` meanining that schedule should output
            `value` when `t==time`. All the values for time must be sorted in
            an increasing order. When t is between two times, e.g. `(time_a, value_a)`
            and `(time_b, value_b)`, such that `time_a <= t < time_b` then value outputs
            `interpolation(value_a, value_b, alpha)` where alpha is a fraction of
            time passed between `time_a` and `time_b` for time `t`.
        interpolation: lambda float, float, float: float
            a function that takes value to the left and to the right of t according
            to the `endpoints`. Alpha is the fraction of distance from left endpoint to
            right endpoint that t has covered. See linear_interpolation for example.
        outside_value: float
            if the value is requested outside of all the intervals sepecified in
            `endpoints` this value is returned. If None then AssertionError is
            raised when outside value is requested.
        """
        # get the timesteps, (these define the intervals of interpolation)
        idxes = [e[0] for e in endpoints]
        print('#debug endpoints:', endpoints)

        # assert that the timesteps supplied are in increasing order
        # need this in sorted order to make sure things decrease with time
        assert idxes == sorted(idxes)

        # save the interpolation type to use
        self._interpolation = interpolation

        # value to be returned when we go outside of time intervals
        # defined by endpoints
        self._outside_value = outside_value

        # save the raw endpoints array of (timestep, value to start from)
        self._endpoints      = endpoints

    def value(self, t):
        """See Schedule.value"""
        # zip(a[:-1], a[1:]) creates intervals from endpoints,
        # a[1,2,3,4,5] -> a[(1,2),(2,3),(3,4),(4,5)]
        # then iterate over it
        # here each element is ((ep1, val1), (ep2, val2))
        for (l_t, l), (r_t, r) in zip(self._endpoints[:-1], self._endpoints[1:]):

            # check if time is within interval (right not included)
            if l_t <= t and t < r_t:

                # get fraction of time passed between current interval
                # and get the interpolated value between l and r
                alpha = float(t - l_t) / (r_t - l_t)
                return self._interpolation(l, r, alpha)

        # t does not belong to any of the pieces, so doom.
        # assert that outside value os specified
        assert self._outside_value is not None

        # if timestep outside of intervals, return outside value
        return self._outside_value

class LinearSchedule(object):
    def __init__(self, schedule_timesteps, final_p, initial_p=1.0):
        """Linear interpolation between initial_p and final_p over
        schedule_timesteps. After this many timesteps pass final_p is
        returned.
        Parameters
        ----------
        schedule_timesteps: int
            Number of timesteps for which to linearly anneal initial_p
            to final_p
        initial_p: float
            initial output value
        final_p: float
            final output value
        """
        # timestep at which we want to reach the final value
        self.schedule_timesteps = schedule_timesteps

        # initial and final value
        self.final_p            = final_p
        self.initial_p          = initial_p

    def value(self, t):
        """See Schedule.value"""
        # find the fraction of timesteps schedule that has passed
        # set it to one if timesteps exceed schedule timesteps
        fraction  = min(float(t) / self.schedule_timesteps, 1.0)

        # add fraction times delta to initial value,
        # where delta is difference between final and initial value
        return self.initial_p + fraction * (self.final_p - self.initial_p)

def compute_exponential_averages(variables, decay):
    """Given a list of tensorflow scalar variables
    create ops corresponding to their exponential
    averages
    Parameters
    ----------
    variables: [tf.Tensor]
        List of scalar tensors.
    Returns
    -------
    averages: [tf.Tensor]
        List of scalar tensors corresponding to averages
        of al the `variables` (in order)
    apply_op: tf.runnable
        Op to be run to update the averages with current value
        of variables.
    """
    averager = tf.train.ExponentialMovingAverage(decay=decay)
    apply_op = averager.apply(variables)
    return [averager.average(v) for v in variables], apply_op

def minimize_and_clip(optimizer, objective, var_list, clip_val=10):
    """Minimized `objective` using `optimizer` w.r.t. variables in
    `var_list` while ensure the norm of the gradients for each
    variable is clipped to `clip_val`
    """
    # compute gradients of objective wrt all variables supplied
    gradients = optimizer.compute_gradients(objective, var_list=var_list)

    # iterate over index, (grad wrt var, var)
    for i, (grad, var) in enumerate(gradients):
        if grad is not None:
            # clip gradient of variable by norm (max allowed 10) (l2 norm)
            gradients[i] = (tf.clip_by_norm(grad, clip_val), var)

    # apply the gradients after clipping
    return optimizer.apply_gradients(gradients)

def initialize_interdependent_variables(session, vars_list, feed_dict):
    """Initialize a list of variables one at a time, which is useful if
    initialization of some variables depends on initialization of the others.

    vars_list: global variables
    """
    # this is tf.global_variables() when initializing q value networks
    vars_left = vars_list

    # run till no variables left
    while len(vars_left) > 0:
        # hold new variables left
        new_vars_left = []

        # initialize as many independent variables possible as can be done
        # given the required dimensions of the observations, try to init
        # as many variables as possible
        for v in vars_left:
            try:
                # If using an older version of TensorFlow, uncomment the line
                # below and comment out the line after it.
		#session.run(tf.initialize_variables([v]), feed_dict)
                session.run(tf.variables_initializer([v]), feed_dict)
            # if initialization fails, append to new_vars_left
            except tf.errors.FailedPreconditionError:
                new_vars_left.append(v)

        # unable to initialize variables, exit with exception
        if len(new_vars_left) >= len(vars_left):
            # This can happen if the variables all depend on each other, or more likely if there's
            # another variable outside of the list, that still needs to be initialized. This could be
            # detected here, but life's finite.
            raise Exception("Cycle in variable dependencies, or external precondition unsatisfied.")
        # update vars_left list
        else:
            vars_left = new_vars_left

def get_wrapper_by_name(env, classname):
    currentenv = env
    while True:
        if classname in currentenv.__class__.__name__:
            return currentenv
        elif isinstance(env, gym.Wrapper):
            currentenv = currentenv.env
        else:
            raise ValueError("Couldn't find wrapper named %s"%classname)

class ReplayBuffer(object):
    def __init__(self, size, frame_history_len, lander=False):
        """This is a memory efficient implementation of the replay buffer.

        The specific memory optimizations use here are:
            - only store each frame once rather than k times
              even if every observation normally consists of k last frames
            - store frames as np.uint8 (actually it is most time-performance
              to cast them back to float32 on GPU to minimize memory transfer
              time)
            - store frame_t and frame_(t+1) in the same buffer.

        For the typical use case in Atari Deep RL buffer with 1M frames the total
        memory footprint of this buffer is 10^6 * 84 * 84 bytes ~= 7 gigabytes

        Warning! Assumes that returning frame of zeros at the beginning
        of the episode, when there is less frames than `frame_history_len`,
        is acceptable.

        Parameters
        ----------
        size: int
            Max number of transitions to store in the buffer. When the buffer
            overflows the old memories are dropped.
        frame_history_len: int
            Number of memories to be retrieved for each observation.
        """
        # save if using lander task
        self.lander = lander

        # save size (no ob observations to store) and history size for each obs
        self.size = size
        self.frame_history_len = frame_history_len

        # next_idx: index to overwrite next to store in buffer
        # num_in_buffer: no of data points in buffer currently
        self.next_idx      = 0
        self.num_in_buffer = 0

        # these are placeholders, numpy arrays to store these are defined later
        self.obs      = None
        self.action   = None
        self.reward   = None
        self.done     = None

    def can_sample(self, batch_size):
        """Returns true if `batch_size` different transitions can be sampled from the buffer."""
        # TODO: +1 does not seem necessary, though it won't have an effect as
        # learning start is set to a very high value compared to batch size
        return batch_size + 1 <= self.num_in_buffer

    def _encode_sample(self, idxes):
        """
        idxes: indexes to retrieve
        """
        # get observation for each index of shape [h, w, frame_history_len*c]
        # then add an empty outer dimension to observation corresponding to each index
        # finally concatenate along this axis (extra dim is added just to concatenate)
        obs_batch      = np.concatenate([self._encode_observation(idx)[None] for idx in idxes], 0)
        next_obs_batch = np.concatenate([self._encode_observation(idx + 1)[None] for idx in idxes], 0)

        # get actions and rewards by indexing into the buffer at idxes
        act_batch      = self.action[idxes]
        rew_batch      = self.reward[idxes]

        # if the current obs corresponding to idx results in done after executing
        # action, set done mask to one else zero
        done_mask      = np.array([1.0 if self.done[idx] else 0.0 for idx in idxes], dtype=np.float32)

        # return obs, act, rew, next_obs, done_mask batch
        return obs_batch, act_batch, rew_batch, next_obs_batch, done_mask


    def sample(self, batch_size):
        """Sample `batch_size` different transitions.

        i-th sample transition is the following:

        when observing `obs_batch[i]`, action `act_batch[i]` was taken,
        after which reward `rew_batch[i]` was received and subsequent
        observation  next_obs_batch[i] was observed, unless the episode
        was done which is represented by `done_mask[i]` which is equal
        to 1 if episode has ended as a result of that action.

        Parameters
        ----------
        batch_size: int
            How many transitions to sample.

        Returns
        -------
        obs_batch: np.array
            Array of shape
            (batch_size, img_h, img_w, img_c * frame_history_len)
            and dtype np.uint8
        act_batch: np.array
            Array of shape (batch_size,) and dtype np.int32
        rew_batch: np.array
            Array of shape (batch_size,) and dtype np.float32
        next_obs_batch: np.array
            Array of shape
            (batch_size, img_h, img_w, img_c * frame_history_len)
            and dtype np.uint8
        done_mask: np.array
            Array of shape (batch_size,) and dtype np.float32
        """
        # enforce that `batch number` number of samples are currently in buffer
        assert self.can_sample(batch_size)
        # pass in a random_func, and batch size to helper,
        # this just gets batch size number of random integers between zero
        # and num_in_buffer - 2

        # TODO: -2 does not seem necessary, maybe it is
        # to: 1. not exceed sampleable points when buffer is full (but -1 is needed)
        # 2. not get the just stored observation
        idxes = sample_n_unique(lambda: random.randint(0, self.num_in_buffer - 2), batch_size)

        # gets data such that it contains history length number of frames for
        # each index
        return self._encode_sample(idxes)

    def encode_recent_observation(self):
        """Return the most recent `frame_history_len` frames.

        Returns
        -------
        observation: np.array
            Array of shape (img_h, img_w, img_c * frame_history_len)
            and dtype np.uint8, where observation[:, :, i*img_c:(i+1)*img_c]
            encodes frame at time `t - frame_history_len + i`
        """
        # enforce that there are non zero frames in buffer
        assert self.num_in_buffer > 0
        # retrieves hist len number of frames for index
        # feed in index of last frame stored and mod by size
        return self._encode_observation((self.next_idx - 1) % self.size)

    def _encode_observation(self, idx):
        # end_idx refers to buffer position to overwrite
        end_idx   = idx + 1 # make noninclusive

        # get index of first frame
        # note: frames needed are current .. current - (hist - 1)
        start_idx = end_idx - self.frame_history_len

        # this checks if we are using low-dimensional observations, such as RAM
        # state, in which case we just directly return the latest RAM.
        if len(self.obs.shape) == 2:
            return self.obs[end_idx-1]

        # if there weren't enough frames ever in the buffer for context
        # set start index to zero if:
        # don't have enough frames (going back frame_history_len takes us to negative index)
        # and buffer is not full (if it is, we can get history frames using negative indices)
        if start_idx < 0 and self.num_in_buffer != self.size:
            start_idx = 0

        # iterate over indices of current frame and last 3 frames
        for idx in range(start_idx, end_idx - 1):
            # if episode ended in any of these indices, set start index to +1
            # of that
            if self.done[idx % self.size]:
                start_idx = idx + 1

        # start index points to first usable frame,
        # end index points to overwrite position, so we get no of usable frames
        # by their difference and subtracting from frame history len, we get missing
        # context (frames which we don't have)
        missing_context = self.frame_history_len - (end_idx - start_idx)

        # if zero padding is needed for missing context
        # or we are on the boundary of the buffer
        if start_idx < 0 or missing_context > 0:
            # add missing context number of empty frames
            frames = [np.zeros_like(self.obs[0]) for _ in range(missing_context)]

            # append remaining frames (this includes latest frame as end_idx
            # points to overwrite location)
            for idx in range(start_idx, end_idx):
                frames.append(self.obs[idx % self.size])

            # concatenate along channel axis
            return np.concatenate(frames, 2)
        # if no context is missing, use slicing, transposing and reshaping to
        # save compute time
        else:
            # this optimization has potential to saves about 30% compute time \o/
            # TODO: compared to manually looping and concatenating?

            # get the image height and width as obs dim [size_buffer, *dims_frame]
            img_h, img_w = self.obs.shape[1], self.obs.shape[2]

            # slice observations to get frame_history_len number of elements,
            # permute axes [size_buffer, h, w, c] -> [h, w, size_buffer, c]
            # then reshape to [h, w, size*c]
            return self.obs[start_idx:end_idx].transpose(1, 2, 0, 3).reshape(img_h, img_w, -1)

    def store_frame(self, frame):
        """Store a single frame in the buffer at the next available index, overwriting
        old frames if necessary.

        Parameters
        ----------
        frame: np.array
            Array of shape (img_h, img_w, img_c) and dtype np.uint8
            the frame to be stored

        Returns
        -------
        idx: int
            Index at which the frame is stored. To be used for `store_effect` later.
        """
        # create empty numpy arrays to store stuff
        # np.empty gives garbage values, which is marginally faster than np.zeros
        if self.obs is None:
            # create array of dims [size_buffer, *dims_frame] to store obs
            # use float 32 for lunar lander else use 8 bit int
            self.obs      = np.empty([self.size] + list(frame.shape), dtype=np.float32 if self.lander else np.uint8)

            # create arrays of dims [size_buffer] to store
            # actions (int 32), reward (float 32), done (bool)
            self.action   = np.empty([self.size],                     dtype=np.int32)
            self.reward   = np.empty([self.size],                     dtype=np.float32)
            self.done     = np.empty([self.size],                     dtype=np.bool)

        # store frame supplied at next_idx in observation buffer
        self.obs[self.next_idx] = frame

        # get the index at which frame is stored
        ret = self.next_idx

        # increment the index by one and mod it by size to keep it within
        # bounds of buffer size specified
        self.next_idx = (self.next_idx + 1) % self.size

        # this keeps num in buffer constant when we continue beyond
        # filling the buffer (as need to generate random indexes for sampling)
        self.num_in_buffer = min(self.size, self.num_in_buffer + 1)

        return ret

    def store_effect(self, idx, action, reward, done):
        """Store effects of action taken after obeserving frame stored
        at index idx. The reason `store_frame` and `store_effect` is broken
        up into two functions is so that once can call `encode_recent_observation`
        in between.

        Paramters
        ---------
        idx: int
            Index in buffer of recently observed frame (returned by `store_frame`).
        action: int
            Action that was performed upon observing this frame.
        reward: float
            Reward that was received when the actions was performed.
        done: bool
            True if episode was finished after performing that action.
        """
        # save provided action, reward, and done status at provided index idx
        self.action[idx] = action
        self.reward[idx] = reward
        self.done[idx]   = done
