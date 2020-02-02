import numpy as np
import tensorflow as tf
import pickle
import os
import load_policy

def load_data(filename, method):
    """ loads data from file and returns as a tuple of numpy arrays """
    folder = ''
    if method == 'BehavioralCloning':
        folder = 'expert_data'
    elif method == 'DAgger':
        folder = 'expert_data_augment'
    if folder == '':
        sys.exit('Invalid method of training')

    with open(os.path.join(folder, filename + '.pkl'), 'rb') as f:
        data = pickle.loads(f.read())

        # slicing used to remove the extra dimension
        actions = data['actions'][:,0,:]   # numpy ndarray shape (dataset, 1, dim) float32
        observations = data['observations'] # numpy ndarray shape (dataset, dim2) float32

        #print("#debug len dataset: ", observations.shape)
        print("#debug shape obs: ", observations.shape)
        print("#debug shape actions: ", actions.shape)

        return (np.asarray(observations, dtype=np.float32), np.asarray(actions, dtype=np.float32))

def get_data(filename, shuffle, batch_size, method):
    """ create dataset from loaded data """
    dataset = load_data(filename, method)
    tf_dataset = tf.data.Dataset.from_tensor_slices(dataset)

    if shuffle == 1:
        tf_dataset = tf_dataset.shuffle(1000)

    tf_dataset = tf_dataset.batch(batch_size)

    return tf_dataset

def dense(input_layer, input_len, output_len, layer_idx, layer_name):
    """ Defines fully connected layer """
    with tf.variable_scope(layer_name, reuse=tf.AUTO_REUSE) as scope:
        W = tf.get_variable(name='W', shape=(input_len, output_len), initializer=tf.truncated_normal_initializer())
        b = tf.get_variable(name='b', shape=(output_len), initializer=tf.constant_initializer(0.))

        # cannot do wx+b as unable to broadcast column vector
        # across columns automatically unlike rows
        out = tf.matmul(input_layer, W) + b
    return out

def safe_mkdir(path):
    try:
        os.mkdir(path)
    except OSError:
        pass

def augment_data(observations, filename):
    """ Augment data by adding observations from testing and their expert actions """
    actions_all = []
    observations_all = []
    with open(os.path.join('expert_data_augment', filename + '.pkl'), 'rb') as f:
        data = pickle.loads(f.read())
        actions_all = data['actions']
        observations_all = data['observations']

    policy_fn = load_policy.load_policy(os.path.join('experts', filename + '.pkl'))

    actions = []
    with tf.Session():
        act = policy_fn(observations)
        print('#debug actshape:', act.shape)
        print("#debug act: ", act)

    for i in act:
        actions.append([i])

    actions_all = np.append(actions_all, np.array(actions), axis=0)
    observations_all = np.append(observations_all, observations, axis=0)

    print(actions_all)
    print(actions_all.shape)

    expert_data = {'observations': np.array(observations_all),
                    'actions': np.array(actions_all)}

    with open(os.path.join('expert_data_augment', filename + '.pkl'), 'wb') as f:
        pickle.dump(expert_data, f, pickle.HIGHEST_PROTOCOL)
