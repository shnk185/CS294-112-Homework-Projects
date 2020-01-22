import numpy as np
import tensorflow as tf
import pickle
import os
import load_policy

def load_data(filename, method):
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

    dataset = load_data(filename, method)
    tf_dataset = tf.data.Dataset.from_tensor_slices(dataset)

    if shuffle == 1:
        tf_dataset = tf_dataset.shuffle(1000)

    tf_dataset = tf_dataset.batch(batch_size)

    return tf_dataset

def dense(input_layer, input_len, output_len, layer_idx, layer_name):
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
    actions_all = []
    observations_all = []
    with open(os.path.join('expert_data_augment', filename + '.pkl'), 'rb') as f:
        data = pickle.loads(f.read())
        actions_all = data['actions']
        observations_all = data['observations']

        print("#debug loaded obs dims: ", observations_all.shape)
        print("#debug loaded actions dims: ", actions_all.shape)

    print('loading and building expert policy')
    policy_fn = load_policy.load_policy(os.path.join('experts', filename + '.pkl'))
    print('loaded and built')

    print("#debug finding expert actions")
    actions = []
    with tf.Session():
        for i in observations:
            obs = np.asarray(i)
            #print(obs.shape)
            #obs_tr = np.transpose([obs])
            #print(obs_tr.shape)
            act = policy_fn(np.transpose([obs]))[0,:]
            actions.append([act])
            #actions.append(policy_fn(np.transpose([obs])))
    print("#debug actions found!")

    print("#debug found actions shape: ", np.array(actions).shape)
    #print('#debug actions: ', actions)
    #print("#debug actions shape: ", np.asarray(actions).shape)
    #print('#debug actions_all: ', actions_all)
    #print("debug actions_all shape: ", np.asarray(actions_all).shape)

    actions_all = np.append(actions_all, actions, axis=0)
    observations_all = np.append(observations_all, observations, axis=0)

    print("#debug final obs dims: ", observations_all.shape)
    print("#debug final actions dims: ", actions_all.shape)

    #print('#debug actions_all: ', actions_all)
    #print("debug actions_all shape: ", np.asarray(actions_all).shape)

    expert_data = {'observations': np.array(observations_all),
                    'actions': np.array(actions_all)}

    with open(os.path.join('expert_data_augment', filename + '.pkl'), 'wb') as f:
        pickle.dump(expert_data, f, pickle.HIGHEST_PROTOCOL)

    print("#debug file written")
