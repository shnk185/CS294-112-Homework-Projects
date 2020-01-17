import numpy as np
import tensorflow as tf
import pickle
import os

def load_data(filename):
    with open(os.path.join('expert_data', filename + '.pkl'), 'rb') as f:
        data = pickle.loads(f.read())

        # slicing used to remove the extra dimension
        actions = data['actions'][:,0,:]   # numpy ndarray shape (dataset, 1, dim) float32
        observations = data['observations'] # numpy ndarray shape (dataset, dim2) float32

        return (np.asarray(observations, dtype=np.float32), np.asarray(actions, dtype=np.float32))

def get_data(filename, shuffle, batch_size):

    dataset = load_data(filename)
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
