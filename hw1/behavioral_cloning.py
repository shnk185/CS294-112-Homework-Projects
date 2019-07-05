#!/usr/bin/env python

import pickle
import tensorflow as tf
import numpy as np
import gym
import os
import random

def tf_reset():
    try:
        sess.close()
    except:
        pass
    tf.reset_default_graph()
    return tf.Session()

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('dataset', metavar='d', type=str,
                    help='dataset to train on')
    args = parser.parse_args()

    with open(os.path.join('expert_data', args.dataset + '.pkl'), 'rb') as f:
        data = pickle.loads(f.read())

    actions = data['actions']
    observations = data['observations']
    #print("#debug actions: ", actions)
    #print("#debug observations: ", observations)


    input_len = len(observations[0])
    output_len = len(actions[0])
    #print("#debug input_len: " , input_len)
    #print("#debug output_len: ", output_len)

    #print("#debug observations: ", len(observations[2]))
    #print("#debug actions", len(actions[1][0]))
    #print("#debug action: ", actions[1])

    # choose nodes per hidden layer
    if args.dataset == 'Walker2d-v2' or args.dataset == 'HalfCheetah-v2':
        neurons = 89
    elif args.dataset == 'Reacher-v2' or args.dataset == 'Hopper-v2':
        neurons = 93
    elif args.dataset == 'Humanoid-v2':
        neurons = 24
    elif args.dataset == 'Ant-v2':
        neurons = 57
    else:
        print("#debug env not found")
        exit()

    sess = tf_reset()

    def create_model():
        # create inputs
        input_ph = tf.placeholder(dtype=tf.float32, shape=[None,input_len])
        output_ph = tf.placeholder(dtype=tf.float32, shape=[None,output_len])

        # create variables
        W0 = tf.get_variable(name='W0', shape=[input_len, neurons], initializer=tf.contrib.layers.xavier_initializer())
        b0 = tf.get_variable(name='b0', shape=[neurons], initializer=tf.constant_initializer(0.))

        W1 = tf.get_variable(name='W1', shape=[neurons, neurons], initializer=tf.contrib.layers.xavier_initializer())
        b1 = tf.get_variable(name='b1', shape=[neurons], initializer=tf.constant_initializer(0.))

        #W2 = tf.get_variable(name='W2', shape=[neurons, neurons], initializer=tf.contrib.layers.xavier_initializer())
        #b2 = tf.get_variable(name='b2', shape=[neurons], initializer=tf.constant_initializer(0.))

        W3 = tf.get_variable(name='W3', shape=[neurons, output_len], initializer=tf.contrib.layers.xavier_initializer())
        b3 = tf.get_variable(name='b3', shape=[output_len], initializer=tf.constant_initializer(0.))

        weights = [W0,W1,W3]
        biases = [b0,b1,b3]
        activations = [tf.nn.relu, tf.nn.relu, None]

        # create computation graph
        layer = input_ph
        for W, b, activation in zip(weights, biases, activations):
            layer = tf.matmul(layer, W) + b # multiply with weight matrix and add bias
            if activation is not None:
                layer = tf.nn.dropout(activation(layer), rate=0.005)   # apply non linearity and dropout
                #layer = activation(layer)
        output_pred = layer

        return input_ph, output_ph, output_pred

    input_ph, output_ph, output_pred = create_model()

    # create loss (mean squared error)
    mse = tf.reduce_mean(0.5 * tf.square(output_pred - output_ph))
    #mse = tf.square(output_pred - output_ph)

    # create optimizer (sgd)
    opt = tf.train.AdamOptimizer(learning_rate=1e-3).minimize(mse)

    # initialize variables
    sess.run(tf.global_variables_initializer())
    # create saver to save model variables
    saver = tf.train.Saver()

    var_name_list = [v.name for v in tf.trainable_variables()]
    #print("#debug var_name_list", var_name_list)

    batch_size = 20

    # run training
    for training_step in range(12000):
        #print("#debug tarining_step: ", training_step)
        #indices = [random.randint(0,len(observations)) for x in range(batch_size-1)]
        random_nums = [random.randint(0,len(observations)-1) for i in range(batch_size)]
        obs = [observations[i] for i in random_nums]
        out = [actions[i] for i in random_nums]
        input = np.array(obs)#ervations[random.randint(0,len(observations))] for i in range(batch_size))
        output = np.array(out)#ions[random.randint(0,len(observations))] for i in range(batch_size))

        #for i in indices:
        #    input.append(observations[i],axis=0)
        #    output.append(actions[i], axis=0)
        #input = np.array(observations[training_step:training_step+batch_size])
        #output = np.array(actions[training_step:training_step+batch_size])

        #print("#debug input: ", input)
        #print("debug output:", output)

        # run optimizer and get mse
        _, mse_run = sess.run([opt,mse], feed_dict={input_ph:input, output_ph:output})

        if training_step % 100 == 0:
            print("#debug training step: ", training_step, end=" ")
            print("mse: ", mse_run)
            saver.save(sess, 'model.ckpt')

    sess = tf_reset()

    #from tensorflow.python import pywrap_tensorflow

    #reader = pywrap_tensorflow.NewCheckpointReader('./model.ckpt')
    #var_to_shape_map = reader.get_variable_to_shape_map()
    #print(var_to_shape_map)

    # create the model
    input_ph, output_ph, output_pred = create_model()

    # restore the saved model
    saver = tf.train.Saver()
    saver.restore(sess, "model.ckpt")

    import gym
    env = gym.make(args.dataset)
    max_steps = env.spec.timestep_limit

    returns = []
    obs = env.reset()
    done = False
    totalr = 0.
    steps = 0
    while not done:
        action = sess.run(output_pred, feed_dict={input_ph: obs[None,:]})
        obs, r, done, _ = env.step(action)
        totalr += r
        steps += 1
        env.render()
        #if steps % 1 == 0: print("%i/%i"%(steps, max_steps))
        if steps >= max_steps:
            break
    returns.append(totalr)

    print('returns', returns)
    print('mean return', np.mean(returns))
    print('std of return', np.std(returns))

if __name__ == '__main__':
    main()
