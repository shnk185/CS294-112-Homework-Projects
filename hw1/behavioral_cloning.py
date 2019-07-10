#!/usr/bin/env python

import pickle
import tensorflow as tf
import numpy as np
import gym
import os
import random
import matplotlib.pyplot as plt
import load_policy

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
    parser.add_argument('question', metavar='q', type=str,
                    help='question to find results for')
    parser.add_argument('--expert_policy_file', type=str, default='Hopper-v2')
    args = parser.parse_args()

    with open(os.path.join('expert_data', args.dataset + '.pkl'), 'rb') as f:
        data = pickle.loads(f.read())

    question = args.question
    actions = data['actions']
    observations = data['observations']
    #print("#debug actions: ", actions)
    #print("#debug observations: ", observations)


    input_len = len(observations[0])
    output_len = len(actions[0])
    #print("#debug input_len: " , input_len)
    #print("#debug output_len: ", output_len)

    # hyperparameters
    max_fwd_passes = 4
    max_training_steps = 12000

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

    # create computation graph
    def create_model(dropout_rate):
        # create inputs
        input_ph = tf.placeholder(dtype=tf.float32, shape=[None,input_len])
        output_ph = tf.placeholder(dtype=tf.float32, shape=[None,output_len])

        # create variables
        W0 = tf.get_variable(name='W0', shape=[input_len, neurons], initializer=tf.contrib.layers.xavier_initializer())
        b0 = tf.get_variable(name='b0', shape=[neurons], initializer=tf.constant_initializer(0.))

        W1 = tf.get_variable(name='W1', shape=[neurons, neurons], initializer=tf.contrib.layers.xavier_initializer())
        b1 = tf.get_variable(name='b1', shape=[neurons], initializer=tf.constant_initializer(0.))

        W2 = tf.get_variable(name='W2', shape=[neurons, output_len], initializer=tf.contrib.layers.xavier_initializer())
        b2 = tf.get_variable(name='b2', shape=[output_len], initializer=tf.constant_initializer(0.))

        weights = [W0,W1,W2]
        biases = [b0,b1,b2]
        activations = [tf.nn.relu, tf.nn.relu, None]

        # create computation graph
        layer = input_ph
        for W, b, activation in zip(weights, biases, activations):
            layer = tf.matmul(layer, W) + b # multiply with weight matrix and add bias
            if activation is not None:
                layer = tf.nn.dropout(activation(layer), rate=dropout_rate)   # apply non linearity and dropout
        output_pred = layer

        return input_ph, output_ph, output_pred

    # define training
    def train():

        for training_step in range(max_training_steps):
            #print("#debug training_step: ", training_step)

            random_nums = [random.randint(0,len(observations)-1) for i in range(batch_size)]
            obs = [observations[i] for i in random_nums]
            out = [actions[i] for i in random_nums]
            input = np.array(obs)
            output = np.array(out)

            #print("#debug input: ", input)
            #print("debug output:", output)

            # run optimizer and get mse
            _, mse_run = sess.run([opt,mse], feed_dict={input_ph:input, output_ph:output})

            if training_step % 1000 == 0:
                print("#debug training step: ", training_step, end=" ")
                print("mse: ", mse_run)
                if training_step >= 10000:
                    saver.save(sess, 'model.ckpt')

    # define testing
    def test():
        sess = tf_reset()

        # create the model
        input_ph, output_ph, output_pred = create_model(0)

        # restore the saved model
        saver = tf.train.Saver()
        saver.restore(sess, "model.ckpt")

        import gym
        env = gym.make(args.dataset)
        max_steps = env.spec.timestep_limit
        policy_observations = []

        returns = []
        for i in range(max_fwd_passes):
            max_steps = env.spec.timestep_limit
            obs = env.reset()

            done = False
            totalr = 0.
            steps = 0

            while not done:
                action = sess.run(output_pred, feed_dict={input_ph: obs[None,:]})
                obs, r, done, _ = env.step(action)
                policy_observations.append(obs)
                totalr += r
                steps += 1

                #env.render()
                if steps >= max_steps:
                    break

            if i % 100 == 0:
                print("#debug iter i: ", i)

            returns.append(totalr)
        #print(returns)
        return policy_observations, returns

    if question == 'q1':
        input_ph, output_ph, output_pred = create_model(0.005)

        # create loss (mean squared error)
        mse = tf.reduce_mean(0.5 * tf.square(output_pred - output_ph))

        # create optimizer (sgd)
        opt = tf.train.AdamOptimizer(learning_rate=1e-3).minimize(mse)

        # initialize variables
        sess.run(tf.global_variables_initializer())

        # create saver to save model variables
        saver = tf.train.Saver()

        batch_size = 20

        train()

        _, returns = test()
        #print('returns', returns)
        print('mean return', np.mean(returns))
        print('std of return', np.std(returns))

    elif question == 'q2':
        result_mean = []
        result_std = []
        drop = 0
        dropout_range = np.linspace(0,0.01,20)[:-1]

        for dropout_rate in dropout_range:

            sess = tf_reset()
            input_ph, output_ph, output_pred = create_model(dropout_rate)

            mse = tf.reduce_mean(0.5 * tf.square(output_pred - output_ph))

            # create optimizer (sgd)
            opt = tf.train.AdamOptimizer(learning_rate=1e-3).minimize(mse)

            # initialize variables
            sess.run(tf.global_variables_initializer())

            # create saver to save model variables
            saver = tf.train.Saver()

            drop+=1
            batch_size = 20

            print("#debug drop: ", drop)

            train()
            _, result = test()
            result_mean.append(np.mean(result))
            result_std.append(np.std(result))

        dropout_rate = dropout_range

        print("#debug means: ", result_mean)
        print("#debug std: ", result_std)
        print("#best mean: index: ", max(result_mean), result_mean.index(max(result_mean)))

        plt.errorbar(dropout_rate, result_mean, result_std, linestyle='-', marker='o')
        plt.show()

    # DAgger
    # train policy and plot result (mean and std)
    # Run policy to get observations only
    # query expert policy to get correct actions
    # aggregate this dataset

    elif question == 'q3':
        # global vars
        global observations
        global actions

        print('loading and building expert policy')
        policy_fn = load_policy.load_policy(args.expert_policy_file)
        print('loaded and built')

        sess = tf_reset()
        input_ph, output_ph, output_pred = create_model(0.005)

        mse = tf.reduce_mean(0.5 * tf.square(output_pred - output_ph))

        # create optimizer (sgd)
        opt = tf.train.AdamOptimizer(learning_rate=1e-3).minimize(mse)

        # initialize variables
        sess.run(tf.global_variables_initializer())
        # create saver to save model variables
        saver = tf.train.Saver()

        batch_size = 20
        result_mean_dAgger = []
        result_std_dAgger = []

        for dAgger_iter in range(100):
            # train neural net and get back observations
            train()
            policy_observations, result = test()
            result_mean_dAgger.append(np.mean(result))
            result_std_dAgger.append(np.std(result))
            #print("#debug len(policy_observations): ", len(policy_observations))

            # aggregate the observations
            #print("#debug: ", end=" ")
            #print("#debug policy_observations: ", policy_observations)
            #print(policy_fn(policy_observations[0]))
            #print("#debug len(obs): ", len(observations))

            observations = np.vstack((observations, policy_observations))
            #print("#debug len(obs): ", len(observations))
            #print("#debug observations: ", observations)

            #print("#debug policy_observations: ", policy_observations[0])
            print("#debug policy_action: ", policy_fn([policy_observations[0]]))

            expert_policy_actions = None #np.array([ policy_fn([x]) for x in policy_observations])
            #print("#debug expert_policy_actions: ", expert_policy_actions)
            #print("#debug len(expert_policy_actions): ", len(expert_policy_actions))
            actions = np.vstack((actions, expert_policy_actions))

        print("#debug means: ", result_mean_dAgger)
        print("#debug std: ", result_std_dAgger)
        print("#best mean: index: ", max(result_mean_dAgger), result_mean.index(max(result_mean_dAgger)))
        epochs = [int(x) for x in range(1,100)]
        plt.errorbar(epochs, result_mean_dAgger, result_std_dAgger, linestyle='-', marker='o', label='DAgger policy')
        plt.show()

        """
        # normal bc
        sess = tf_reset()
        input_ph, output_ph, output_pred = create_model(dropout_rate)

        mse = tf.reduce_mean(0.5 * tf.square(output_pred - output_ph))
        #mse = tf.square(output_pred - output_ph)

        # create optimizer (sgd)
        opt = tf.train.AdamOptimizer(learning_rate=1e-3).minimize(mse)

        # initialize variables
        sess.run(tf.global_variables_initializer())
        # create saver to save model variables
        saver = tf.train.Saver()

        batch_size = 20
        result_mean_bc = []
        result_std_bc = []

        for bc_iter in range(100):
            _, result = train()
            result_mean_bc.append(np.mean(result))
            result_std_bc.append(np.std(result))

        print("#debug means: ", result_mean_bc)
        print("#debug std: ", result_std_bc)
        print("#best mean: index: ", max(result_mean_bc), result_mean.index(max(result_mean_bc)))
        plt.errorbar(epochs, result_mean_dAgger, result_std_dAgger, linestyle='-', marker='o', label='Behavioral cloning policy')
        #plt.show()


        # expert policy
        expert_return = []
        expert_std = [0 for i in range(100)]
        for i in range(100):
            obs = env.reset()
            done = False
            totalr = 0.
            steps = 0
            while not done:
                #print("#debug obs: ", obs); [] print("#debug obs[None,:]", obs[None,:]) [[]]
                action = policy_fn(obs[None,:])
                #print("#debug action: ", action[0]) #[] real nums
                #print("#debug observations: ", observations)
                #print("#debug actions: ", actions)

                obs, r, done, _ = env.step(action)
                totalr += r
                steps += 1
                if steps % 100 == 0: print("%i/%i"%(steps, max_steps))
                if steps >= max_steps:
                    break
            expert_return.append(totalr)
        plt.errorbar(epochs, result_mean_dAgger, result_std_dAgger, linestyle='-', marker='o', label='Expert policy')
        plt.show()
"""

    #print('returns', returns)
    #print('mean return', np.mean(returns))
    #print('std of return', np.std(returns))

if __name__ == '__main__':
    main()
