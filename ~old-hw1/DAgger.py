#!/usr/bin/env python

import pickle
import tensorflow as tf
import numpy as np
import gym
import os
import random
import matplotlib.pyplot as plt
import load_policy
import tf_util

def tf_reset():
    try:
        #sess.close()
        pass
    except:
        pass
    tf.reset_default_graph()
    return tf.Session()

def run_expert_on_observations(observations, policy_fn):
    with tf.Session():
        tf_util.initialize()

        actions = []

        for obs in observations:
            action = policy_fn(obs[None,:])
            actions.append(action)
    return np.array(actions)

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('dataset', metavar='d', type=str,
                    help='dataset to train on')
    parser.add_argument('expert_policy_file', type=str, default='Hopper-v2')
    parser.add_argument('envname', type=str)
    args = parser.parse_args()


    with open(os.path.join('expert_data', args.dataset + '.pkl'), 'rb') as f:
        data = pickle.loads(f.read())

    actions = data['actions']
    observations = data['observations']

    input_len = len(observations[0])
    output_len = len(actions[0])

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

    #num_rollouts = 200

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
    def train(max_training_steps):

        for training_step in range(max_training_steps):
            #print("#debug training_step: ", training_step)

            random_nums = [random.randint(0,len(observations)-1) for i in range(batch_size)]

            # remove temporal correlation in training by choosing random data points
            obs = [observations[i] for i in random_nums]
            out = [actions[i] for i in random_nums]

            input = np.array(obs)
            output = np.array(out)

            # run optimizer and get mse
            _, mse_run = sess.run([opt,mse], feed_dict={input_ph:input, output_ph:output})

            if training_step % 1000 == 0:
                print("#debug training step: ", training_step, end=" ")
                print("mse: ", mse_run)

        saver.save(sess, 'model.ckpt')

    # define testing
    def test(model,num_rollouts=200):
        tf.reset_default_graph()
        sess = tf.Session()

        # create the model, with zero dropout
        input_ph, output_ph, output_pred = create_model(0)

        # restore the saved model
        saver = tf.train.Saver()
        saver.restore(sess, model)

        import gym
        env = gym.make(args.dataset)
        max_steps = env.spec.timestep_limit
        policy_observations = []

        returns = []
        for i in range(num_rollouts):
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

            # keep track of testing progress
            if i % 20 == 0:
                print("#debug iter i: ", i)

            returns.append(totalr)

        sess.close()
        return policy_observations, returns

    """
    # Behavioral Cloning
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

    train(12000)

    _, returns = test("model.ckpt")
    print('mean return', np.mean(returns))
    print('std of return', np.std(returns))





    # Plot a graph for next 12k iterations
    sess = tf_reset()

    input_ph, output_ph, output_pred = create_model(0.005)

    # create loss (mean squared error)
    mse = tf.reduce_mean(0.5 * tf.square(output_pred - output_ph))

    # create optimizer (sgd)
    opt = tf.train.AdamOptimizer(learning_rate=1e-3).minimize(mse)

    # initialize variables
    sess.run(tf.global_variables_initializer())

    # restore the saved model after 12k iterations
    saver = tf.train.Saver()
    saver.restore(sess, 'model.ckpt')

    batch_size = 20

    result_mean_bc = []
    result_std_bc = []

    training_steps_range = [x for x in range(13000,24001,1000)]
    max_training_steps = 12000

    for training_step in range(max_training_steps):
        random_nums = [random.randint(0,len(observations)-1) for i in range(batch_size)]

        # remove temporal correlation in training by choosing random data points
        obs = [observations[i] for i in random_nums]
        out = [actions[i] for i in random_nums]

        input = np.array(obs)
        output = np.array(out)

        # run optimizer and get mse
        _, mse_run = sess.run([opt,mse], feed_dict={input_ph:input, output_ph:output})

        if (training_step+1) % 1000 == 0:
            print("ow")

            print("#debug training step: ", training_step, end=" ")
            print("mse: ", mse_run)
            saver.save(sess, 'model2.ckpt')
            _, result = test('model2.ckpt')
            print(result)
            result_mean_bc.append(np.mean(result))
            result_std_bc.append(np.std(result))

    print("#debug means: ", result_mean_bc)
    print("#debug std: ", result_std_bc)
    print("#best mean: index: ", max(result_mean_bc), result_mean_bc.index(max(result_mean_bc)))
    plt.errorbar(training_steps_range, result_mean_bc, result_std_bc, linestyle='-', marker='o')
    plt.show()


    """


    # DAgger
    # train policy and plot result (mean and std)
    # Run policy to get observations only
    # query expert policy to get correct actions
    # aggregate this dataset
    # Plot a graph for next 12k DAgger iterations


    tf.reset_default_graph()
    sess = tf.Session()

    input_ph, output_ph, output_pred = create_model(0.005)

    # restore the saved model after 12k iterations
    saver = tf.train.Saver()
    saver.restore(sess, 'model.ckpt')

    # create loss (mean squared error)
    mse = tf.reduce_mean(0.5 * tf.square(output_pred - output_ph))

    # create optimizer (sgd)
    opt = tf.train.AdamOptimizer(learning_rate=1e-3).minimize(mse)

    # initialize variables
    sess.run(tf.global_variables_initializer())

    batch_size = 20

    result_mean_da = []
    result_std_da = []

    training_steps_range = [x for x in range(13000,24001,1000)]
    max_training_steps = 12000

    print('loading and building expert policy')
    policy_fn = load_policy.load_policy(args.expert_policy_file)
    print('loaded and built')

    saver.save(sess, 'model3.ckpt')

    for training_step in range(max_training_steps):
        saver.restore(sess, 'model3.ckpt')
        random_nums = [random.randint(0,len(observations)-1) for i in range(batch_size)]

        # remove temporal correlation in training by choosing random data points
        obs = [observations[i] for i in random_nums]
        out = [actions[i] for i in random_nums]

        input = np.array(obs)
        output = np.array(out)

        # run optimizer and get mse
        _, mse_run = sess.run([opt,mse], feed_dict={input_ph:input, output_ph:output})

        num_rollouts = 50

        saver.save(sess, 'model3.ckpt')
        sess.close()

        policy_observations, _ = test('model3.ckpt',num_rollouts)


        print("#debug len obs before: ", type(observations))
        observations = np.vstack((observations, policy_observations))
        print("#debug len obs after: ", len(observations))

        print("#debug 2: ", np.array(observations[0])[None,:])
        print("#debug 3: ", type(np.array(observations[0])[None,:]))
        print("#debug 4: ", (np.array(observations[0])[None,:]).shape)
        tf.reset_default_graph()
        
        with tf.Session() as sess:
            var_names = sorted([v.name for v in tf.global_variables()])
            print('\n'.join(var_names))
            sess.run(tf.global_variables_initializer())

            expert_policy_actions = run_expert_on_observations(np.asarray(observations), policy_fn)

        #print("#debug len actions after: ", len(expert_policy_actions))
        #actions = np.vstack((actions, expert_policy_actions))

        if (training_step+1) % 1000 == 0:
            print("ow")

            print("#debug training step: ", training_step, end=" ")
            print("mse: ", mse_run)
            saver.save(sess, 'model3.ckpt')
            _, result = test('model3.ckpt')
            print(result)
            result_mean_da.append(np.mean(result))
            result_std_da.append(np.std(result))

    print("#debug means: ", result_mean_da)
    print("#debug std: ", result_std_da)
    print("#best mean: index: ", max(result_mean_da), result_mean_da.index(max(result_mean_da)))
    plt.errorbar(training_steps_range, result_mean_da, result_std_da, linestyle='-', marker='o')
    plt.show()

"""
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
        print("#debug policy_action: ", policy_fn((policy_observations[0])[None, :]))
        break
        exit()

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
if __name__ == '__main__':
    main()
