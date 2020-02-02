import os
os.environ['TF_CPP_MIN_LOG_LEVEL']='2'
import time
import argparse

import numpy as np
import tensorflow as tf
from math import ceil
from random import randint
import matplotlib.pyplot as plt

import utils
import load_policy


class ImitationLearning(object):

    def __init__(self, agent, mode, method):
        self.lr = 0.5e-3
        self.gstep = tf.get_variable('gstep', dtype=tf.int32, initializer=tf.constant(0))
        self.batch_size = 20
        self.skip_step = 2000   # to print loss at regular intervals
        self.agent = agent  # used to select the network architecture
        self.neurons = {'Walker2d-v2':89, 'HalfCheetah-v2':89, 'Reacher-v2':93,
                        'Hopper-v2':93, 'Humanoid-v2':24, 'Ant-v2':57}
        self.agent_neurons = self.neurons[agent] # select the number of nodes in each hidden layer
        self.mode = mode    # to change dropout rate
        self.method = method    # choose between dAgger and BehavioralCloning
        self.dropout = {'train':0.005, 'test':0}
        self.mode_dropout = self.dropout[self.mode]

    def _get_data(self):
        """
        Defines data to be used
        While training tf.Data is used
        while testing placeholders are used for mujoco
        Selects appropriate dataset according to which method is used
        """
        # use tf.data when training
        if self.mode == 'train':
            with tf.name_scope('data'):
                train_data = utils.get_data(self.agent, 1, self.batch_size, self.method)

                iterator = tf.data.Iterator.from_structure(train_data.output_types,
                                                    train_data.output_shapes)
                self.input, self.output = iterator.get_next() # input shape and output shape is (,dim)

                self.train_init = iterator.make_initializer(train_data)

                # save input and output shapes
                self.input_len = self.input.get_shape()[1]
                self.output_len = self.output.get_shape()[1]

        # use placeholders when testing
        elif self.mode == 'test':
            self.input = tf.placeholder(dtype=tf.float32, shape=[None, self.input_len])
            self.output = tf.placeholder(dtype=tf.float32, shape=[None, self.output_len])

    def _inference(self):
        """
        Defines inference part of the network
        Architecture used is a simple neural net
        with 2 hidden layers having 'agent_neurons' no of
        hidden nodes
        """
        with tf.name_scope('inference'):
            dense0 = utils.dense(self.input, self.input_len,
                                self.agent_neurons, 0, 'dense0')
            relu0 = tf.nn.relu(dense0)
            dropout0 = tf.nn.dropout(relu0, rate=self.mode_dropout) # shape (batch, neurs)

            dense1 = utils.dense(dropout0, self.agent_neurons, self.agent_neurons,
                                1, 'dense1')
            relu1 = tf.nn.relu(dense1)
            dropout1 = tf.nn.dropout(relu1, rate=self.mode_dropout) # shape (batch, neurs)

            self.dense2 = utils.dense(dropout1, self.agent_neurons, self.output_len,
                                2, 'dense2')    # shape (batch, output_dim)

    def _loss(self):
        """
        Defines loss to be used
        Squared L2 Norm is used as loss
        """
        with tf.name_scope('loss'):
            self.loss = tf.reduce_mean(tf.reduce_sum(tf.square(self.dense2 - self.output), axis=1))

    def _optimize(self):
        """ Defines the optimizer """
        with tf.variable_scope('optimizer', reuse=tf.AUTO_REUSE) as scope:
            self.opt = tf.train.AdamOptimizer(self.lr).minimize(self.loss,
                                                            global_step=self.gstep)

    def _summary(self):
        """ Defines summary to visualize in tensorboard """
        with tf.name_scope('summaries'):
            tf.summary.scalar('loss', self.loss)
            self.summary_op = tf.summary.merge_all()

    def build(self):
        """ Builds the network """
        self._get_data()
        self._inference()
        self._loss()
        self._optimize()
        self._summary()

    def train_one_epoch(self, sess, saver, init, writer, epoch, step):
        start_time = time.time()
        sess.run(init)
        total_loss = 0
        n_batches = 0

        try:
            while True:
                _, l, s = sess.run([self.opt, self.loss, self.summary_op])
                writer.add_summary(s, global_step=step)

                # print loss at regular intervals
                if (step + 1) % self.skip_step == 0:
                    print('Loss at step {0}: {1}'.format(step, l))

                step += 1
                total_loss += l
                n_batches += 1

        except tf.errors.OutOfRangeError:
            pass

        print("#debug n_batches: ", n_batches)
        saver.save(sess, 'checkpoints/walk/walk', step)
        print('Average loss at epoch {0}:{1}'.format(epoch, total_loss/n_batches))
        print('Took: {0} seconds'.format(time.time() - start_time))

        return step


    def train(self, n_epochs):
        utils.safe_mkdir('checkpoints')
        utils.safe_mkdir('checkpoints/walk')
        writer = tf.summary.FileWriter('./graphs/walk', tf.get_default_graph())

        with tf.Session() as sess:
            sess.run(tf.global_variables_initializer())
            saver = tf.train.Saver()

            ckpt = tf.train.get_checkpoint_state(os.path.dirname('checkpoints/walk/checkpoint'))
            if ckpt and ckpt.model_checkpoint_path:
                saver.restore(sess, ckpt.model_checkpoint_path)

            step = self.gstep.eval()

            for epoch in range(n_epochs):
                step = self.train_one_epoch(sess, saver, self.train_init, writer, epoch, step)

        writer.close()

    def test(self, args_dataset, n_rollouts):
        """
        Defines the testing of the trained policy
        Need to change the mode so that placeholders are used for input
        and dropout is set to zero for inference
        """
        # as in testing mode, need only 2 stages
        self.mode = 'test'
        self._get_data()
        self._inference()

        with tf.Session() as sess:
            saver = tf.train.Saver()
            ckpt = tf.train.get_checkpoint_state(os.path.dirname('checkpoints/walk/checkpoint'))
            if ckpt and ckpt.model_checkpoint_path:
                saver.restore(sess, ckpt.model_checkpoint_path)

            import gym
            env = gym.make(args_dataset)
            max_steps = env.spec.timestep_limit
            policy_observations = []

            returns =[]

            for i in range(n_rollouts):
                obs = env.reset()

                done = False
                totalr = 0.
                steps = 0

                while not done:

                    action = sess.run([self.dense2], feed_dict={self.input: obs[None, :]})
                    obs, r, done, _ = env.step(np.asarray(action))
                    policy_observations.append(obs)
                    totalr += r
                    steps += 1

                    if steps >= max_steps:
                        break

                if i % 20 == 0:
                    print("#debug iter i: ", i)
                returns.append(totalr)

            return policy_observations, returns, env.spec.timestep_limit


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('dataset', metavar='d', type=str,
                        help='dataset to train on')
    parser.add_argument('question', metavar='q', type=str,
                        help='question to solve')
    args = parser.parse_args()

    if args.question in ['s2q2', 's2q3']:
        model = ImitationLearning(args.dataset, 'train', 'BehavioralCloning')
        model.build()
        print("#debug model built!")

    if args.question == 's2q2':
        model.train(60)
        result_mean=[]
        result_std=[]

        _, result, _ = model.test(args.dataset, n_rollouts=300)
        result_mean = np.mean(result)
        result_std = np.std(result)

        print("#debug means: ", result_mean)
        print("#debug std: ", result_std)
        print("#best: {} index: {}".format(max(result), result.index(max(result))))

    if args.question == 's2q3':
        means = []
        stds = []
        n_rollouts = 100
        for i in range(1,100):
            model.train(1)
            result_mean =[]
            result_std= []

            _, result, _ = model.test(args.dataset, n_rollouts)

            result_mean = np.mean(result)
            result_std = np.std(result)
            print("Average Reward at epoch {}: {}".format(i, result_mean))
            print("Standard Deviation at epoch {}: {}".format(i,result_std))
            print("#best: {} index: {}".format(max(result), result.index(max(result))))

            means.append(result_mean)
            stds.append(result_std)

        plt.errorbar([x for x in range(1,100)], means, stds, linestyle='-', marker='o')
        plt.xlabel("Training epochs")
        plt.ylabel("Reward (mean of {} rollouts)".format(n_rollouts))
        plt.title("Variation of Reward with training epochs \n for {}".format(args.dataset))
        plt.show()

    if args.question == 's3q1':
        model = ImitationLearning(args.dataset, 'train', 'DAgger')
        model.build()
        print("#debug model built!")

        test_epochs = 40
        n_rollouts = 100
        means =[]
        stds = []
        for i in range(1,test_epochs):
            model.train(1)

            observations, result, max_steps = model.test(args.dataset, n_rollouts)
            result_mean = np.mean(result)
            result_std = np.std(result)

            print("Lowest Reward: ", np.amin(result))
            print("Average Reward at epoch {}: {}".format(i, result_mean))
            print("Standard Deviation at epoch {}: {}".format(i,result_std))
            print("#best: {} index: {}".format(max(result), result.index(max(result))))

            means.append(result_mean)
            stds.append(result_std)

            indices = [randint(0,len(observations)-1) for x in range(0,len(observations)//10)]
            # augment the data
            utils.augment_data([observations[x] for x in indices], args.dataset)

            # reset the graph and rebuild the model
            tf.reset_default_graph()
            model = ImitationLearning(args.dataset, 'train', 'DAgger')
            model.build()

        plt.errorbar([x for x in range(1,test_epochs)], means, stds, linestyle='-', marker='o')
        plt.xlabel("Training epochs")
        plt.ylabel("Reward (mean of {} rollouts)".format(n_rollouts))
        plt.title("Variation of Reward with training epochs \n for {}".format(args.dataset))

        print("#debug DAgger Done")

        # delete the trained weights
        import shutil
        shutil.rmtree('graphs')
        shutil.rmtree('checkpoints')

        tf.reset_default_graph()
        model = ImitationLearning(args.dataset, 'train', 'BehavioralCloning')
        model.build()
        print("#debug model built!")

        means = []
        stds = []
        for i in range(1,test_epochs):
            model.train(1)

            _, result, _ = model.test(args.dataset, n_rollouts)

            result_mean = np.mean(result)
            result_std = np.std(result)
            print("Average Reward at epoch {}: {}".format(i, result_mean))
            print("Standard Deviation at epoch {}: {}".format(i,result_std))
            print("#best: {} index: {}".format(max(result), result.index(max(result))))

            means.append(result_mean)
            stds.append(result_std)

        plt.errorbar([x for x in range(1,test_epochs)], means, stds, linestyle='-', marker='o')
        print("#debug behavioral cloning done")

        import tf_util
        print('loading and building expert policy')
        policy_fn = load_policy.load_policy(os.path.join('experts', args.dataset + '.pkl'))
        print('loaded and built')

        # tensorflow session started
        with tf.Session():
            # initialize any new variables
            tf_util.initialize()

            # import gym, make env and set max timesteps (supplied or from spec)
            import gym
            env = gym.make(args.dataset)
            max_steps = env.spec.timestep_limit

            means = []
            stds = []
            # repeat for num_rollouts
            for i in range(test_epochs-1):
                returns = []
                for i in range(1):

                    print('iter', i)
                    # reset env at start of rollout
                    obs = env.reset() # numpy ndarrray of shape (dim,)

                    done = False
                    totalr = 0.
                    steps = 0

                    # acc to env or max timesteps
                    while not done:
                        action = policy_fn(obs[None,:]) # numpy ndarray of shape (1, dim2) or (?, dim2)

                        # run the action chosen by expert policy in env
                        obs, r, done, _ = env.step(action)

                        totalr += r
                        steps += 1

                        if steps % 100 == 0: print("%i/%i"%(steps, max_steps))
                        if steps >= max_steps:
                            break

                    returns.append(totalr)
                stds.append(np.std(returns))
                means.append(np.mean(returns))

        plt.errorbar([x for x in range(1,test_epochs)], means, stds, linestyle='-', marker='o')
        plt.legend(['DAgger', 'Behavioral Cloning', 'Expert Policy'], loc='upper left')
        plt.show()
