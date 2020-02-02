import tensorflow as tf
import numpy as np

a = np.asarray([[1,2],[3,4]], dtype=np.float32)
b = np.asarray([[9,9],[7,7]], dtype=np.float32)

a_t = tf.get_variable('a_t', dtype=tf.float32, initializer=tf.constant(a))
b_t = tf.get_variable('b_t', dtype=tf.float32, initializer=tf.constant(b))

g = tf.square(a-b)
g1 = tf.reduce_sum(g, axis=1)

with tf.Session() as sess:
	sess.run(tf.global_variables_initializer())
	print(sess.run(g))
	print(sess.run(g1))
