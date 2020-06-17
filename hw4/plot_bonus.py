import os
import argparse

import matplotlib.pyplot as plt
import matplotlib.cm as cm
import pandas


parser = argparse.ArgumentParser()
exps=['cem with alpha 1', 'cem with alpha 0.8', 'random shooting (default)'] 
filenames = ['HalfCheetah_q3_16-06-2020_22-42-38_alpha_1', 'HalfCheetah_q3_17-06-2020_00-35-02_alpha_0.8','HalfCheetah_q3_17-06-2020_13-59-11']
f, ax = plt.subplots(1, 1)
for i, exp in enumerate(filenames):
    log_fname = os.path.join('data_mbrl/extra/', exp, 'log.csv')
    csv = pandas.read_csv(log_fname)

    color = cm.viridis(i / float(len(exps)))
    ax.plot(csv['Itr'], csv['ReturnAvg'], color=color, label=exp)
    ax.fill_between(csv['Itr'], csv['ReturnAvg'] - csv['ReturnStd'], csv['ReturnAvg'] + csv['ReturnStd'],
                    color=color, alpha=0.2)

ax.legend(exps)
ax.set_xlabel('Iteration')
ax.set_ylabel('Return')

plt.show()
