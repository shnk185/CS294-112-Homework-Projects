import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import matplotlib.ticker as ticker

cols = ['timestep', 'mean_reward', 'best_mean_reward', 'episodes_till_now', 'exploration_epsilon', 'learning_rate', 'time']
data_vanilla = pd.read_csv('vanilla.txt', sep='\t', lineterminator='\n', names=cols)
#ax.flat.xaxis.set_major_locator(plt.MaxNLocator(8))

cols2 = ['timestep', 'mean_reward', 'best_mean_reward']
data_double = pd.read_csv('double.txt', sep='\t', lineterminator='\n', names=cols2)

m = max(len(data_vanilla), len(data_double))
print(data_vanilla['timestep'][453])
data_vanilla, data_double = data_vanilla[:m], data_double[:m]

fig, ax = plt.subplots()
ax.plot(data_vanilla['timestep'], data_vanilla['mean_reward'])
ax.plot(data_vanilla['timestep'], data_vanilla['best_mean_reward'])

start, end = ax.get_xlim()
ax.xaxis.set_ticks(np.arange(start, end, 500000))
#ax.xaxis.set_major_formatter(ticker.FormatStrFormatter('%0.1f'))
plt.ticklabel_format(style='sci', axis='x', scilimits=(6,6))
plt.legend(['mean reward vanilla dqn','best mean reward vanilla dqn'])
plt.show()
