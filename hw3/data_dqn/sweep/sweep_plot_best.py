import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import matplotlib.ticker as ticker
cols_with_update_freq = ['timestep', 'mean_reward', 'best_mean_reward', 'episodes_till_now', 'exploration_epsilon', 'learning_rate', 'time', 'target_updates', 'target_update_freq']
cols_with_update_no = cols_with_update_freq[:-1]
cols_default = cols_with_update_no[:-1]

update_freq = [10,20,25,30,35]
filenames = ['0f','da','c7','95','c1']
for i,j in enumerate(filenames):
	filenames[i] = str(update_freq[i])+'/log_'+j+'.txt'

data = [pd.read_csv(x, sep='\t', lineterminator='\n', names=cols_with_update_freq) for x in filenames[1:]]
data = [pd.read_csv(filenames[0], sep='\t', lineterminator='\n', names=cols_with_update_no)] + data
data = data + [pd.read_csv('default/log_de.txt', sep='\t', lineterminator='\n', names=cols_default)]
data = data + [pd.read_csv('default 25/log_b5.txt', sep='\t', lineterminator='\n', names=cols_with_update_freq)]

fig, ax = plt.subplots()
for i in data:
	ax.plot(i['timestep'], i['best_mean_reward'])

start, end = ax.get_xlim()
ax.xaxis.set_ticks(np.arange(start, end, 500000))

plt.ticklabel_format(style='sci', axis='x', scilimits=(6,6))
plt.xlabel('number of timesteps')
plt.ylabel('best mean reward (100 episodes)')
plt.title('Variation of best mean reward with target update frequency when using polyak averaging (exponential decay running average)\n (Polyak set to 0.995)')


legend = [x for x in update_freq]
legend = ['target_update_freq_'+str(x) for x in legend]
legend.append('defaults without polyak averaging target_update_freq_10000') 
legend.append('defaults without polyak averaging target_update_freq_25') 
plt.legend(legend)
plt.show()
