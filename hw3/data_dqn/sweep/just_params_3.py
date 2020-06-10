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


y_data = [i['mean_reward'] for i in data]
for i, j in enumerate(y_data):
	temp = [j[x] for x in range(392,395)]
	y_data[i] = np.mean(temp)

x_data = [i['target_update_freq'][394] for i in data[1:]]
x_data = [10] + x_data

fig, ax = plt.subplots()
ax.plot(x_data, y_data)

plt.xlabel('target update frequency')
plt.ylabel('mean reward (last 300 episodes)')
plt.title('Parameter sweep for Target network update with polyak averaging \n (Polyak set to 0.995)')

#legend = [x for x in update_freq]
#legend = ['target_update_freq_'+str(x) for x in legend]
#legend.append('defaults without polyak averaging target_update_freq_10000') 
#plt.legend(legend)
plt.show()
