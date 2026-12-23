import numpy as np
import matplotlib.pyplot as plt
from matplotlib import rc
from numpy import genfromtxt
import pandas as pd
import os
from matplotlib.ticker import NullLocator, NullFormatter
from matplotlib.ticker import StrMethodFormatter

plt.rcParams["font.family"] = "serif"
plt.rcParams["font.serif"] = ["Times New Roman", "Times", "DejaVu Serif"]
plt.rcParams["mathtext.fontset"] = "stix"
plt.rcParams["axes.unicode_minus"] = False
plt.rc("font", size=15)
rc("text", usetex=False)

color_tuple = [
	'#ae1908',  # red
	'#ec813b',  # orange
    '#05348b',  # dark blue
	'#9acdc4',  # pain blue
    '#00FF00',  # green
    '#0000FF'   # blue
]
n_vector = [10, 13, 17, 23, 31, 42, 57, 78, 106, 145, 198, 271, 400]
fixed_m_train = 20
n_repeat = 50

# Initialize storage arrays
train_mse_matrix = np.zeros((len(n_vector),6))   
test_mse_matrix = np.zeros((len(n_vector), 6))  
lip_matrix = np.zeros((len(n_vector), 6)) 

for i, n_train in enumerate(n_vector):
	results = []
	for seed in range(n_repeat):
		try:
			data = pd.read_csv(f"./perf/n{n_train}m{fixed_m_train}s{seed}.csv", delimiter=',')
			results.append(data)
		except:
			print(f"Load Data Error: no record n={n_train}, m={fixed_m_train}, s={seed}")

	if results:
		all_results = pd.concat(results, ignore_index=True)
        
        # Compute the mean value based on the network ID
		for net_id in range(6):
			net_data = all_results[all_results['net_id'] == net_id]
			if len(net_data) > 0:
				train_mse_matrix[i, net_id] = net_data['train_loss'].mean()
				test_mse_matrix[i, net_id] = net_data['test_loss'].mean()
				lip_matrix[i, net_id] = net_data['lipschitz'].mean()
	else:
		print(f"No results found for n={n_train}, m={fixed_m_train}")
                
# Plotting style specifications
lines = [
	'solid',
	'solid',
	'solid',
	'solid',
    'dashed',
    'dashed'
]

marker=[
    'o',
	's',
    '^',
    'v',
    'D',
    'x'
]

model_name = [
    r"$L=2,\ W=50$",
    r"$L=3,\ W=100$",
    r"$L=4,\ W=200$",
    r"$L=5,\ W=400$",
    r"$L=6,\ W=600$",
    r"$L=6,\ W=800$",
]

# Create a three-panel figure for training error, test error, and the logarithm of the Lipschitz constant
fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(20, 8))
plt.subplots_adjust(top=0.95, bottom=0.15, left=0.1, right=0.95, wspace=0.2)

# Panel 1: training error as a function of sample size
for i in range(6):
	ax1.plot(n_vector, train_mse_matrix[:, i], color=color_tuple[i], linestyle=lines[i],
			 label=model_name[i], marker=marker[i])
ax1.set_ylabel(r"Training Error", fontsize=14)
ax1.set_xlabel(r"Training Set Size $n$", fontsize=14)
ax1.set_title(f"$(m={fixed_m_train})$", fontsize=14)
ax1.yaxis.set_major_formatter(StrMethodFormatter('{x:.2f}'))

ax1.legend(loc='upper right')

# Panel 2: test error as a function of sample size
for i in range(6):
	ax2.plot(n_vector, test_mse_matrix[:, i], color=color_tuple[i], linestyle=lines[i],
			 label=model_name[i], marker=marker[i])
ax2.set_ylabel(r"Test Error", fontsize=14)
ax2.set_xlabel(r"Training Set Size $n$", fontsize=14)
ax2.set_title(f"$(m={fixed_m_train})$", fontsize=14)
ax2.yaxis.set_major_formatter(StrMethodFormatter('{x:.2f}'))

ax2.legend(loc='upper right')

# Panel 3: base-10 logarithm of the Lipschitz constant as a function of sample size
log_lip = np.log10(lip_matrix)
for i in range(6):
	ax3.plot(n_vector, log_lip[:, i], color=color_tuple[i], linestyle=lines[i],
			 label=model_name[i], marker=marker[i])
ax3.set_ylabel(r"$\log_{10}(\prod_{l=1}^L \|\mathbf{W}_l\|_2)$", fontsize=14)
ax3.set_xlabel(r"Training Set Size $n$", fontsize=14)
ax3.set_title(f"$(m={fixed_m_train})$", fontsize=14)
ax3.yaxis.set_major_formatter(StrMethodFormatter('{x:.2f}'))

ax3.set_xscale("log")
ax3.set_xlim([8, 420])
ax3.set_xticks([10, 31, 106, 400], ['10', '31', '106', '400'], fontsize=14)

# Remove minor ticks on the logarithmic x-axis
ax3.xaxis.set_minor_locator(NullLocator())
ax3.xaxis.set_minor_formatter(NullFormatter())

ax3.legend(loc='upper right')


plt.savefig('/root/autodl-tmp/DRRM/Simulation/CaseS1/picture/DRRM-CaseS1.png',dpi=300,bbox_inches='tight',format='png')

plt.show()

