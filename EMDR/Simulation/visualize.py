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
	'#ae1908'
]
n_train_values = [100, 143, 204, 291, 415, 592, 845, 1206, 1722, 2457, 3507, 5000]
n_repeat = 50

# Initialize the storage matrices
train_mse_matrix = np.zeros((len(n_train_values),1))   
test_mse_matrix = np.zeros((len(n_train_values), 1))  
lip_matrix = np.zeros((len(n_train_values), 1))

for i, n in enumerate(n_train_values):
    train_vals, test_vals, lip_vals = [], [], []

    for s in range(n_repeat):
        file_path = f"./perf/M1_cde/n{n}s{s}.csv"
        if not os.path.exists(file_path):
            print(f"File not found: {file_path}")
            continue

        df = pd.read_csv(file_path)
        train_vals.append(df['train_error_cpc'].mean())
        test_vals.append(df['test_error_cpc'].mean())
        lip_vals.append(df['lipschitz upper bound'].mean())

    train_mse_matrix[i, 0] = np.mean(train_vals) if train_vals else np.nan
    test_mse_matrix[i, 0]  = np.mean(test_vals)  if test_vals  else np.nan
    lip_matrix[i, 0]       = np.mean(lip_vals)   if lip_vals   else np.nan
            
            
# === Plotting configuration ===
lines = ['solid']
marker = ['o']
model_name = ['MDR']



# Create a three-panel figure for training error, test error, and the logarithm of the Lipschitz constant
fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(20, 8))
plt.subplots_adjust(top=0.95, bottom=0.15, left=0.1, right=0.95, wspace=0.2)

# Panel 1: training error as a function of sample size
for i in range(1):
	ax1.plot(n_train_values, train_mse_matrix[:, i], color=color_tuple[i], linestyle=lines[i],
			 label=model_name[i], marker=marker[i])
ax1.set_ylabel(r"Training Error", fontsize=14)
ax1.set_xlabel(r"Training Set Size $n$", fontsize=14)
ax1.yaxis.set_major_formatter(StrMethodFormatter('{x:.2f}'))

ax1.legend(loc='upper right')


# Panel 2: test error as a function of sample size
for i in range(1):
	ax2.plot(n_train_values, test_mse_matrix[:, i], color=color_tuple[i], linestyle=lines[i],
			 label=model_name[i], marker=marker[i])
ax2.set_ylabel(r"Test Error", fontsize=14)
ax2.set_xlabel(r"Training Set Size $n$", fontsize=14)
ax2.yaxis.set_major_formatter(StrMethodFormatter('{x:.2f}'))

ax2.legend(loc='upper right')

# Panel 3: base-10 logarithm of the Lipschitz constant as a function of sample size
log_lip = np.log10(lip_matrix)
for i in range(1):
	ax3.plot(n_train_values, log_lip[:, i], color=color_tuple[i], linestyle=lines[i],
			 label=model_name[i], marker=marker[i])
ax3.set_ylabel(r"$\log_{10}(\prod_{l=1}^L \|\mathbf{W}_l\|_2)$", fontsize=14)
ax3.set_xlabel(r"Training Set Size", fontsize=14)

ax3.set_yscale("linear")
ax3.set_xscale("log")
ax3.set_xlim([80, 5200])
ax3.set_xticks([100, 291, 845, 2457, 5000], ['100', '291', '845', '2457', '5000'], fontsize=14)
ax3.yaxis.set_major_formatter(StrMethodFormatter('{x:.2f}'))

# Remove minor ticks on the logarithmic x-axis
ax3.xaxis.set_minor_locator(NullLocator())
ax3.xaxis.set_minor_formatter(NullFormatter())

ax3.legend(loc='upper right')


plt.savefig('/root/autodl-tmp/EMDR/Sim/picture/M1_cde/EMDR-M1.png',dpi=300,bbox_inches='tight',format='png')

plt.show()



