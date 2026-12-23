import numpy as np
import matplotlib.pyplot as plt
from matplotlib import rc
from numpy import genfromtxt
import pandas as pd
from matplotlib.ticker import NullLocator, NullFormatter
from matplotlib.ticker import StrMethodFormatter

plt.rcParams["font.family"] = "serif"
plt.rcParams["font.serif"] = ["Times New Roman", "Times", "DejaVu Serif"]
plt.rcParams["mathtext.fontset"] = "stix"
plt.rcParams["axes.unicode_minus"] = False
plt.rc("font", size=15)
rc("text", usetex=False)

color_tuple = [
	'#ae1908' # red
]
cand_n = [10, 13,17,23, 30, 39, 51, 67, 88, 116, 152, 200]
n_repeat = 50

# Initialize storage arrays
train_mse_matrix = np.zeros((len(cand_n), 1))   
test_mse_matrix = np.zeros((len(cand_n), 1)) 
lip_matrix = np.zeros((len(cand_n), 1))  

for i, n in enumerate(cand_n):
    train_huber_list = []
    train_const_list = []
    test_list = []
    lip_list = []
    for repeat in range(1, n_repeat + 1):
        file_path = f"./perf/n{n}s{repeat}.csv"
        try:
            df = pd.read_csv(file_path)
            train_huber_list.append(df['train_huber_err'].iloc[0])
            train_const_list.append(df['train_const_err'].iloc[0])
            test_list.append(df['test_error'].iloc[0])
            lip_list.append(df['lipschitz'].iloc[0])
        except Exception as e:
            print(f"Load Data Error: n={n}, s={repeat} - {e}")

    if train_huber_list:
        train_mse_matrix[i, 0] = np.mean(train_huber_list) / np.mean(train_const_list)
        test_mse_matrix[i, 0] = np.mean(test_list)
        lip_matrix[i, 0] = np.mean(lip_list)
    else:
        print(f"Warning: no data for n={n}")


# Plotting style specifications
lines = ['solid']
model_name = ['RDNN']
marker = ['o']

# Create a three-panel figure for training error, test error, and the logarithm of the Lipschitz constant
fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(20, 8))
plt.subplots_adjust(top=0.95, bottom=0.15, left=0.1, right=0.95, wspace=0.2)

# Panel 1: training error as a function of sample size
for i in range(1):
	ax1.plot(cand_n, train_mse_matrix[:, i], color=color_tuple[i], linestyle=lines[i],
			 label=model_name[i], marker=marker[i])
ax1.set_ylabel(r"Training Error", fontsize=14)
ax1.set_xlabel(r"Training Set Size $n$", fontsize=14)
ax1.set_yscale("linear")
ax1.set_xlim([5, 210])
ax1.yaxis.set_major_formatter(StrMethodFormatter('{x:.2f}'))

ax1.legend(loc='upper right')

# Panel 2: test error as a function of sample size
for i in range(1):
	ax2.plot(cand_n, test_mse_matrix[:, i], color=color_tuple[i], linestyle=lines[i],
			 label=model_name[i], marker=marker[i])
ax2.set_ylabel(r"Test Error", fontsize=14)
ax2.set_xlabel(r"Training Set Size $n$", fontsize=14)
ax2.set_yscale("linear")
ax2.set_xlim([5, 210])
ax2.yaxis.set_major_formatter(StrMethodFormatter('{x:.2f}'))

ax2.legend(loc='upper right')

# Panel 3: base-10 logarithm of the Lipschitz constant as a function of sample size
log_lip = np.log10(lip_matrix)
for i in range(1):
	ax3.plot(cand_n, log_lip[:, i], color=color_tuple[i], linestyle=lines[i],
			 label=model_name[i], marker=marker[i])
ax3.set_ylabel(r"$\log_{10}(\prod_{l=1}^L \|\mathbf{W}_l\|_2)$", fontsize=14)
ax3.set_xlabel(r"Training Set Size $n$", fontsize=14)
ax3.set_yscale("linear")
ax3.set_xscale("log")

ax3.set_xlim([8, 210])
ax3.set_xticks([10, 23, 51, 116, 200], ['10', '23', '51', '116', '200'], fontsize=14)
ax3.yaxis.set_major_formatter(StrMethodFormatter('{x:.2f}'))

# Remove minor ticks on the logarithmic x-axis
ax3.xaxis.set_minor_locator(NullLocator())
ax3.xaxis.set_minor_formatter(NullFormatter())

ax3.legend(loc='upper right')

plt.savefig('/root/autodl-tmp/RDNN/picture/RDNN.png',dpi=300,bbox_inches='tight',format='png')

plt.show()