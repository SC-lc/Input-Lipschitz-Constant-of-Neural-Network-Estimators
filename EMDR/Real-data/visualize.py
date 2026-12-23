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
n_train_values = [10, 13, 16, 21, 27, 35, 44, 57, 73, 94, 120, 154, 197, 253, 324]
num_rep = 50

# Initialize storage arrays
train_mse_matrix = np.zeros((len(n_train_values),1)) 
test_mse_matrix = np.zeros((len(n_train_values), 1))  
lip_matrix = np.zeros((len(n_train_values), 1)) 

# ================= Load the data =================
for i, n in enumerate(n_train_values):
    rep_train_errs = []
    rep_test_errs = []
    rep_lips = []
    
    for rep in range(num_rep):
        try:
            file_path = f"./perf/n{n}rep{rep}.csv"
            
            if os.path.exists(file_path):
                df = pd.read_csv(file_path)
                
                if not df.empty:
                    rep_train_errs.append(df['train_error'].iloc[0])
                    rep_test_errs.append(df['test_error'].iloc[0])
                    rep_lips.append(df['Lipschitz'].iloc[0])
            else:
                if rep == 0: 
                    print(f"  Warning: File not found {file_path}")
                
        except Exception as e:
            print(f"  Error reading n={n} rep={rep}: {str(e)}")

    if len(rep_train_errs) > 0:
        train_mse_matrix[i, 0] = np.mean(rep_train_errs)
        test_mse_matrix[i, 0] = np.mean(rep_test_errs)
        lip_matrix[i, 0] = np.mean(rep_lips)
        print(f"n={n}: Loaded {len(rep_train_errs)} reps. Avg Test Error={test_mse_matrix[i, 0]:.4f}")
    else:
        print(f"n={n}: No data found.")
        train_mse_matrix[i, 0] = np.nan
        test_mse_matrix[i, 0] = np.nan
        lip_matrix[i, 0] = np.nan


# === Plotting style specifications ===
lines = ['solid']
marker = ['o']
model_name = ['EMDR']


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
ax3.set_xlabel(r"Training Set Size $n$", fontsize=14)

ax3.set_yscale("linear")
ax3.set_xscale("log")
ax3.set_xlim([8, 350])
ax3.set_xticks([10, 27, 73, 197, 324], ['10', '27', '73', '197', '324'], fontsize=14)
ax3.yaxis.set_major_formatter(StrMethodFormatter('{x:.2f}'))

# Remove minor ticks on the logarithmic x-axis
ax3.xaxis.set_minor_locator(NullLocator())
ax3.xaxis.set_minor_formatter(NullFormatter())

ax3.legend(loc='upper right')

plt.savefig('/root/autodl-tmp/EMDR/Real Data/EMDR-BostonHousing.png',dpi=300,bbox_inches='tight',format='png')

plt.show()

