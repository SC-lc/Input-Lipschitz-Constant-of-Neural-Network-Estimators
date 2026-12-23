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
sample_size = [100, 118, 139, 164, 193, 228, 268, 316, 373, 439, 518, 611, 720, 849, 1000]
n_repeat = 50


# Initialize storage arrays
train_mse_matrix = np.zeros((len(sample_size),1))   
test_mse_matrix = np.zeros((len(sample_size), 1))  
lip_matrix = np.zeros((len(sample_size), 1)) 


# ==========================================
# 1. Load the data (4-column long format)
# ==========================================
for i, n in enumerate(sample_size):
    results_train = []
    results_test = []
    results_lip = []

    for rep in range(1, n_repeat + 1):
        try:
            file_path = f"./perf/n{n}s{rep}.csv"
            if not os.path.exists(file_path):
                print(f"File not found: n={n}, rep={rep}")
                results_train.append([np.nan])
                results_test.append([np.nan])
                results_lip.append([np.nan])
                continue

            df = pd.read_csv(file_path)

            # Normalize column names for robust lookup (case/whitespace tolerant).
            cols = {str(c).strip().lower(): c for c in df.columns}

            if 'train_error' not in cols or 'test_error' not in cols:
                print(f"Missing train_error/test_error in {file_path}: {list(df.columns)}")
                results_train.append([np.nan])
                results_test.append([np.nan])
                results_lip.append([np.nan])
                continue

            # Accept both 'lipschitz' and the RDNN-style 'lipschitz upper bound'.
            lip_col = cols.get('lipschitz') or cols.get('lipschitz upper bound')
            if lip_col is None:
                print(f"Missing lipschitz column in {file_path}: {list(df.columns)}")
                results_train.append([np.nan])
                results_test.append([np.nan])
                results_lip.append([np.nan])
                continue

            results_train.append([float(df[cols['train_error']].iloc[0])])
            results_test.append([float(df[cols['test_error']].iloc[0])])
            results_lip.append([float(df[lip_col].iloc[0])])
                
        except Exception as e:
            print(f"Error loading n={n}, rep={rep}: {str(e)}")
            results_train.append([np.nan])
            results_test.append([np.nan])
            results_lip.append([np.nan])
    
    results_train_array = np.array(results_train)  
    results_test_array = np.array(results_test)    
    results_lip_array = np.array(results_lip)     
    
    if len(results_train_array) > 0:
        train_mse_matrix[i, 0] = np.nanmean(results_train_array[:, 0])  
        
        test_mse_matrix[i, 0] = np.nanmean(results_test_array[:, 0])    
        
        lip_matrix[i, 0] = np.nanmean(results_lip_array[:, 0])         
        

# Plotting style specifications
lines = [
	'solid'
]

marker=[
    'o'
]

model_name = ['DFR']

# Create a three-panel figure for training error, test error, and the logarithm of the Lipschitz constant
fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(20, 8))
plt.subplots_adjust(top=0.95, bottom=0.15, left=0.1, right=0.95, wspace=0.2)

# Panel 1: training error as a function of sample size
for i in range(1):
	ax1.plot(sample_size, train_mse_matrix[:, i], color=color_tuple[i], linestyle=lines[i],
			 label=model_name[i], marker=marker[i])
ax1.set_ylabel(r"Training Error", fontsize=14)
ax1.set_xlabel(r"Training Set Size $n$", fontsize=14)
ax1.yaxis.set_major_formatter(StrMethodFormatter('{x:.2f}'))

ax1.legend(loc='upper right')

# Panel 2: test error as a function of sample size
for i in range(1):
	ax2.plot(sample_size, test_mse_matrix[:, i], color=color_tuple[i], linestyle=lines[i],
			 label=model_name[i], marker=marker[i])
ax2.set_ylabel(r"Test Error", fontsize=14)
ax2.set_xlabel(r"Training Set Size $n$", fontsize=14)
ax2.yaxis.set_major_formatter(StrMethodFormatter('{x:.2f}'))

ax2.legend(loc='upper right')

# Panel 3: base-10 logarithm of the Lipschitz constant as a function of sample size
log_lip = np.log10(lip_matrix)
for i in range(1):
	ax3.plot(sample_size, log_lip[:, i], color=color_tuple[i], linestyle=lines[i],
			 label=model_name[i], marker=marker[i])
ax3.set_ylabel(r"$\log_{10}(\prod_{l=1}^L \|\mathbf{W}_l\|_2)$", fontsize=14)
ax3.set_xlabel(r"Training Set Size", fontsize=14)
ax3.set_yscale("linear")
ax3.set_xscale("log")
ax3.set_xlim([80, 1200])
ax3.set_xticks([100, 193, 373, 720, 1000], ['100', '193', '373', '720', '1000'], fontsize=14)
ax3.yaxis.set_major_formatter(StrMethodFormatter('{x:.2f}'))

# Remove minor ticks on the logarithmic x-axis
ax3.xaxis.set_minor_locator(NullLocator())
ax3.xaxis.set_minor_formatter(NullFormatter())

ax3.legend(loc='upper right')


plt.savefig('/root/autodl-tmp/DFR/picture/DFR.png',dpi=300,bbox_inches='tight',format='png')

plt.show()



