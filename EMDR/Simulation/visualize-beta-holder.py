import numpy as np
import matplotlib.pyplot as plt
from matplotlib import rc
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
    '#05348b',  # dark blue
    '#ec813b',  # orange
    '#9acdc4',  # pain blue
    '#ae1908',  # red
    '#6bb392',
    '#edc949',  
    '#b07aa1'   # purple
]

# Training sample size
n_train_values = [100, 143, 204, 291, 415, 592, 845, 1206, 1722, 2457, 3507, 5000]
# The values for beta
beta_vector = [0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0]

SCENARIO = "M1_cde"

N_REPEATS = 50
SEED_RANGE = range(N_REPEATS)

# Initialize storage arrays 
holder_matrix = np.zeros((len(n_train_values), len(beta_vector))) 

# ==========================================
# 1. Load the data
# ==========================================
for j, beta in enumerate(beta_vector):
    beta_dir = f"./Holder/{SCENARIO}/beta{beta}"
    for i, n_train in enumerate(n_train_values):
        values = []
        missing_seeds = []
        for seed in SEED_RANGE:
            file_path = f"{beta_dir}/n{n_train}s{seed}.csv"
            if not os.path.exists(file_path):
                missing_seeds.append(seed)
                continue
            try:
                df = pd.read_csv(file_path)
                # the column of Holder CSV: n_train, seed, holder_beta_{beta}
                col_name = f"holder_beta_{beta}"
                if col_name in df.columns:
                    values.append(float(df[col_name].iloc[0]))
                elif df.shape[1] >= 3:
                    values.append(float(df.iloc[0, 2]))
                else:
                    values.append(float(df.iloc[0, -1]))
            except Exception as e:
                print(f"Error reading {file_path}: {e}")

        if values:
            holder_matrix[i, j] = float(np.mean(values))
        else:
            holder_matrix[i, j] = np.nan
            print(f"Missing all seeds: beta={beta}, n={n_train}")

        if missing_seeds:
            print(f"Missing {len(missing_seeds)} seeds for beta={beta}, n={n_train}: "
                  f"{missing_seeds[:5]}{'...' if len(missing_seeds) > 5 else ''}")

# ==========================================
# 2. Plotting configuration
# ==========================================
lines = ['solid', 'solid', 'solid', 'solid', 'dashed', 'dashed', 'dashed']
marker = ['.'] * len(beta_vector) 

model_name = [r'$\beta={}$'.format(b) for b in beta_vector]

# Create a figure for the logarithm of the Holder smoothness constant
fig, ax1 = plt.subplots(1, figsize=(4.8, 3.6))
plt.subplots_adjust(top=0.95, bottom=0.15, left=0.1, right=0.95, wspace=0.8)

log_holder_matrix = np.log10(holder_matrix)

for j in range(len(beta_vector)):
    if not np.all(np.isnan(log_holder_matrix[:, j])):
        ax1.plot(n_train_values, log_holder_matrix[:, j], 
                 color=color_tuple[j % len(color_tuple)], 
                 linestyle=lines[j % len(lines)],
                 label=model_name[j], 
                 marker=marker[j % len(marker)],
                 markersize=8, 
                 linewidth=2)  

ax1.set_ylabel(r"$\log_{10}$(Input-Smoothness Proxy)", fontsize=12)
ax1.set_xlabel(r"Training Set Size $n$", fontsize=12)
ax1.set_xscale("log") 

xticks_val = [100, 291, 845, 2457, 5000]
ax1.set_xticks(xticks_val)
ax1.set_xticklabels([str(x) for x in xticks_val], fontsize=14)
ax1.tick_params(axis='y', labelsize=14)
ax1.yaxis.set_major_formatter(StrMethodFormatter('{x:.2f}'))

# Remove minor ticks on the logarithmic x-axis
ax1.xaxis.set_minor_locator(NullLocator())
ax1.xaxis.set_minor_formatter(NullFormatter())

ax1.legend(loc='upper right')


plt.savefig('/root/autodl-tmp/EMDR/Sim/picture/M1_cde/EMDR-M1-beta.png',dpi=300,bbox_inches='tight',format='png')

plt.show()