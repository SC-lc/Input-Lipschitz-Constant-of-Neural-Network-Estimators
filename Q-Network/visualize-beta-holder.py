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
    '#05348b',  # dark blue
    '#ec813b',  # orange
    '#9acdc4',  # pain blue
    '#ae1908',  # red
    '#6bb392',
    '#edc949',  
    '#b07aa1'  # purple
]

# Training sample sizes
n_vector = [100, 152, 231, 351, 534, 811, 1233, 1874, 2848, 4329, 6579, 10000]
n_repeat = 50

# The values for beta
beta_vector = [0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0]

# Initialize storage arrays
holder_matrix = np.zeros((len(n_vector), len(beta_vector)))

# ==========================================
# 1. Load the data
# ==========================================
for j, beta in enumerate(beta_vector):

    for i, n_train in enumerate(n_vector):
        results = []
        successful_reads = 0

        for seed in range(1, n_repeat + 1):
            file_path = f"./Holder/Scenario1/beta{beta}/n{n_train}s{seed}.csv"
            try:
                data = pd.read_csv(file_path)

                if len(data.columns) >= 3:
                    if 'Holder_constant' in data.columns:
                        value = data['Holder_constant'].iloc[0]
                    else:
                        value = data.iloc[0, 2]

                    results.append(value)
                    successful_reads += 1
                else:
                    print(f"  Warning: {file_path} the column is not enough: {len(data.columns)}")

            except Exception as e:
                print(f"Load {file_path} error: {str(e)}")

        # Compute the mean value
        if results:
            holder_matrix[i, j] = np.mean(results)
        else:
            holder_matrix[i, j] = np.nan
            print(f"  n={n_train:5d}: Warning-no valid data")

# ==========================================
# 2. Plotting style specifications
# ==========================================
lines = ['solid', 'solid', 'solid', 'solid', 'dashed', 'dashed', 'dashed'] 
marker = ['.'] * len(beta_vector)

model_name = [r'$\beta={}$'.format(b) for b in beta_vector]

# Create a figure for the logarithm of the Holder smoothness constant
fig, ax1 = plt.subplots(1, figsize=(4.8, 3.6))
plt.subplots_adjust(top=0.95, bottom=0.15, left=0.1, right=0.95, wspace=0.8)

log_holder_matrix = np.log10(holder_matrix)

handles = []
labels = []

for j in range(len(beta_vector)):
    valid_indices = ~np.isnan(log_holder_matrix[:, j])

    if np.any(valid_indices):
        valid_n = np.array(n_vector)[valid_indices]
        valid_data = log_holder_matrix[valid_indices, j]

        line = ax1.plot(valid_n, valid_data,
                        color=color_tuple[j % len(color_tuple)],
                        linestyle=lines[j % len(lines)],
                        label=model_name[j],
                        marker=marker[j % len(marker)],
                        markersize=8,
                        linewidth=2,
                        markevery=1)  
        handles.append(line[0])
        labels.append(model_name[j])


ax1.set_ylabel(r"$\log_{10}$(Input-Smoothness Proxy)", fontsize=12)
ax1.set_xlabel(r"Training Set Size $n$", fontsize=12)

ax1.set_yscale("linear")
ax1.set_xscale("log")
ax1.set_xlim([80, 12000])
ax1.set_xticks([100, 534, 2848, 10000], ['100', '534', '2848', '10000'], fontsize=14)
ax1.yaxis.set_major_formatter(StrMethodFormatter('{x:.2f}'))

# Remove minor ticks on the logarithmic x-axis
ax1.xaxis.set_minor_locator(NullLocator())
ax1.xaxis.set_minor_formatter(NullFormatter())

ax1.legend(loc='upper right')

plt.savefig('/root/autodl-tmp/Q-Network/picture/Scenario1/Q-Network-Scenario1-beta-holder.png',dpi=300,bbox_inches='tight',format='png')

plt.show()