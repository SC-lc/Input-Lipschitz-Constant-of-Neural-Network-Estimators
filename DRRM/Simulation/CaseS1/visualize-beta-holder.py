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
    '#b07aa1'   # purple
]

n_vector = [10, 13, 17, 23, 31, 42, 57, 78, 106, 145, 198, 271, 400]
m_train = 20
n_repeat = 50

beta_vector = [0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0]

# Initialize storage arrays
holder_matrix = np.zeros((len(n_vector), len(beta_vector))) 

# ==========================================
# 1. Load the data
# ==========================================
for j, beta in enumerate(beta_vector):
    for i, n_train in enumerate(n_vector):
        results = []
        for seed in range(n_repeat):
            try:
                file_path = f"./Holder/beta{beta}/n{n_train}m{m_train}s{seed}.csv"

                data = pd.read_csv(file_path)
                results.append(data)
            except Exception as e:
                # print(f"Load Data Error: {file_path}")
                pass

        if results:
            result = np.array(results)
            holder_matrix[i, j] = np.mean(result[:, :, 1], axis=0)[0]
        else:
            holder_matrix[i, j] = np.nan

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

for j in range(len(beta_vector)):
    if not np.all(np.isnan(log_holder_matrix[:, j])):
        ax1.plot(n_vector, log_holder_matrix[:, j], 
                 color=color_tuple[j % len(color_tuple)], 
                 linestyle=lines[j % len(lines)],
                 label=model_name[j], 
                 marker=marker[j % len(marker)],
                 markersize=8, 
                 linewidth=2)

ax1.set_ylabel(r"$\log_{10}$(Input-Smoothness Proxy)", fontsize=12)
ax1.set_xlabel(r"Training Set Size $n$", fontsize=12)

ax1.set_title(r"$(m=20)$", fontsize=14)
ax1.set_yscale("linear")
ax1.set_xscale("log")
ax1.set_xlim([8, 420])
ax1.set_xticks([10, 31, 106, 400], ['10', '31', '106', '400'], fontsize=14)
ax1.yaxis.set_major_formatter(StrMethodFormatter('{x:.2f}'))


# Remove minor ticks on the logarithmic x-axis
ax1.xaxis.set_minor_locator(NullLocator())
ax1.xaxis.set_minor_formatter(NullFormatter())

ax1.legend(loc='upper right')

plt.savefig('/root/autodl-tmp/DRRM/Simulation/CaseS1/picture/DRRM-CaseS1-beta-holder.png',dpi=300,bbox_inches='tight',format='png')

plt.show()