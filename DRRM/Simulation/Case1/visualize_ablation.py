import os
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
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
	'#ae1908'  # red
]
n_vector = [10, 13, 17, 23, 31, 42, 57, 78, 106, 145, 198, 271, 400]
fixed_m_train = 20
n_repeat = 50


# Read only one ablation setting. Prefer the original directory.
data_dir = "./Ablation"
if not any(os.path.isfile(os.path.join(data_dir, f"n{n}s{s}.csv"))
           for n in n_vector for s in range(n_repeat)):
	data_dir = os.path.join(data_dir, "fixed-batch_size-lr")
print(f"Ablation results: {data_dir}")


# Columns: P10, median, P90 of log10(metric) across seeds, separately at each n.
# NaN leaves a gap if no valid observations are available.
lip_matrix = np.full((len(n_vector), 3), np.nan)
holder_matrix = np.full((len(n_vector), 3), np.nan)


for i, n_train in enumerate(n_vector):
	results = []
	for seed in range(n_repeat):
		try:
			data = pd.read_csv(os.path.join(data_dir, f"n{n_train}s{seed}.csv"), delimiter=',')
			results.append(data)
		except:
			print(f"Load Data Error: no record n={n_train}, s={seed}")

	if results:
		all_results = pd.concat(results, ignore_index=True)

		# Read Lipschitz upper bound and Holder constant
		lip_values = all_results["lipschitz_constant"].to_numpy(dtype=float)
		holder_values = all_results["holder_constant"].to_numpy(dtype=float)

        # Filter nonpositive and nonfinite values before the log transform.
		lip_values = lip_values[np.isfinite(lip_values) & (lip_values > 0)]
		holder_values = holder_values[np.isfinite(holder_values) & (holder_values > 0)]
		
		if len(lip_values) > 1:
			lip_matrix[i, :] = np.percentile(np.log10(lip_values), [25, 50, 75])
		elif len(lip_values) == 1:
			lip_matrix[i, 1] = np.log10(lip_values[0])
		if len(holder_values) > 1:
			holder_matrix[i, :] = np.percentile(np.log10(holder_values), [25, 50, 75])
		elif len(holder_values) == 1:
			holder_matrix[i, 1] = np.log10(holder_values[0])
		if len(lip_values) != n_repeat or len(holder_values) != n_repeat:
			print(f"n={n_train}: valid runs: Lipschitz={len(lip_values)}, Holder={len(holder_values)}")
			
	else:
		print(f"No results found for n={n_train}, m={fixed_m_train}")

if np.isnan(lip_matrix).all() or np.isnan(holder_matrix).all():
	raise ValueError("No valid ablation results for one or both metrics. Check data_dir and the CSV files.")
                
# Plotting style specifications
lines = ['solid']

marker=['o']

model_name = ['$L=5$, $W=400$']

# Two ablation panels: median curve and pointwise P10-P90 band
fig, (ax1, ax2,) = plt.subplots(1, 2, figsize=(12, 6))
plt.subplots_adjust(top=0.95, bottom=0.15, left=0.1, right=0.95, wspace=0.25)

# Panel 1: base-10 logarithm of the Lipschitz constant as a function of sample size
ax1.plot(n_vector, lip_matrix[:, 1], color=color_tuple[0], linestyle=lines[0],
         label="Median", marker=marker[0])
ax1.fill_between(n_vector, lip_matrix[:, 0], lip_matrix[:, 2],
                 color=color_tuple[0], alpha=0.20, linewidth=0, label="P25–P75")
ax1.set_ylabel(r"$\log_{10}(\prod_{l=1}^L \|\mathbf{W}_l\|_2)$", fontsize=14)
ax1.set_xlabel(r"Training Set Size $n$", fontsize=14)
ax1.set_title(f"$(m={fixed_m_train})$", fontsize=14)

ax1.set_xscale("log")
ax1.set_xlim([8, 420])
ax1.set_xticks([10, 31, 106, 400], ['10', '31', '106', '400'], fontsize=14)
ax1.yaxis.set_major_formatter(StrMethodFormatter('{x:.2f}'))

# Remove minor ticks on the logarithmic x-axis
ax1.xaxis.set_minor_locator(NullLocator())
ax1.xaxis.set_minor_formatter(NullFormatter())

ax1.legend(loc='upper right')

# Panel 2: base-10 logarithm of the Holder constant as a function of sample size
ax2.plot(n_vector, holder_matrix[:, 1], color=color_tuple[0], linestyle=lines[0],
         label="Median", marker=marker[0])
ax2.fill_between(n_vector, holder_matrix[:, 0], holder_matrix[:, 2],
                 color=color_tuple[0], alpha=0.20, linewidth=0, label="P25–P75")
ax2.set_ylabel(r"$\log_{10}$(Input-Smoothness Constant)", fontsize=14)
ax2.set_xlabel(r"Training Set Size $n$", fontsize=14)
ax2.set_title(f"$(m={fixed_m_train})$", fontsize=14)

ax2.set_xscale("log")
ax2.set_xlim([8, 420])
ax2.set_xticks([10, 31, 106, 400], ['10', '31', '106', '400'], fontsize=14)
ax2.yaxis.set_major_formatter(StrMethodFormatter('{x:.2f}'))

# Remove minor ticks on the logarithmic x-axis
ax2.xaxis.set_minor_locator(NullLocator())
ax2.xaxis.set_minor_formatter(NullFormatter())

ax2.legend(loc='upper right')


plt.savefig('/root/autodl-tmp/DRRM/Simulation/Case1/picture/fixed-batch_size-lr.png',dpi=300,bbox_inches='tight',format='png')

plt.show()

