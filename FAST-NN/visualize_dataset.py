import numpy as np
import matplotlib.pyplot as plt
from matplotlib import rc
from numpy import genfromtxt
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
    '#e5a84b',
	'#05348b',  # dark blue
]

n_samples = [10, 12, 15, 18, 21, 26, 31, 37, 45, 55, 66, 80, 96, 116, 140]
pred_idx = 28

# Initialize storage arrays 
train_mse_matrix = np.zeros((len(n_samples), 1))   
test_mse_matrix = np.zeros((len(n_samples), 1))  
lip_matrix = np.zeros((len(n_samples), 1)) 

for i, n in enumerate(n_samples):
	results = []
	for repeat in range(30):
		try:
			data = genfromtxt(f"../perf/fast-dataset-28/n{n}repeat{repeat + 1}pred-idx{pred_idx}.csv",
                              delimiter=',', skip_header=1)
			results.append(data)
		except Exception as e:
			print(f"Load Data Error: no record n = {n}, repeat = {repeat+1}, error = {e}")

	if results:
		result = np.array(results)
		
		train_mse_matrix[i, :] = np.mean(result[:, 0], axis=0)  
		test_mse_matrix[i, :] = np.mean(result[:, 1], axis=0) 
		lip_matrix[i, :] = np.mean(result[:, 2], axis=0)  

lines = ['solid']
model_name = ['FAST-NN']
marker = ['o']

# Create a three-panel figure for training error, test error, and the logarithm of the Lipschitz constant
fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(20, 8))
plt.subplots_adjust(top=0.95, bottom=0.15, left=0.1, right=0.95, wspace=0.2)

# Panel 1: training error as a function of sample size
for i in range(1):
	ax1.plot(n_samples, train_mse_matrix[:, i], color=color_tuple[i], linestyle=lines[i],
			 label=model_name[i], marker=marker[i])
ax1.set_ylabel(r"Train Error", fontsize=14)
ax1.set_xlabel(r"Training Set Size $n$", fontsize=14)
ax1.set_yscale("linear")
ax1.yaxis.set_major_formatter(StrMethodFormatter('{x:.2f}'))

ax1.legend(loc='upper right')

# Panel 2: test error as a function of sample size
for i in range(1):
	ax2.plot(n_samples, test_mse_matrix[:, i], color=color_tuple[i], linestyle=lines[i],
			 label=model_name[i], marker=marker[i])
ax2.set_ylabel(r"Test Error", fontsize=14)
ax2.set_xlabel(r"Training Set Size $n$", fontsize=14)
ax2.set_yscale("linear")
ax2.yaxis.set_major_formatter(StrMethodFormatter('{x:.2f}'))

ax2.legend(loc='upper right')

# Panel 3: base-10 logarithm of the Lipschitz constant as a function of sample size
log_lip = np.log10(lip_matrix)
for i in range(1):
	ax3.plot(n_samples, log_lip[:, i], color=color_tuple[i], linestyle=lines[i],
			 label=model_name[i], marker=marker[i])
ax3.set_ylabel(r"$\log_{10}(\prod_{l=1}^L \|\mathbf{W}_l\|_2)$", fontsize=14)
ax3.set_xlabel(r"Training Set Size $n$", fontsize=14)
ax3.set_yscale("linear")
ax3.set_xscale("log")

ax3.set_xlim([8, 150])
ax3.set_xticks([10, 21, 45, 96, 140], ['10', '21', '45', '96', '140'], fontsize=14)
ax3.yaxis.set_major_formatter(StrMethodFormatter('{x:.2f}'))

# Remove minor ticks on the logarithmic x-axis
ax3.xaxis.set_minor_locator(NullLocator())
ax3.xaxis.set_minor_formatter(NullFormatter())

ax3.legend(loc='upper right')

plt.savefig('/root/autodl-tmp/Fast-NN/picture/fast-28.png',dpi=300,bbox_inches='tight',format='png')

plt.show()