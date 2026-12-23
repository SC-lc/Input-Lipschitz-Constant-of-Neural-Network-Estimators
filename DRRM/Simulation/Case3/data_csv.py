import numpy as np
import math
import torch
import random 
import multiprocessing
import pandas as pd
import os




def mean_fun1(x, a = 0.3, b = 1.6):
    """
    Calculate the true mean function in Case 1. 

    Parameters:
    x: observation points
    a,b: parameters in the mean function. Default: a = 0.3, b = 1.6
    
    Returns: f(x)
    """
    ksize = 6
    i1, i2, i3, i4, i5 = np.meshgrid(np.arange(ksize), np.arange(ksize), np.arange(ksize), np.arange(ksize), np.arange(ksize), indexing='ij')
    im = np.max(np.array([i1,i2,i3,i4,i5]),axis=0)
    reswei = np.sum( np.power((a), im) * np.cos(np.multiply(np.power(b,i1),2*math.pi* x[0])) * np.cos(np.multiply(np.power(b,i2), math.pi*x[1])) * np.cos(np.multiply(np.power(b,i3), (2/3)*math.pi*x[2]))* np.cos(np.multiply(np.power(b,i4), 0.5*math.pi*x[3]))* np.cos(np.multiply(np.power(b,i5), (2/5)*math.pi*x[4])) )
    return reswei 



def generate_fun1(n,m):  
    """
    Generate data for with added clusetered dependent random noise.
    
    Parameters:
    n (int): The number of samples to generate.
    m (int): The number of observations per sample.
    
    Returns:
    tuple: A tuple (x, y) where:
        - x is a numpy array containing the input data.
        - y is a numpy array containing the generated output data with noise.
    """
    x_dim = 5 
    x1 = np.random.uniform(low=0, high=1, size = n*m).reshape(n, m) 
    x2 = np.random.uniform(low=0, high=1, size = n*m).reshape(n, m)
    x = np.empty((n, m, x_dim))
    x[:,:,0] = np.cos(x1*2*math.pi)
    x[:,:,1] = np.sin(x1*2*math.pi)
    x[:,:,2] = x1
    x[:,:,3] = np.sin(x2*2*math.pi)
    x[:,:,4] = x2
    
    x = x.reshape(n, m, x_dim) 
    y= np.zeros((n,m)) 
    for i in range(n):
        yi = np.apply_along_axis(mean_fun1, 1, x[i])
        a = np.random.normal(0, 1, size = 20) * 0.1 
        a2 = np.random.normal(0, 1, size = 20) * 0.1 
        b = np.random.normal(0, 1, size = 20) * 0.1 
        b2 = np.random.normal(0, 1, size = 20) * 0.1 
        c = np.random.normal(0, 1, size = 20) * 0.1 
        c2 = np.random.normal(0, 1, size = 20) * 0.1 
        d = np.random.normal(0, 1, size = 20) * 0.1 
        d2 = np.random.normal(0, 1, size = 20) * 0.1 
        e = np.random.normal(0, 1, size = 20) * 0.1 
        e2 = np.random.normal(0, 1, size = 20) * 0.1 
        for k in range(20): 
            yi = yi + (math.sqrt(3)/math.sqrt(x_dim)) * (a[k] * np.sin((k+1) * math.pi * x[i,:,0]) 
                       + b[k] * np.sin((k+1) * math.pi * x[i,:,1]) 
                       + c[k] * np.sin((k+1) * math.pi * x[i,:,2]) 
                       + d[k] * np.sin((k+1) * math.pi * x[i,:,3]) 
                       + e[k] * np.sin((k+1) * math.pi * x[i,:,4]) 
                       + a2[k] * np.cos((k+1) * math.pi * x[i,:,0]) 
                       + b2[k] * np.cos((k+1) * math.pi * x[i,:,1]) 
                       + c2[k] * np.cos((k+1) * math.pi * x[i,:,2]) 
                       + d2[k] * np.cos((k+1) * math.pi * x[i,:,3]) 
                       + e2[k] * np.cos((k+1) * math.pi * x[i,:,4])) /(k+1)  
        y[i] = yi
        # print(i) 
    y = y + np.random.normal(loc=0,scale=1,size=(n,m)) * 0.01
    return x,y  


def save_3d_data_to_csv(x_3d, y, filename, n, m, d):
    """
    Export three-dimensional data to CSV format.
    
    Parameters:
    x_3d (numpy.ndarray): Three-dimensional array of shape (n, m, d).
    y (numpy.ndarray): Response array of shape (n, m).
    filename (str): Output filename.
    n, m, d (int): Dataset dimensions.
    """
    data_list = []
    sample_idx = n
    
    
    for sample_idx in range(n):
        for measurement_idx in range(m):
            row = [n, measurement_idx]  # Sample index and measurement index
            row.extend(x_3d[sample_idx, measurement_idx, :])  # Feature values
            row.append(y[sample_idx, measurement_idx])  # Response value
            data_list.append(row)
    
    feature_columns = [f'feature_{i+1}' for i in range(d)]
    columns =  ['sample_id', 'measurement_id'] + feature_columns + ['target']

    df = pd.DataFrame(data_list, columns=columns)
    df.to_csv(filename, index=False)


def savedata(seed):
    """
    Generate and save training, validation, and test data for a machine learning model.
    
    Parameters:
    seed (int): The seed for random number generation to ensure reproducibility.
    
    This function generates random data for training, validation, and testing using specified dimensions 
    and saves them to a `.npy` file. 
    """
    seed2 = ((seed+50) * 20000331)%2**31
    torch.manual_seed(seed2) 
    np.random.seed(seed2) 
    random.seed(seed2) 
    torch.cuda.manual_seed_all(seed2) 

    # Specify different training-set sizes
    n_train_values = [10, 13, 17, 23, 31, 42, 57, 78, 106, 145, 198, 271, 400] 
    m_train_values = [1, 5, 10, 15, 20]

    # Generate the test dataset
    x_dim = 5 
    x1 = np.random.uniform(low=0, high=1, size = 10000)
    x2 = np.random.uniform(low=0, high=1, size = 10000)
    x_test = np.empty((10000, x_dim))
    x_test[:,0] = np.cos(x1*2*math.pi)
    x_test[:,1] = np.sin(x1*2*math.pi)
    x_test[:,2] = x1
    x_test[:,3] = np.sin(x2*2*math.pi)
    x_test[:,4] = x2
    y_test = np.apply_along_axis(mean_fun1, 1, x_test)
    # Save test dataset
    test_data = pd.DataFrame(x_test, columns=[f'feature_{i+1}' for i in range(5)])
    test_data['target'] = y_test
    test_data.to_csv(f"./data/test_data/s{seed}.csv", index=False)
    print(f"Test data saved for seed {seed}")
    

    for n_train in n_train_values:
        for m_train in m_train_values:
            n_valid = math.ceil(n_train*0.25) 
            m_valid = m_train 
            
            x,y = generate_fun1(n=n_train,m= m_train) 
            
            x_valid,y_valid = generate_fun1(n=n_valid,m=m_valid) 

            save_3d_data_to_csv(x, y, f"./data/train_data/n{n_train}m{m_train}s{seed}.csv",
                               n_train, m_train, 5)

            save_3d_data_to_csv(x_valid, y_valid, f"./data/valid_data/n{n_train}m{m_valid}s{seed}.csv",
                               n_valid, m_valid, 5)
        
        print("All data generation completed!")


seedlist = list(range(50)) # This is just a number, from which the real seed is generated

multiprocessing.set_start_method('forkserver', force=True)
if __name__ == '__main__':
    seeds = list(seedlist) 
    nproc = 50 
    with multiprocessing.Pool(processes = nproc) as pool: 
        pool.map(savedata, seedlist)
