from urllib.request import urlretrieve
import os
import pandas as pd
import numpy as np

DATA_DIR = 'data'
if not os.path.exists(DATA_DIR):
    os.makedirs(DATA_DIR, exist_ok=True)

UCI_DATASETS = []

# The following functions and classes are for downloading the UCI datasets.
def _UCI(C):
    UCI_DATASETS.append(C)
    return C


class Dataset:
    ndim_x = None
    ndim_y = None

    target_columns = []
    feature_columns = []

    data_file_name = ''
    download_url = ''

    @property
    def data_file_path(self):
        return os.path.join(DATA_DIR, self.data_file_name)

    @property
    def needs_download(self):
        return not os.path.isfile(self.data_file_path)

    def download_dataset(self):
        print("Downloading data file from %s" % self.download_url)
        urlretrieve(self.download_url, self.data_file_path)

    def get_df(self):
        if self.needs_download:
            self.download_dataset()
        df = pd.read_csv(self.data_file_path)
        return self._process_df(df)

    def get_target_feature_split(self):
        df = self.get_df()
        X = np.array(df[self.feature_columns])
        Y = np.array(df[self.target_columns])
        assert X.ndim == Y.ndim == 2
        assert X.shape[0] == Y.shape[0]
        assert X.shape[1] == self.ndim_x and Y.shape[1] == self.ndim_y
        return X, Y

    # Function to conduct the data splitting
    def get_train_valid_splits(self, valid_portion, n_splits, shuffle=False, random_state=None):
        """
        :param valid_portion (float): The proportion for validation, ranging (0,1);
        :param n_splits (int): The number of splittings;
        :param shuffle (bool): Whether to shuffle the data when splitting the data;
        :param random_state (int): The random seed for reproducing the data splittings.
        """

        X, Y = self.get_target_feature_split()

        n_instances = X.shape[0]
        valid_size = int(valid_portion * n_instances)
        assert valid_size * n_splits <= n_instances

        idx = np.arange(n_instances)
        if shuffle:
            if random_state is not None:
                random_state.shuffle(idx)
            else:
                np.random.shuffle(idx)

        X_trains, Y_trains, X_valids, Y_valids = [], [], [], []

        for i in reversed(range(n_splits)):
            idx_start = (n_instances // n_splits) * i
            idx_end = idx_start + valid_size

            idx_train, idx_valid = np.concatenate([idx[:idx_start], idx[idx_end:]]), idx[idx_start:idx_end]

            assert len(set(idx_train) | set(idx_valid)) == n_instances

            X_trains.append(X[idx_train, :])
            Y_trains.append(Y[idx_train, :])
            X_valids.append(X[idx_valid, :])
            Y_valids.append(Y[idx_valid, :])

        return X_trains, Y_trains, X_valids, Y_valids

    def _process_df(self, df):
        return df

    def __str__(self):
        return "%s (ndim_x = %i, ndim_y = %i)" % (str(self.__class__.__name__), self.ndim_x, self.ndim_y)


class UCI_Dataset(Dataset):
    uci_base_url = 'https://archive.ics.uci.edu/ml/machine-learning-databases/'
    uci_data_path = ''

    @property
    def download_url(self):
        return os.path.join(self.uci_base_url, self.uci_data_path)

    @property
    def target_columns(self):
        return [self.get_df().columns[-1]]

    @property
    def feature_columns(self):
        return list(self.get_df().columns[:-1])


# Download or load the Boston Housing dataset
@_UCI
class BostonHousing(UCI_Dataset):
    uci_data_path = 'housing/housing.data'
    data_file_name = 'housing.data'

    ndim_x = 13
    ndim_y = 1

    def get_df(self):
        if self.needs_download:
            self.download_dataset()
        df = pd.read_fwf(self.data_file_path, header=None)
        return df