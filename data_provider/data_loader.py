import os
import numpy as np
import pandas as pd
from torch.utils.data import Dataset
from sklearn.preprocessing import StandardScaler
from utils.timefeatures import time_features
from data_provider.m4 import M4Dataset, M4Meta
import warnings

warnings.filterwarnings('ignore')


def _load_carbonsoft_frame(file_path, date_col, hour_col, op_time_col, load_col, target_col):
    df_raw = pd.read_csv(file_path)

    required_cols = [date_col, hour_col, op_time_col, load_col, target_col]
    missing_cols = [c for c in required_cols if c not in df_raw.columns]
    if missing_cols:
        raise ValueError(f'Dataset_CarbonSoft missing required columns: {missing_cols}')

    df = df_raw.copy()
    df[op_time_col] = pd.to_numeric(df[op_time_col], errors='coerce')
    df[load_col] = pd.to_numeric(df[load_col], errors='coerce')
    df[target_col] = pd.to_numeric(df[target_col], errors='coerce')

    df['timestamp'] = pd.to_datetime(df[date_col]) + pd.to_timedelta(df[hour_col], unit='h')
    df = df.sort_values('timestamp').reset_index(drop=True)

    shutdown_mask = df[op_time_col].eq(0)
    df.loc[shutdown_mask & df[load_col].isna(), load_col] = 0.0
    df.loc[shutdown_mask & df[target_col].isna(), target_col] = 0.0

    remaining_nan = df[[op_time_col, load_col, target_col]].isna().any(axis=1)
    if remaining_nan.any():
        first_bad = int(np.where(remaining_nan.values)[0][0])
        bad_ts = df.loc[first_bad, 'timestamp']
        raise ValueError(
            f'Dataset_CarbonSoft has non-shutdown NaNs after fill at index {first_bad}, timestamp {bad_ts}'
        )

    df['elec_mwh'] = df[load_col] * df[op_time_col]
    return df


def _build_carbonsoft_stamp(stamp, timeenc, freq):
    if timeenc == 0:
        df_stamp = pd.DataFrame()
        df_stamp['month'] = stamp.dt.month
        df_stamp['day'] = stamp.dt.day
        df_stamp['weekday'] = stamp.dt.weekday
        df_stamp['hour'] = stamp.dt.hour
        return df_stamp.values.astype(np.float32)
    if timeenc == 1:
        return time_features(pd.to_datetime(stamp.values), freq=freq).transpose(1, 0).astype(np.float32)
    raise ValueError('Unsupported timeenc for Dataset_CarbonSoft')


def _normalize_carbonsoft_paths(data_paths):
    if data_paths is None:
        return []
    if isinstance(data_paths, str):
        data_paths = [p.strip() for p in data_paths.split(',') if p.strip()]
    return list(data_paths)


class Dataset_ETT_hour(Dataset):
    def __init__(self, root_path, flag='train', size=None,
                 features='S', data_path='ETTh1.csv',
                 target='OT', scale=True, timeenc=0, freq='h', percent=100,
                 seasonal_patterns=None):
        if size == None:
            self.seq_len = 24 * 4 * 4
            self.label_len = 24 * 4
            self.pred_len = 24 * 4
        else:
            self.seq_len = size[0]
            self.label_len = size[1]
            self.pred_len = size[2]
        # init
        assert flag in ['train', 'test', 'val']
        type_map = {'train': 0, 'val': 1, 'test': 2}
        self.set_type = type_map[flag]

        self.percent = percent
        self.features = features
        self.target = target
        self.scale = scale
        self.timeenc = timeenc
        self.freq = freq

        # self.percent = percent
        self.root_path = root_path
        self.data_path = data_path
        self.__read_data__()

        self.enc_in = self.data_x.shape[-1]
        self.tot_len = len(self.data_x) - self.seq_len - self.pred_len + 1

    def __read_data__(self):
        self.scaler = StandardScaler()
        df_raw = pd.read_csv(os.path.join(self.root_path,
                                          self.data_path))

        border1s = [0, 12 * 30 * 24 - self.seq_len, 12 * 30 * 24 + 4 * 30 * 24 - self.seq_len]
        border2s = [12 * 30 * 24, 12 * 30 * 24 + 4 * 30 * 24, 12 * 30 * 24 + 8 * 30 * 24]

        border1 = border1s[self.set_type]
        border2 = border2s[self.set_type]

        if self.set_type == 0:
            border2 = (border2 - self.seq_len) * self.percent // 100 + self.seq_len

        if self.features == 'M' or self.features == 'MS':
            cols_data = df_raw.columns[1:]
            df_data = df_raw[cols_data]
        elif self.features == 'S':
            df_data = df_raw[[self.target]]

        if self.scale:
            train_data = df_data[border1s[0]:border2s[0]]
            self.scaler.fit(train_data.values)
            data = self.scaler.transform(df_data.values)
        else:
            data = df_data.values

        df_stamp = df_raw[['date']][border1:border2]
        df_stamp['date'] = pd.to_datetime(df_stamp.date)
        if self.timeenc == 0:
            df_stamp['month'] = df_stamp.date.apply(lambda row: row.month, 1)
            df_stamp['day'] = df_stamp.date.apply(lambda row: row.day, 1)
            df_stamp['weekday'] = df_stamp.date.apply(lambda row: row.weekday(), 1)
            df_stamp['hour'] = df_stamp.date.apply(lambda row: row.hour, 1)
            data_stamp = df_stamp.drop(['date'], 1).values
        elif self.timeenc == 1:
            data_stamp = time_features(pd.to_datetime(df_stamp['date'].values), freq=self.freq)
            data_stamp = data_stamp.transpose(1, 0)

        self.data_x = data[border1:border2]
        self.data_y = data[border1:border2]
        self.data_stamp = data_stamp


    def __getitem__(self, index):
        feat_id = index // self.tot_len
        s_begin = index % self.tot_len

        s_end = s_begin + self.seq_len
        r_begin = s_end - self.label_len
        r_end = r_begin + self.label_len + self.pred_len
        seq_x = self.data_x[s_begin:s_end, feat_id:feat_id + 1]
        seq_y = self.data_y[r_begin:r_end, feat_id:feat_id + 1]
        seq_x_mark = self.data_stamp[s_begin:s_end]
        seq_y_mark = self.data_stamp[r_begin:r_end]

        return seq_x, seq_y, seq_x_mark, seq_y_mark

    def __len__(self):
        return (len(self.data_x) - self.seq_len - self.pred_len + 1) * self.enc_in

    def inverse_transform(self, data):
        return self.scaler.inverse_transform(data)


class Dataset_ETT_minute(Dataset):
    def __init__(self, root_path, flag='train', size=None,
                 features='S', data_path='ETTm1.csv',
                 target='OT', scale=True, timeenc=0, freq='t', percent=100,
                 seasonal_patterns=None):
        if size == None:
            self.seq_len = 24 * 4 * 4
            self.label_len = 24 * 4
            self.pred_len = 24 * 4
        else:
            self.seq_len = size[0]
            self.label_len = size[1]
            self.pred_len = size[2]
        # init
        assert flag in ['train', 'test', 'val']
        type_map = {'train': 0, 'val': 1, 'test': 2}
        self.set_type = type_map[flag]

        self.percent = percent
        self.features = features
        self.target = target
        self.scale = scale
        self.timeenc = timeenc
        self.freq = freq

        self.root_path = root_path
        self.data_path = data_path
        self.__read_data__()

        self.enc_in = self.data_x.shape[-1]
        self.tot_len = len(self.data_x) - self.seq_len - self.pred_len + 1

    def __read_data__(self):
        self.scaler = StandardScaler()
        df_raw = pd.read_csv(os.path.join(self.root_path,
                                          self.data_path))

        border1s = [0, 12 * 30 * 24 * 4 - self.seq_len, 12 * 30 * 24 * 4 + 4 * 30 * 24 * 4 - self.seq_len]
        border2s = [12 * 30 * 24 * 4, 12 * 30 * 24 * 4 + 4 * 30 * 24 * 4, 12 * 30 * 24 * 4 + 8 * 30 * 24 * 4]

        border1 = border1s[self.set_type]
        border2 = border2s[self.set_type]

        if self.set_type == 0:
            border2 = (border2 - self.seq_len) * self.percent // 100 + self.seq_len

        if self.features == 'M' or self.features == 'MS':
            cols_data = df_raw.columns[1:]
            df_data = df_raw[cols_data]
        elif self.features == 'S':
            df_data = df_raw[[self.target]]

        if self.scale:
            train_data = df_data[border1s[0]:border2s[0]]
            self.scaler.fit(train_data.values)
            data = self.scaler.transform(df_data.values)
        else:
            data = df_data.values

        df_stamp = df_raw[['date']][border1:border2]
        df_stamp['date'] = pd.to_datetime(df_stamp.date)
        if self.timeenc == 0:
            df_stamp['month'] = df_stamp.date.apply(lambda row: row.month, 1)
            df_stamp['day'] = df_stamp.date.apply(lambda row: row.day, 1)
            df_stamp['weekday'] = df_stamp.date.apply(lambda row: row.weekday(), 1)
            df_stamp['hour'] = df_stamp.date.apply(lambda row: row.hour, 1)
            df_stamp['minute'] = df_stamp.date.apply(lambda row: row.minute, 1)
            df_stamp['minute'] = df_stamp.minute.map(lambda x: x // 15)
            data_stamp = df_stamp.drop(['date'], 1).values
        elif self.timeenc == 1:
            data_stamp = time_features(pd.to_datetime(df_stamp['date'].values), freq=self.freq)
            data_stamp = data_stamp.transpose(1, 0)

        self.data_x = data[border1:border2]
        self.data_y = data[border1:border2]
        self.data_stamp = data_stamp

    def __getitem__(self, index):
        feat_id = index // self.tot_len
        s_begin = index % self.tot_len

        s_end = s_begin + self.seq_len
        r_begin = s_end - self.label_len
        r_end = r_begin + self.label_len + self.pred_len
        seq_x = self.data_x[s_begin:s_end, feat_id:feat_id + 1]
        seq_y = self.data_y[r_begin:r_end, feat_id:feat_id + 1]
        seq_x_mark = self.data_stamp[s_begin:s_end]
        seq_y_mark = self.data_stamp[r_begin:r_end]

        return seq_x, seq_y, seq_x_mark, seq_y_mark

    def __len__(self):
        return (len(self.data_x) - self.seq_len - self.pred_len + 1) * self.enc_in

    def inverse_transform(self, data):
        return self.scaler.inverse_transform(data)


class Dataset_Custom(Dataset):
    def __init__(self, root_path, flag='train', size=None,
                 features='S', data_path='ETTh1.csv',
                 target='OT', scale=True, timeenc=0, freq='h', percent=100,
                 seasonal_patterns=None):
        if size == None:
            self.seq_len = 24 * 4 * 4
            self.label_len = 24 * 4
            self.pred_len = 24 * 4
        else:
            self.seq_len = size[0]
            self.label_len = size[1]
            self.pred_len = size[2]
        # init
        assert flag in ['train', 'test', 'val']
        type_map = {'train': 0, 'val': 1, 'test': 2}
        self.set_type = type_map[flag]

        self.features = features
        self.target = target
        self.scale = scale
        self.timeenc = timeenc
        self.freq = freq
        self.percent = percent

        self.root_path = root_path
        self.data_path = data_path
        self.__read_data__()

        self.enc_in = self.data_x.shape[-1]
        self.tot_len = len(self.data_x) - self.seq_len - self.pred_len + 1

    def __read_data__(self):
        self.scaler = StandardScaler()
        df_raw = pd.read_csv(os.path.join(self.root_path,
                                          self.data_path))

        '''
        df_raw.columns: ['date', ...(other features), target feature]
        '''
        cols = list(df_raw.columns)
        cols.remove(self.target)
        cols.remove('date')
        df_raw = df_raw[['date'] + cols + [self.target]]
        num_train = int(len(df_raw) * 0.7)
        num_test = int(len(df_raw) * 0.2)
        num_vali = len(df_raw) - num_train - num_test
        border1s = [0, num_train - self.seq_len, len(df_raw) - num_test - self.seq_len]
        border2s = [num_train, num_train + num_vali, len(df_raw)]
        border1 = border1s[self.set_type]
        border2 = border2s[self.set_type]

        if self.set_type == 0:
            border2 = (border2 - self.seq_len) * self.percent // 100 + self.seq_len

        if self.features == 'M' or self.features == 'MS':
            cols_data = df_raw.columns[1:]
            df_data = df_raw[cols_data]
        elif self.features == 'S':
            df_data = df_raw[[self.target]]

        if self.scale:
            train_data = df_data[border1s[0]:border2s[0]]
            self.scaler.fit(train_data.values)
            data = self.scaler.transform(df_data.values)
        else:
            data = df_data.values

        df_stamp = df_raw[['date']][border1:border2]
        df_stamp['date'] = pd.to_datetime(df_stamp.date)
        if self.timeenc == 0:
            df_stamp['month'] = df_stamp.date.apply(lambda row: row.month, 1)
            df_stamp['day'] = df_stamp.date.apply(lambda row: row.day, 1)
            df_stamp['weekday'] = df_stamp.date.apply(lambda row: row.weekday(), 1)
            df_stamp['hour'] = df_stamp.date.apply(lambda row: row.hour, 1)
            data_stamp = df_stamp.drop(['date'], 1).values
        elif self.timeenc == 1:
            data_stamp = time_features(pd.to_datetime(df_stamp['date'].values), freq=self.freq)
            data_stamp = data_stamp.transpose(1, 0)

        self.data_x = data[border1:border2]
        self.data_y = data[border1:border2]
        self.data_stamp = data_stamp

    def __getitem__(self, index):
        feat_id = index // self.tot_len
        s_begin = index % self.tot_len

        s_end = s_begin + self.seq_len
        r_begin = s_end - self.label_len
        r_end = r_begin + self.label_len + self.pred_len
        seq_x = self.data_x[s_begin:s_end, feat_id:feat_id + 1]
        seq_y = self.data_y[r_begin:r_end, feat_id:feat_id + 1]
        seq_x_mark = self.data_stamp[s_begin:s_end]
        seq_y_mark = self.data_stamp[r_begin:r_end]

        return seq_x, seq_y, seq_x_mark, seq_y_mark

    def __len__(self):
        return (len(self.data_x) - self.seq_len - self.pred_len + 1) * self.enc_in

    def inverse_transform(self, data):
        return self.scaler.inverse_transform(data)


class Dataset_CarbonSoft(Dataset):
    def __init__(self, root_path, flag='train', size=None,
                 features='M', data_path='facility_4158_unit_BW41.csv',
                 target='CO2 Mass (short tons)', scale=True, timeenc=0, freq='h', percent=100,
                 seasonal_patterns=None, date_col='Date', hour_col='Hour',
                 op_time_col='Operating Time', load_col='Gross Load (MW)',
                 target_col='CO2 Mass (short tons)', split_train=0.6, split_val=0.2,
                 include_state_prompt_features=False, data_paths=None, holdout_path=None,
                 eval_mode='single', fewshot_ratio=0.05, include_unit_meta=False):
        """
        Dataset for soft measurement of CO2 emissions using 24h historical load data.
        
        Predicts current timestamp CO2 from past 24h load data, so:
        - Input: seq_len=24 historical loads (including current hour)
        - Output: current hour CO2 (not future)
        
        Note: label_len and pred_len in size param are ignored for soft measurement.
        """
        if size is None:
            self.seq_len = 24
            # label_len and pred_len are not used for soft measurement (always predict current time)
            self.label_len = 1  # kept for interface compatibility but unused
            self.pred_len = 1   # kept for interface compatibility but unused
        else:
            self.seq_len = size[0]
            self.label_len = size[1]  # ignored for soft measurement
            self.pred_len = size[2]   # ignored for soft measurement

        assert flag in ['train', 'test', 'val']
        type_map = {'train': 0, 'val': 1, 'test': 2}
        self.set_type = type_map[flag]

        if self.label_len > self.seq_len:
            raise ValueError('label_len must be <= seq_len for Dataset_CarbonSoft')

        if split_train <= 0 or split_val <= 0 or split_train + split_val >= 1:
            raise ValueError('Invalid split ratios for Dataset_CarbonSoft, expected 0 < train/val and train+val < 1')

        self.features = features
        self.target = target
        self.scale = scale
        self.timeenc = timeenc
        self.freq = freq
        self.percent = percent
        self.root_path = root_path
        self.data_path = data_path

        self.date_col = date_col
        self.hour_col = hour_col
        self.op_time_col = op_time_col
        self.load_col = load_col
        self.target_col = target_col
        self.split_train = split_train
        self.split_val = split_val
        self.include_state_prompt_features = include_state_prompt_features

        self.__read_data__()

    def __read_data__(self):
        file_path = os.path.join(self.root_path, self.data_path)
        df_raw = pd.read_csv(file_path)

        required_cols = [self.date_col, self.hour_col, self.op_time_col, self.load_col, self.target_col]
        missing_cols = [c for c in required_cols if c not in df_raw.columns]
        if missing_cols:
            raise ValueError(f'Dataset_CarbonSoft missing required columns: {missing_cols}')

        df = df_raw.copy()
        df[self.op_time_col] = pd.to_numeric(df[self.op_time_col], errors='coerce')
        df[self.load_col] = pd.to_numeric(df[self.load_col], errors='coerce')
        df[self.target_col] = pd.to_numeric(df[self.target_col], errors='coerce')

        df['timestamp'] = pd.to_datetime(df[self.date_col]) + pd.to_timedelta(df[self.hour_col], unit='h')
        df = df.sort_values('timestamp').reset_index(drop=True)

        shutdown_mask = df[self.op_time_col].eq(0)
        df.loc[shutdown_mask & df[self.load_col].isna(), self.load_col] = 0.0
        df.loc[shutdown_mask & df[self.target_col].isna(), self.target_col] = 0.0

        remaining_nan = df[[self.op_time_col, self.load_col, self.target_col]].isna().any(axis=1)
        if remaining_nan.any():
            first_bad = int(np.where(remaining_nan.values)[0][0])
            bad_ts = df.loc[first_bad, 'timestamp']
            raise ValueError(
                f'Dataset_CarbonSoft has non-shutdown NaNs after fill at index {first_bad}, timestamp {bad_ts}'
            )

        df['elec_mwh'] = df[self.load_col] * df[self.op_time_col]

        n_total = len(df)
        n_train = int(n_total * self.split_train)
        n_train_val = int(n_total * (self.split_train + self.split_val))
        n_val = n_train_val - n_train
        n_test = n_total - n_train_val
        if min(n_train, n_val, n_test) <= 0:
            raise ValueError('Dataset_CarbonSoft split produced empty partition')

        # For soft measurement: predict current time (t), not future (t+1)
        # So partition boundaries shift by +1 to keep val/test first targets in their own partitions
        border1s = [0, n_train - self.seq_len + 1, n_train_val - self.seq_len + 1]
        border2s = [n_train, n_train_val, n_total]
        border1 = border1s[self.set_type]
        border2 = border2s[self.set_type]

        all_x = df[['elec_mwh']].values.astype(np.float32)
        all_y = df[[self.target_col]].values.astype(np.float32)

        if self.scale:
            self.x_scaler = StandardScaler()
            self.y_scaler = StandardScaler()
            self.x_scaler.fit(all_x[:n_train])
            self.y_scaler.fit(all_y[:n_train])
            all_x = self.x_scaler.transform(all_x).astype(np.float32)
            all_y = self.y_scaler.transform(all_y).astype(np.float32)
        else:
            self.x_scaler = None
            self.y_scaler = None

        stamp = df['timestamp'].iloc[border1:border2]
        if self.timeenc == 0:
            df_stamp = pd.DataFrame()
            df_stamp['month'] = stamp.dt.month
            df_stamp['day'] = stamp.dt.day
            df_stamp['weekday'] = stamp.dt.weekday
            df_stamp['hour'] = stamp.dt.hour
            data_stamp = df_stamp.values.astype(np.float32)
        elif self.timeenc == 1:
            data_stamp = time_features(pd.to_datetime(stamp.values), freq=self.freq).transpose(1, 0).astype(np.float32)
        else:
            raise ValueError('Unsupported timeenc for Dataset_CarbonSoft')

        self.data_x = all_x[border1:border2]
        self.data_y = all_y[border1:border2]
        self.data_stamp = data_stamp
        self.raw_load = df[[self.load_col]].values.astype(np.float32)[border1:border2]
        self.raw_op_time = df[[self.op_time_col]].values.astype(np.float32)[border1:border2]

        # For soft measurement: use seq_len window to predict the current (last) timepoint
        # Window can start at indices [0, len(data_x)-seq_len], giving len(data_x)-seq_len+1 valid windows
        self.tot_len = len(self.data_x) - self.seq_len + 1
        if self.tot_len <= 0:
            raise ValueError('Dataset_CarbonSoft has no valid windows with current seq_len')

    def __getitem__(self, index):
        s_begin = index
        s_end = s_begin + self.seq_len
        # For soft measurement: predict current time (last timestamp in input window), not future
        r_begin = s_end - 1
        r_end = s_end

        seq_x = self.data_x[s_begin:s_end]
        seq_y = self.data_y[r_begin:r_end]
        seq_x_mark = self.data_stamp[s_begin:s_end]
        if self.include_state_prompt_features:
            seq_x_mark = np.concatenate(
                [
                    seq_x_mark,
                    self.raw_load[s_begin:s_end],
                    self.raw_op_time[s_begin:s_end],
                ],
                axis=1
            ).astype(np.float32)
        seq_y_mark = self.data_stamp[r_begin:r_end]
        return seq_x, seq_y, seq_x_mark, seq_y_mark

    def __len__(self):
        return self.tot_len

    def inverse_transform(self, data):
        if self.y_scaler is None:
            return data
        return self.y_scaler.inverse_transform(data)

    def inverse_transform_x(self, data):
        if self.x_scaler is None:
            return data
        return self.x_scaler.inverse_transform(data)

    def get_raw_load_window(self, index):
        return self.raw_load[index:index + self.seq_len, 0]


class Dataset_CarbonSoftMulti(Dataset):
    def __init__(self, root_path, flag='train', size=None,
                 features='M', data_path='',
                 target='CO2 Mass (short tons)', scale=True, timeenc=0, freq='h', percent=100,
                 seasonal_patterns=None, date_col='Date', hour_col='Hour',
                 op_time_col='Operating Time', load_col='Gross Load (MW)',
                 target_col='CO2 Mass (short tons)', split_train=0.6, split_val=0.2,
                 data_paths=None, holdout_path=None, eval_mode='leave_one_unit_out',
                 fewshot_ratio=0.05, include_state_prompt_features=False,
                 include_unit_meta=False):
        if size is None:
            self.seq_len = 24
            self.label_len = 1
            self.pred_len = 1
        else:
            self.seq_len = size[0]
            self.label_len = size[1]
            self.pred_len = size[2]

        assert flag in ['train', 'test', 'val']
        type_map = {'train': 0, 'val': 1, 'test': 2}
        self.set_type = type_map[flag]
        self.flag = flag

        if self.label_len > self.seq_len:
            raise ValueError('label_len must be <= seq_len for Dataset_CarbonSoftMulti')
        if split_train <= 0 or split_val <= 0 or split_train + split_val >= 1:
            raise ValueError('Invalid split ratios for Dataset_CarbonSoftMulti, expected 0 < train/val and train+val < 1')

        self.features = features
        self.target = target
        self.scale = scale
        self.timeenc = timeenc
        self.freq = freq
        self.percent = percent
        self.root_path = root_path
        self.data_path = data_path

        self.date_col = date_col
        self.hour_col = hour_col
        self.op_time_col = op_time_col
        self.load_col = load_col
        self.target_col = target_col
        self.split_train = split_train
        self.split_val = split_val
        self.include_state_prompt_features = include_state_prompt_features
        self.include_unit_meta = include_unit_meta

        self.eval_mode = eval_mode
        self.fewshot_ratio = fewshot_ratio
        self.data_paths = _normalize_carbonsoft_paths(data_paths)
        self.holdout_path = holdout_path

        self.__read_data__()

    def __read_data__(self):
        if self.eval_mode not in ['leave_one_unit_out', 'few_shot_transfer']:
            raise ValueError(f'Unsupported CarbonSoft multi-unit eval mode: {self.eval_mode}')
        if not self.data_paths:
            raise ValueError('Dataset_CarbonSoftMulti requires non-empty data_paths')
        if not self.holdout_path:
            raise ValueError('Dataset_CarbonSoftMulti requires holdout_path')
        if self.holdout_path not in self.data_paths:
            raise ValueError('holdout_path must be included in data_paths for Dataset_CarbonSoftMulti')

        units = []
        for data_path in self.data_paths:
            file_path = os.path.join(self.root_path, data_path)
            df = _load_carbonsoft_frame(
                file_path=file_path,
                date_col=self.date_col,
                hour_col=self.hour_col,
                op_time_col=self.op_time_col,
                load_col=self.load_col,
                target_col=self.target_col,
            )

            n_total = len(df)
            n_train = int(n_total * self.split_train)
            n_train_val = int(n_total * (self.split_train + self.split_val))
            n_val = n_train_val - n_train
            n_test = n_total - n_train_val
            if min(n_train, n_val, n_test) <= 0:
                raise ValueError(f'Dataset_CarbonSoftMulti split produced empty partition for {data_path}')
            if n_train <= self.seq_len - 1:
                raise ValueError(f'{data_path} has too few training rows for seq_len={self.seq_len}')

            facility_id = str(df['Facility ID'].iloc[0]) if 'Facility ID' in df.columns else os.path.splitext(data_path)[0]
            unit_id = str(df['Unit ID'].iloc[0]) if 'Unit ID' in df.columns else os.path.splitext(data_path)[0]
            fuel_type = str(df['Primary Fuel Type'].iloc[0]) if 'Primary Fuel Type' in df.columns else 'Unknown'
            unit_type = str(df['Unit Type'].iloc[0]) if 'Unit Type' in df.columns else 'Unknown'

            units.append({
                'data_path': data_path,
                'df': df,
                'n_total': n_total,
                'n_train': n_train,
                'n_train_val': n_train_val,
                'meta': {
                    'facility_id': facility_id,
                    'unit_id': unit_id,
                    'fuel_type': fuel_type,
                    'unit_type': unit_type,
                }
            })

        self.meta_maps = {
            'facility_id': sorted({u['meta']['facility_id'] for u in units}),
            'unit_id': sorted({u['meta']['unit_id'] for u in units}),
            'fuel_type': sorted({u['meta']['fuel_type'] for u in units}),
            'unit_type': sorted({u['meta']['unit_type'] for u in units}),
        }
        meta_to_idx = {
            key: {value: idx for idx, value in enumerate(values)}
            for key, values in self.meta_maps.items()
        }
        self.static_feature_cardinalities = [
            len(self.meta_maps['facility_id']),
            len(self.meta_maps['unit_id']),
            len(self.meta_maps['fuel_type']),
            len(self.meta_maps['unit_type']),
        ]

        x_train_parts = []
        y_train_parts = []
        holdout_fewshot_end = {}
        for unit in units:
            unit['meta_ids'] = np.asarray([
                meta_to_idx['facility_id'][unit['meta']['facility_id']],
                meta_to_idx['unit_id'][unit['meta']['unit_id']],
                meta_to_idx['fuel_type'][unit['meta']['fuel_type']],
                meta_to_idx['unit_type'][unit['meta']['unit_type']],
            ], dtype=np.float32)

            all_x = unit['df'][['elec_mwh']].values.astype(np.float32)
            all_y = unit['df'][[self.target_col]].values.astype(np.float32)

            if unit['data_path'] == self.holdout_path and self.eval_mode == 'few_shot_transfer':
                max_train_windows = unit['n_train'] - (self.seq_len - 1)
                fewshot_windows = max(1, int(max_train_windows * self.fewshot_ratio))
                fewshot_end = min(unit['n_train'], self.seq_len - 1 + fewshot_windows)
                holdout_fewshot_end[unit['data_path']] = fewshot_end
                x_train_parts.append(all_x[:fewshot_end])
                y_train_parts.append(all_y[:fewshot_end])
            elif unit['data_path'] != self.holdout_path:
                x_train_parts.append(all_x[:unit['n_train']])
                y_train_parts.append(all_y[:unit['n_train']])

        if not x_train_parts:
            raise ValueError('Dataset_CarbonSoftMulti found no source-unit training rows')

        self.x_scaler = StandardScaler() if self.scale else None
        self.y_scaler = StandardScaler() if self.scale else None
        if self.scale:
            self.x_scaler.fit(np.concatenate(x_train_parts, axis=0))
            self.y_scaler.fit(np.concatenate(y_train_parts, axis=0))

        self.unit_store = {}
        self.sample_refs = []
        self.sample_static_features = []
        self.sample_unit_names = []

        for unit in units:
            df = unit['df']
            all_x = df[['elec_mwh']].values.astype(np.float32)
            all_y = df[[self.target_col]].values.astype(np.float32)
            if self.scale:
                all_x = self.x_scaler.transform(all_x).astype(np.float32)
                all_y = self.y_scaler.transform(all_y).astype(np.float32)

            stamp = _build_carbonsoft_stamp(df['timestamp'], self.timeenc, self.freq)
            raw_load = df[[self.load_col]].values.astype(np.float32)
            raw_op_time = df[[self.op_time_col]].values.astype(np.float32)

            self.unit_store[unit['data_path']] = {
                'x': all_x,
                'y': all_y,
                'stamp': stamp,
                'raw_load': raw_load,
                'raw_op_time': raw_op_time,
                'meta_ids': unit['meta_ids'],
                'meta': unit['meta'],
            }

            if unit['data_path'] == self.holdout_path:
                if self.eval_mode == 'few_shot_transfer':
                    fewshot_end = holdout_fewshot_end[unit['data_path']]
                    split_targets = {
                        'train': range(self.seq_len - 1, fewshot_end),
                        'val': range(fewshot_end, unit['n_train_val']),
                        'test': range(unit['n_train_val'], unit['n_total']),
                    }
                else:
                    split_targets = {
                        'train': [],
                        'val': [],
                        'test': range(unit['n_train_val'], unit['n_total']),
                    }
            else:
                if self.eval_mode == 'few_shot_transfer':
                    split_targets = {
                        'train': range(self.seq_len - 1, unit['n_train']),
                        'val': [],
                        'test': [],
                    }
                else:
                    split_targets = {
                        'train': range(self.seq_len - 1, unit['n_train']),
                        'val': range(unit['n_train'], unit['n_train_val']),
                        'test': [],
                    }

            for target_idx in split_targets[self.flag]:
                self.sample_refs.append((unit['data_path'], int(target_idx)))
                self.sample_static_features.append(unit['meta_ids'])
                self.sample_unit_names.append(unit['meta']['unit_id'])

        if len(self.sample_refs) == 0:
            raise ValueError(f'Dataset_CarbonSoftMulti has no samples for flag={self.flag}')

        self.sample_static_features = np.asarray(self.sample_static_features, dtype=np.float32)

    def __getitem__(self, index):
        data_path, target_idx = self.sample_refs[index]
        unit = self.unit_store[data_path]
        s_begin = target_idx - self.seq_len + 1
        s_end = target_idx + 1

        seq_x = unit['x'][s_begin:s_end]
        seq_y = unit['y'][target_idx:target_idx + 1]
        seq_x_mark = unit['stamp'][s_begin:s_end]
        if self.include_state_prompt_features:
            extras = []
            if self.include_unit_meta:
                meta_block = np.repeat(unit['meta_ids'][None, :], self.seq_len, axis=0).astype(np.float32)
                extras.append(meta_block)
            extras.extend([
                unit['raw_load'][s_begin:s_end],
                unit['raw_op_time'][s_begin:s_end],
            ])
            seq_x_mark = np.concatenate([seq_x_mark] + extras, axis=1).astype(np.float32)
        seq_y_mark = unit['stamp'][target_idx:target_idx + 1]
        return seq_x, seq_y, seq_x_mark, seq_y_mark

    def __len__(self):
        return len(self.sample_refs)

    def inverse_transform(self, data):
        if self.y_scaler is None:
            return data
        return self.y_scaler.inverse_transform(data)

    def inverse_transform_x(self, data):
        if self.x_scaler is None:
            return data
        return self.x_scaler.inverse_transform(data)

    def get_static_features(self, index):
        return self.sample_static_features[index]

    def get_raw_load_window(self, index):
        data_path, target_idx = self.sample_refs[index]
        unit = self.unit_store[data_path]
        s_begin = target_idx - self.seq_len + 1
        s_end = target_idx + 1
        return unit['raw_load'][s_begin:s_end, 0]


class Dataset_M4(Dataset):
    def __init__(self, root_path, flag='pred', size=None,
                 features='S', data_path='ETTh1.csv',
                 target='OT', scale=False, inverse=False, timeenc=0, freq='15min',
                 seasonal_patterns='Yearly'):
        self.features = features
        self.target = target
        self.scale = scale
        self.inverse = inverse
        self.timeenc = timeenc
        self.root_path = root_path

        self.seq_len = size[0]
        self.label_len = size[1]
        self.pred_len = size[2]

        self.seasonal_patterns = seasonal_patterns
        self.history_size = M4Meta.history_size[seasonal_patterns]
        self.window_sampling_limit = int(self.history_size * self.pred_len)
        self.flag = flag

        self.__read_data__()

    def __read_data__(self):
        # M4Dataset.initialize()
        if self.flag == 'train':
            dataset = M4Dataset.load(training=True, dataset_file=self.root_path)
        else:
            dataset = M4Dataset.load(training=False, dataset_file=self.root_path)
        training_values = np.array(
            [v[~np.isnan(v)] for v in
             dataset.values[dataset.groups == self.seasonal_patterns]])  # split different frequencies
        self.ids = np.array([i for i in dataset.ids[dataset.groups == self.seasonal_patterns]])
        self.timeseries = [ts for ts in training_values]

    def __getitem__(self, index):
        insample = np.zeros((self.seq_len, 1))
        insample_mask = np.zeros((self.seq_len, 1))
        outsample = np.zeros((self.pred_len + self.label_len, 1))
        outsample_mask = np.zeros((self.pred_len + self.label_len, 1))  # m4 dataset

        sampled_timeseries = self.timeseries[index]
        cut_point = np.random.randint(low=max(1, len(sampled_timeseries) - self.window_sampling_limit),
                                      high=len(sampled_timeseries),
                                      size=1)[0]

        insample_window = sampled_timeseries[max(0, cut_point - self.seq_len):cut_point]
        insample[-len(insample_window):, 0] = insample_window
        insample_mask[-len(insample_window):, 0] = 1.0
        outsample_window = sampled_timeseries[
                           cut_point - self.label_len:min(len(sampled_timeseries), cut_point + self.pred_len)]
        outsample[:len(outsample_window), 0] = outsample_window
        outsample_mask[:len(outsample_window), 0] = 1.0
        return insample, outsample, insample_mask, outsample_mask

    def __len__(self):
        return len(self.timeseries)

    def inverse_transform(self, data):
        return self.scaler.inverse_transform(data)

    def last_insample_window(self):
        """
        The last window of insample size of all timeseries.
        This function does not support batching and does not reshuffle timeseries.

        :return: Last insample window of all timeseries. Shape "timeseries, insample size"
        """
        insample = np.zeros((len(self.timeseries), self.seq_len))
        insample_mask = np.zeros((len(self.timeseries), self.seq_len))
        for i, ts in enumerate(self.timeseries):
            ts_last_window = ts[-self.seq_len:]
            insample[i, -len(ts):] = ts_last_window
            insample_mask[i, -len(ts):] = 1.0
        return insample, insample_mask
