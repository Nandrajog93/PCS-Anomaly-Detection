#! pip uninstall numpy
#! pip install "numpy<2"


# Ensure numpy is properly installed
#%pip install --upgrade --force-reinstall numpy

# Restart the kernel to ensure the changes take effect
import os
#os._exit(00)

import numpy as np
import pandas as pd
import os
import matplotlib.pyplot as plt
from matplotlib import cm
from matplotlib.colors import Normalize
from matplotlib.ticker import MaxNLocator
from matplotlib import rcParams
from matplotlib import rc   

from scipy.stats import zscore
from tqdm import tqdm

from sklearn.metrics import pairwise_distances
import seaborn as sns
import warnings
warnings.filterwarnings("ignore")
np.version.version



def create_lag_features(df, column_name, lags):
    """
    Creates lag features for a specified column in a dataframe.
    
    Parameters:
    df : pd.DataFrame
        Input dataframe containing the column.
    column_name : str
        Name of the column to create lag features for.
    lags : list of int
        List of lag steps to create, e.g., [1, 2, 3].
    
    Returns:
    pd.DataFrame
        DataFrame with new lag features added.
    """
    df = df.copy()
    for lag in lags:
        df[f'{column_name}_lag_{lag}'] = df[column_name].shift(lag)
    return df


def extract_delta_temp_features(df):
    df = df.copy()
    
    for lag in range(1, 7):
        # find all columns containing the lag string
        cols = [col for col in df.columns if f'lag_{lag}' in col]
        
        if len(cols) == 2:  # only proceed if we have exactly two matching columns
            df[f'delta_temp_{lag}'] = df[cols[0]] - df[cols[1]]
        else:
            raise ValueError(f"Expected 2 columns for lag_{lag}, found {len(cols)}: {cols}")
    
    return df


def compute_cooling_rate(group,feature):
    group = group.copy()
    group['delta_R'] = group[feature].diff()  # change in delta_R
    group['delta_t'] = group['time'].diff().dt.total_seconds() / 60  # minutes
    group['roc_current'] = group['delta_R'] / group['delta_t']
    return group



def calculate_time_diff(df,col_name,feature,lower,upper):
    result = []

    for c_bess in tqdm(sorted(df[col_name].unique())):
        df_c_bess = df[df[col_name] == c_bess].copy()
        df_c_bess = df_c_bess.sort_values("time")  
        df_c_bess['time_diff_right'] = df_c_bess['time']- df_c_bess['time'].shift(1)
        df_c_bess['time_diff_right'] = df_c_bess['time_diff_right'].fillna(pd.Timedelta(seconds=0))
        df_c_bess['time_diff_right_sec'] = df_c_bess['time_diff_right'].dt.total_seconds()
        df_c_bess['status_right'] =df_c_bess['status_right'] = np.where(
    df_c_bess['time_diff_right_sec'].between(lower, upper), 1, 0
)


        df_c_bess['time_diff_left'] = df_c_bess['time'].shift(-1)- df_c_bess['time']
        df_c_bess['time_diff_left'] = df_c_bess['time_diff_left'].fillna(pd.Timedelta(seconds=0))
        df_c_bess['time_diff_left_sec'] = df_c_bess['time_diff_left'].dt.total_seconds()
        df_c_bess['status_left'] =df_c_bess['status_left'] = np.where(
    df_c_bess['time_diff_left_sec'].between(lower, upper), 1, 0
)

        result.append(df_c_bess)


    
    first = []
    all_metadata = []
    result_df = pd.concat(result)
    result_df['updated_status'] = result_df['status_right'] - result_df['status_left']
    for idx, row in tqdm(result_df.reset_index().iterrows()):
        if row['updated_status'] == -1:
            idxx = row['index']  
        elif row['updated_status'] == 1:
            new_df = result_df.loc[idxx:row['index']]
            new_df = new_df.copy()  
            new_df['hours'] = new_df.shape[0]

            metadata = {
                'start_time': new_df['time'].iloc[0],
                'end_time': new_df['time'].iloc[-1],
                'total_time': new_df.shape[0],
                col_name: new_df[col_name].iloc[0],
                'time': new_df['time'].iloc[0],
                f'{feature}_temperature': new_df[f'{feature}_temperature'].mean(),
                f'residual': new_df['residual'].mean(),
                f'fan_speed': new_df['mean_speed_percentage'].mean(),
                'c_bess_id': new_df['c_bess_id'].iloc[0],
                'prediction': new_df['prediction'].mean(),      

            }

            first.append(new_df)
            all_metadata.append(metadata)

    return pd.DataFrame(all_metadata) 


def filtered_postprocess(df, post):
    updated_post =[]
    for idx, row in df.iterrows():
        batch_data = post[(post['time'] >= row['start_time']) & 
                          (post['time'] <= row['end_time']) & 
                          (post['c_bess_column_id'] == row['c_bess_column_id'])]  
        
        if len(batch_data)==0:
            continue
        updated_post.append(batch_data)
        
    return pd.concat(updated_post).drop_duplicates()


