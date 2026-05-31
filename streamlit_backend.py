import pandas as pd
import numpy as np
import tensorflow as tf
import warnings
warnings.simplefilter(action='ignore', category=pd.errors.PerformanceWarning)


#####################################################################################################################################
# LOAD DATA #########################################################################################################################
#####################################################################################################################################

def load_csv(file_path):
    """Load and validate stock market data from CSV."""
    df = pd.read_csv(file_path)
    
    # Check required columns
    required_cols = {'Date', 'Open', 'High', 'Low', 'Close', 'Volume'}
    missing_cols = required_cols - set(df.columns)
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")
    
    # Check minimum data points (252 for scaling window + 30 for sequences = 282)
    if len(df) < 282:
        raise ValueError(f"Need at least 282 data points, got {len(df)}")
    
    df["Date"] = pd.to_datetime(df["Date"], dayfirst=True)
    df = df.sort_values("Date").reset_index(drop=True)
    
    return df


#####################################################################################################################################
# FEATURE ENGINEERING ###############################################################################################################
#####################################################################################################################################

def moving_average(df, window):
    return df['Close'].rolling(window=window).mean()

def average_true_range(df, window):
    Previous_Close = df['Close'].shift(1)
    True_Range = pd.concat([df['High'] - df['Low'], (df['High'] - Previous_Close).abs(), (df['Low'] - Previous_Close).abs()], axis=1).max(axis=1)
    return True_Range.rolling(window=window).mean()

def commodity_channel_index(df, window):
    Typical_Price = (df['High'] + df['Low'] + df['Close']) / 3
    Typical_Price_Moving_Average = Typical_Price.rolling(window=window).mean()
    Mean_Deviation = Typical_Price.rolling(window=window).apply(lambda x: np.mean(np.abs(x - np.mean(x))))
    return (Typical_Price - Typical_Price_Moving_Average) / (0.015 * Mean_Deviation)

def bollinger_bands(df, window):
    Moving_Average = moving_average(df, window)
    Standard_Deviation = df['Close'].rolling(window=window).std()
    Upper_Band = Moving_Average + (Standard_Deviation * 2)
    Lower_Band = Moving_Average - (Standard_Deviation * 2)
    return Upper_Band, Lower_Band

def create_features(df):
    """Create technical indicators as features."""
    df['High Low Range'] = (df['High'] - df['Low']) / df['Close']
    df['Open Close Return'] = (df['Close'] - df['Open']) / df['Open']
    df['Volume Change'] = df['Volume'].pct_change()

    df['15D MA'] = moving_average(df, 15)
    df['20D ATR'] = average_true_range(df, 20)
    df['20D CCI'] = commodity_channel_index(df, 20)
    df['20D Upper BB'], df['20D Lower BB'] = bollinger_bands(df, 20)

    df['1D Return'] = df['Close'].pct_change()
    df['3D Return'] = df['Close'].pct_change(3)
    df['5D Return'] = df['Close'].pct_change(5)
    df['10D Return'] = df['Close'].pct_change(10)
    df['15D Return'] = df['Close'].pct_change(15)

    return df

#####################################################################################################################################
# FEATURE  SCALING ##################################################################################################################
#####################################################################################################################################

def standard_scaler(df, cols, window=252, eps=1e-8):
    df_temp = df.copy()
    for col in cols:
        Rolling_Mean = df_temp[col].rolling(window=window).mean()
        Rolling_Standard_Deviation = df_temp[col].rolling(window=window).std(ddof=1)
        df_temp[f'scaled_{col}'] = (df_temp[col] - Rolling_Mean) / (Rolling_Standard_Deviation + eps)
    return df_temp

#####################################################################################################################################
# DATA MASSAGING ####################################################################################################################
#####################################################################################################################################

def create_sequences(df, feature_cols, sequence_length=30):
    """Create temporal sequences from features."""
    df_temp = df.copy()
    feature_cols_sequence = []
    
    for col in feature_cols:
        for i in range(sequence_length):
            col_name = f"{col}_T" if i == 0 else f"{col}_T-{i}"
            df_temp[col_name] = df_temp[col].shift(i)
            feature_cols_sequence.append(col_name)
    
    return df_temp, feature_cols_sequence

#####################################################################################################################################
# INPUT DATA FOR DL MODEL ###########################################################################################################
#####################################################################################################################################

def reshape_data(df, base_feature_cols, feature_cols_sequence, sequence_length=30):
    """Reshape data for LSTM model."""
    X_list = []

    for t in range(sequence_length, 0, -1):
        col_suffix = "" if t == 1 else f"-{t-1}"
        cols_t = [f"{col}_T{col_suffix}" for col in base_feature_cols]
        X_t = df[cols_t].values
        X_list.append(X_t)

    X = np.stack(X_list, axis=1)
    return X

#####################################################################################################################################
# MAIN PREDICTION FUNCTION ##########################################################################################################
#####################################################################################################################################

def process_and_predict(file_path, model_path="lstm_model_close_direction_t10.h5"):
    """
    Complete pipeline: load data, process features and make prediction.
    """
    try:
        # Load data
        df = load_csv(file_path)
        
        # Feature Engineering
        cols_reference = ['Date']
        cols_original = [col for col in df.columns if col not in cols_reference]
        
        df = create_features(df)
        
        cols_derived_indicators = [col for col in df.columns if col not in ['Date'] and col not in cols_original]
        
        # Feature Scaling
        columns_to_scale = [col for col in df.columns if col not in ['Date']]
        df = standard_scaler(df, cols=columns_to_scale, window=252)
        
        cols_scaled_original = [col for col in df.columns if col in [f'scaled_{cols}' for cols in cols_original]]
        cols_scaled_derived_indicators = [col for col in df.columns if col in [f'scaled_{cols}' for cols in cols_derived_indicators]]
        
        # Create Sequences
        df, cols_scaled_original_sequence = create_sequences(df, cols_scaled_original, sequence_length=30)
        df, cols_scaled_derived_indicators_sequence = create_sequences(df, cols_scaled_derived_indicators, sequence_length=30)
        
        # Drop NaN and prepare for prediction
        df = df.dropna().reset_index(drop=True)
        
        # Reshape data
        base_feature_cols = cols_scaled_original + cols_scaled_derived_indicators
        input_sequences = cols_scaled_original_sequence + cols_scaled_derived_indicators_sequence
        X = reshape_data(df, base_feature_cols, input_sequences, sequence_length=30)
                
        # Load model and make prediction
        model = tf.keras.models.load_model(model_path)
        X_latest = X[-1:, :, :]
        prediction_prob = model.predict(X_latest, verbose=0)[0, 0]
        prediction_direction = 1 if prediction_prob >= 0.5 else 0
        
        latest_date = df['Date'].iloc[-1]
        
        result = {
            "status": "success",
            "latest_date": latest_date.strftime("%Y-%m-%d"),
            "probability": float(prediction_prob),
            "direction": "UP ↑" if prediction_direction == 1 else "DOWN ↓",
            "confidence": f"{max(prediction_prob, 1-prediction_prob)*100:.2f}%",
            "rows_processed": len(df)
        }
        
        return result
        
    except Exception as e:
        return {
            "status": "error",
            "message": str(e)
        }
