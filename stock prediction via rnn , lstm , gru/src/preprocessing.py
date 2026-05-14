import numpy as np
import pandas as pd 
from sklearn.preprocessing import MinMaxScaler
import ta        
#used for technical indicators
def add_technical_indicator(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    
    # Ensure 'Close' is always a pandas Series
    close_series = pd.Series(df['Close'].values.flatten(), index=df.index)

    # Trend indicators
    df['SMA_20'] = close_series.rolling(window=20).mean()
    df['EMA_20'] = close_series.ewm(span=20, adjust=False).mean()

    # Momentum indicator
    df['RSI_14'] = ta.momentum.RSIIndicator(close=close_series, window=14).rsi()
    df['MACD']   = ta.trend.MACD(close=close_series).macd()

    # Volatility indicator
    bollinger = ta.volatility.BollingerBands(close=close_series, window=25, window_dev=2)
    df['BB_high'] = bollinger.bollinger_hband()
    df['BB_low']  = bollinger.bollinger_lband()

    # Returns
    df['Returns'] = close_series.pct_change()

    # Fill missing values
    df = df.fillna(0)
    return df


#function to scale data
def scaled_features(df : pd.DataFrame):
    scaler=MinMaxScaler()
    scaled_data=scaler.fit_transform(df)
    return scaled_data , scaler

def train_test_split_sequences(data, seq_length=30, split_ratio=0.8):
    train_size = int(len(data) * split_ratio)
    train_data = data[:train_size]
    test_data  = data[train_size:]

    X_train, Y_train = create_sequence(train_data, 30)
    X_test, Y_test   = create_sequence(test_data, 30)

    return X_train, Y_train, X_test, Y_test


#function to create time sequence for rnn , lstm , gru 

def create_sequence(data, seq_length=30):
    X, Y = [], []
    for i in range(seq_length, len(data)):
        X.append(data[i-seq_length:i, :])  # past seq_length steps
        Y.append(data[i, 0])               # predict 'Close' (first col)
    return np.array(X), np.array(Y)

# Preprocess pipeline
def preprocess_data(df: pd.DataFrame, seq_len=30, split_ratio=0.8):
    # Add TA features
    df = add_technical_indicator(df)

    # Select features
    features_columns = ['Close', 'Open', 'High', 'Low', 'Volume',
                        'SMA_20', 'EMA_20', 'RSI_14', 'MACD',
                        'BB_high', 'BB_low', 'Returns']
    df = df[features_columns]

    # Scale
    scaled_data, scaler = scaled_features(df)

    # Train/test split
    X_train, Y_train, X_test, Y_test = train_test_split_sequences(
        scaled_data, seq_length=30, split_ratio=0.8
    )

    return X_train, Y_train, X_test, Y_test, scaler



