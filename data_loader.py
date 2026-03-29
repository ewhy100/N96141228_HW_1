import yfinance as yf
import pandas as pd
import warnings

def load_and_preprocess_data(ticker="^GSPC", start_date="2021-01-01", end_date="2025-12-31"):
    """
    從 yfinance 下載歷史股價資料，並處理成機器學習模型所需的特徵 (X) 與標籤 (y)。
    """
    print(f"Downloading data for {ticker} from {start_date} to {end_date}...")
    # 下載股價資料
    df = yf.download(ticker, start=start_date, end=end_date)
    
    # 檢查是否有資料
    if df.empty:
        raise ValueError("下載資料失敗或資料為空，請檢查網路連線或日期區間。")
        
    # yfinance 最近版本對於單一 ticker 也可能回傳多層次欄位(MultiIndex)
    if isinstance(df.columns, pd.MultiIndex):
        # 將外層(例如 Price)的欄位壓平
        df.columns = df.columns.droplevel(1)

    # 填補缺失值 (使用前向填充)
    # 使用 ffill() 替代 fillna(method='ffill') 以避免 Warning
    df = df.ffill()
    
    # 特徵工程：這裡我們簡單地使用前幾天的收盤價(Close)作為特徵，預測隔天的收盤價
    # 建立特徵：前 1 天到前 5 天的收盤價
    for i in range(1, 6):
        df[f'Close_lag_{i}'] = df['Close'].shift(i)
        
    # 目標變數：當天的收盤價 (Close)
    target_col = 'Target'
    df[target_col] = df['Close']
    
    # 移除因為 shift 產生的 NaN 列 (前 5 天的資料)
    df.dropna(inplace=True)
    
    return df

def split_data(df, train_start, train_end, test_start, test_end):
    """
    嚴格按照時間順序切割訓練集與測試集，避免 Look-ahead bias。
    """
    print(f"Splitting data... Train: {train_start} to {train_end}, Test: {test_start} to {test_end}")
    
    # 確保 index 是 datetime 格式以進行時間過濾
    df.index = pd.to_datetime(df.index)
    
    # 根據時間切分訓練集，這裡我們用 loc 取得指定區間，保證絕對是按時間順序，而且不打亂
    train_df = df.loc[train_start:train_end]
    test_df = df.loc[test_start:test_end]
    
    # 定義特徵欄位（包含 lag 的特徵）
    feature_cols = [col for col in df.columns if 'lag' in col]
    
    # 萃取出 X (特徵) 與 y (預測目標)
    X_train = train_df[feature_cols]
    y_train = train_df['Target']
    
    X_test = test_df[feature_cols]
    y_test = test_df['Target']
    
    # 保存測試集的日期，待會畫圖用
    test_dates = test_df.index
    
    return X_train, X_test, y_train, y_test, test_dates
