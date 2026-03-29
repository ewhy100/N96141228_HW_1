import pandas as pd
from data_loader import load_and_preprocess_data, split_data
from models import train_xgboost, train_random_forest
from evaluation import evaluate_and_plot

def main():
    print("=== S&P 500 Stock Price Prediction System ===")
    print("Task: XGBoost & Random Forest Comparison")
    
    # 1. 取得資料並進行前處理
    # 下載期間設定為 2021-01-01 至 2025-12-31，並處理缺失值、產生特徵
    try:
        df = load_and_preprocess_data(
            ticker="^GSPC", 
            start_date="2021-01-01", 
            end_date="2025-12-31"
        )
    except Exception as e:
        print(f"Error loading data: {e}")
        return
    
    # 2. 依照時間嚴格切割資料以避免 Look-ahead bias (絕對不打亂)
    # 訓練集：2021-01-01 ~ 2024-12-31
    # 測試集：2025-01-01 ~ 2025-12-31
    train_start = "2021-01-01"
    train_end = "2024-12-31"
    test_start = "2025-01-01"
    test_end = "2025-12-31"
    
    X_train, X_test, y_train, y_test, test_dates = split_data(
        df,
        train_start=train_start,
        train_end=train_end,
        test_start=test_start,
        test_end=test_end
    )
    
    if X_test.empty:
        print("Warning: 測試集為空！這可能是由於 yfinance 還沒有 2025 年的資料。")
        return
        
    print(f"Data Shapes -> X_train: {X_train.shape}, X_test: {X_test.shape}")
        
    # 3. 模型訓練與預測
    # 3.1 XGBoost 模型
    xgb_model = train_xgboost(X_train, y_train)
    predictions_xgb = xgb_model.predict(X_test)
    
    # 3.2 Random Forest 模型
    rf_model = train_random_forest(X_train, y_train)
    predictions_rf = rf_model.predict(X_test)
    
    # 4. 評估模型成效 (MSE) 並繪製預測圖表
    evaluate_and_plot(y_test, predictions_xgb, predictions_rf, test_dates)
    
    print("=== Pipeline Completed ===")

if __name__ == "__main__":
    main()
