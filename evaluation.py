import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error
import os

def evaluate_and_plot(y_test, predictions_xgb, predictions_rf, test_dates):
    """
    統一使用 Mean Squared Error (MSE) 評估模型，並繪製預測與實際的比較圖。
    """
    # 1. 計算兩種模型的 MSE (Mean Squared Error) 作為成效評估指標
    mse_xgb = mean_squared_error(y_test, predictions_xgb)
    mse_rf = mean_squared_error(y_test, predictions_rf)
    
    print("-" * 40)
    print("Evaluation Results (MSE on Test Set):")
    print(f"XGBoost MSE:      {mse_xgb:,.2f}")
    print(f"Random Forest MSE: {mse_rf:,.2f}")
    print("-" * 40)
    
    # 2. 視覺化：畫出比較趨勢圖
    plt.figure(figsize=(14, 7))
    
    # 實際收盤價走勢
    plt.plot(test_dates, y_test, label="Actual Price (^GSPC)", color='black', linewidth=2)
    
    # XGBoost 預測走勢
    plt.plot(test_dates, predictions_xgb, label="XGBoost Prediction", color='blue', linestyle='--', alpha=0.8)
    
    # Random Forest 預測走勢
    plt.plot(test_dates, predictions_rf, label="Random Forest Prediction", color='red', linestyle='-.', alpha=0.8)
    
    # 設置圖表資訊
    plt.title("S&P 500 (^GSPC) Price Prediction (2025 Test Set)", fontsize=16)
    plt.xlabel("Date", fontsize=12)
    plt.ylabel("Price", fontsize=12)
    plt.legend(fontsize=12)
    plt.grid(True, linestyle=':', alpha=0.7)
    
    # 格式化 X 軸日期顯示
    plt.xticks(rotation=45)
    plt.tight_layout()
    
    # 儲存圖片至當前專案資料夾
    output_img = "prediction_comparison.png"
    plt.savefig(output_img, dpi=300)
    print(f"Plot correctly saved to '{os.path.abspath(output_img)}'")
