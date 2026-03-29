from xgboost import XGBRegressor
from sklearn.ensemble import RandomForestRegressor

def train_xgboost(X_train, y_train):
    """
    訓練 XGBoost 迴歸模型。
    """
    print("Training XGBoost Regressor...")
    # 設定基礎參數
    model = XGBRegressor(n_estimators=100, learning_rate=0.1, random_state=42)
    model.fit(X_train, y_train)
    return model

def train_random_forest(X_train, y_train):
    """
    訓練 Random Forest 迴歸模型。
    """
    print("Training Random Forest Regressor...")
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    return model
