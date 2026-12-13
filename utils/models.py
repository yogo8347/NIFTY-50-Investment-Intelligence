import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor
import streamlit as st

from utils.data_loader import engineer_features, FEATURE_COLS


def compute_metrics(y_true, y_pred, prev_close):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    actual_dir = np.sign(np.array(y_true) - np.array(prev_close))
    pred_dir = np.sign(np.array(y_pred) - np.array(prev_close))
    dir_acc = np.mean(actual_dir == pred_dir) * 100
    return {'MAE': mae, 'RMSE': rmse, 'R2': r2, 'Directional_Accuracy_%': dir_acc}


def naive_metrics(y_true, prev_close):
    """Metrics of the 'tomorrow equals today' forecast: the bar any price model has to clear.
    (Its directional accuracy is undefined, a forecast of no change has no direction.)"""
    m = compute_metrics(y_true, prev_close, prev_close)
    m['Directional_Accuracy_%'] = float('nan')
    return m


def skill_verdict(y_true, prev_close, preds):
    """Compare each model's MAE with the naive forecast and with always guessing 'up'.

    preds: {name: predictions}. Returns (beats_naive: {name: bool}, message).
    High R2 on a price LEVEL is not skill: the naive forecast usually scores 0.98+ too.
    """
    y, prev = np.asarray(y_true, float), np.asarray(prev_close, float)
    naive_mae = mean_absolute_error(y, prev)
    always_up = float(np.mean(y > prev) * 100)
    beats = {k: bool(mean_absolute_error(y, p) < naive_mae) for k, p in preds.items()}
    dir_acc = {k: float(np.mean(np.sign(np.asarray(p) - prev) == np.sign(y - prev)) * 100) for k, p in preds.items()}
    if not any(beats.values()):
        msg = (f"No model beats the naive 'tomorrow = today' forecast (MAE {naive_mae:.2f}). "
               f"Directional accuracy {', '.join(f'{k} {v:.1f}%' for k, v in dir_acc.items())} vs {always_up:.1f}% "
               f"for always guessing 'up'. Treat these forecasts as illustrative, not as trading signals.")
    else:
        good = ', '.join(k for k, v in beats.items() if v)
        msg = (f"{good} beat the naive forecast on MAE ({naive_mae:.2f}). Check directional accuracy "
               f"({', '.join(f'{k} {v:.1f}%' for k, v in dir_acc.items())}; always-up {always_up:.1f}%) "
               f"and re-test on other periods before relying on it.")
    return beats, msg


@st.cache_data(show_spinner=False)
def train_models(symbol, _stock_df):
    df_feat = engineer_features(_stock_df)
    df_feat[FEATURE_COLS] = df_feat[FEATURE_COLS].apply(pd.to_numeric, errors='coerce').ffill().fillna(0)

    n = len(df_feat)
    split_idx = int(n * 0.8)
    train = df_feat.iloc[:split_idx]
    test = df_feat.iloc[split_idx:]

    X_train, y_train = train[FEATURE_COLS], train['Target_Close']
    X_test, y_test = test[FEATURE_COLS], test['Target_Close']
    prev_close_test = test['Close']

    # Linear Regression
    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc = scaler.transform(X_test)
    lr = LinearRegression()
    lr.fit(X_train_sc, y_train)
    lr_pred = lr.predict(X_test_sc)
    lr_metrics = compute_metrics(y_test, lr_pred, prev_close_test)

    # XGBoost
    xgb = XGBRegressor(n_estimators=200, learning_rate=0.05, max_depth=4,
                        subsample=0.8, colsample_bytree=0.8, random_state=42, verbosity=0)
    xgb.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)
    xgb_pred = xgb.predict(X_test)
    xgb_metrics = compute_metrics(y_test, xgb_pred, prev_close_test)

    beats, verdict = skill_verdict(y_test, prev_close_test, {'Linear Regression': lr_pred, 'XGBoost': xgb_pred})
    importances = pd.Series(xgb.feature_importances_, index=FEATURE_COLS).sort_values(ascending=False)

    return {
        'test_df': test,
        'lr_pred': lr_pred,
        'xgb_pred': xgb_pred,
        'y_test': y_test,
        'prev_close': prev_close_test,
        'lr_metrics': lr_metrics,
        'xgb_metrics': xgb_metrics,
        'naive_metrics': naive_metrics(y_test, prev_close_test),
        'beats_naive': beats,
        'skill_verdict': verdict,
        'feature_importance': importances,
        'train_dates': (train['Date'].min(), train['Date'].max()),
        'test_dates': (test['Date'].min(), test['Date'].max()),
    }
