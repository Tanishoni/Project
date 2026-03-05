
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

# ── Optional: TensorFlow/Keras for LSTM ──────────────────────
try:
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import LSTM, Dense, Dropout
    LSTM_AVAILABLE = True
except ImportError:
    LSTM_AVAILABLE = False
    print("TensorFlow not installed. LSTM model will be skipped.")

# ── Optional: yfinance for live data ─────────────────────────
try:
    import yfinance as yf
    YFINANCE_AVAILABLE = True
except ImportError:
    YFINANCE_AVAILABLE = False
    print("yfinance not installed. Using synthetic data instead.")


# ============================================================
# 1.  DATA LOADING
# ============================================================

def load_stock_data(ticker="AAPL", start="2018-01-01", end="2023-12-31"):
    """Download real data via yfinance, or generate synthetic data."""
    if YFINANCE_AVAILABLE:
        print(f"\n📥 Downloading {ticker} data from Yahoo Finance...")
        df = yf.download(ticker, start=start, end=end)
        df.reset_index(inplace=True)
        print(f"✅ Downloaded {len(df)} rows")
    else:
        print("\n⚙️  Generating synthetic stock data...")
        np.random.seed(42)
        dates = pd.date_range(start=start, end=end, freq='B')
        n = len(dates)
        price = 150.0
        prices = []
        for _ in range(n):
            price *= (1 + np.random.normal(0.0003, 0.015))
            prices.append(price)
        df = pd.DataFrame({
            'Date':   dates,
            'Open':   [p * np.random.uniform(0.99, 1.01) for p in prices],
            'High':   [p * np.random.uniform(1.00, 1.02) for p in prices],
            'Low':    [p * np.random.uniform(0.98, 1.00) for p in prices],
            'Close':  prices,
            'Volume': np.random.randint(50_000_000, 150_000_000, n)
        })
        print(f"✅ Generated {len(df)} synthetic rows")
    return df


# ============================================================
# 2.  FEATURE ENGINEERING
# ============================================================

def add_technical_indicators(df):
    """Add Moving Averages, RSI, MACD, Bollinger Bands."""
    df = df.copy()
    close = df['Close']

    # Moving averages
    df['MA_7']  = close.rolling(7).mean()
    df['MA_20'] = close.rolling(20).mean()
    df['MA_50'] = close.rolling(50).mean()

    # Bollinger Bands (20-day)
    df['BB_mid']   = close.rolling(20).mean()
    df['BB_std']   = close.rolling(20).std()
    df['BB_upper'] = df['BB_mid'] + 2 * df['BB_std']
    df['BB_lower'] = df['BB_mid'] - 2 * df['BB_std']

    # RSI (14-day)
    delta = close.diff()
    gain  = delta.clip(lower=0).rolling(14).mean()
    loss  = (-delta.clip(upper=0)).rolling(14).mean()
    rs    = gain / (loss + 1e-9)
    df['RSI'] = 100 - (100 / (1 + rs))

    # MACD
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    df['MACD']        = ema12 - ema26
    df['MACD_signal'] = df['MACD'].ewm(span=9, adjust=False).mean()

    # Price changes
    df['Daily_Return']   = close.pct_change()
    df['Price_Change']   = close.diff()
    df['Volatility_10']  = close.rolling(10).std()

    # Lag features
    for lag in [1, 2, 3, 5]:
        df[f'Lag_{lag}'] = close.shift(lag)

    df.dropna(inplace=True)
    df.reset_index(drop=True, inplace=True)
    return df


# ============================================================
# 3.  HELPER — METRICS
# ============================================================

def print_metrics(name, y_true, y_pred):
    mse  = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mae  = mean_absolute_error(y_true, y_pred)
    r2   = r2_score(y_true, y_pred)
    print(f"\n{'─'*40}")
    print(f"  Model : {name}")
    print(f"  RMSE  : {rmse:.4f}")
    print(f"  MAE   : {mae:.4f}")
    print(f"  R²    : {r2:.4f}")
    print(f"{'─'*40}")
    return {'Model': name, 'RMSE': rmse, 'MAE': mae, 'R2': r2}


# ============================================================
# 4.  MODELS
# ============================================================

# ── 4a. Linear Regression ────────────────────────────────────
def run_linear_regression(X_train, X_test, y_train, y_test):
    print("\n🔵 Training Linear Regression...")
    scaler = MinMaxScaler()
    Xtr = scaler.fit_transform(X_train)
    Xte = scaler.transform(X_test)

    model = LinearRegression()
    model.fit(Xtr, y_train)
    preds = model.predict(Xte)
    return print_metrics("Linear Regression", y_test, preds), preds


# ── 4b. Random Forest ────────────────────────────────────────
def run_random_forest(X_train, X_test, y_train, y_test):
    print("\n🌲 Training Random Forest...")
    model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    return print_metrics("Random Forest", y_test, preds), preds


# ── 4c. LSTM ─────────────────────────────────────────────────
def run_lstm(df, look_back=60):
    if not LSTM_AVAILABLE:
        print("\n⚠️  Skipping LSTM (TensorFlow not available)")
        return None, None

    print("\n🧠 Training LSTM...")
    scaler = MinMaxScaler()
    scaled = scaler.fit_transform(df[['Close']])

    X, y = [], []
    for i in range(look_back, len(scaled)):
        X.append(scaled[i - look_back:i, 0])
        y.append(scaled[i, 0])
    X, y = np.array(X), np.array(y)
    X = X.reshape(X.shape[0], X.shape[1], 1)

    split = int(len(X) * 0.8)
    X_tr, X_te = X[:split], X[split:]
    y_tr, y_te = y[:split], y[split:]

    model = Sequential([
        LSTM(64, return_sequences=True, input_shape=(look_back, 1)),
        Dropout(0.2),
        LSTM(32, return_sequences=False),
        Dropout(0.2),
        Dense(16),
        Dense(1)
    ])
    model.compile(optimizer='adam', loss='mse')
    model.fit(X_tr, y_tr, epochs=10, batch_size=32,
              validation_split=0.1, verbose=0)

    preds_scaled = model.predict(X_te)
    preds  = scaler.inverse_transform(preds_scaled).flatten()
    y_true = scaler.inverse_transform(y_te.reshape(-1, 1)).flatten()
    return print_metrics("LSTM", y_true, preds), (y_true, preds)


# ============================================================
# 5.  VISUALISATION
# ============================================================

def plot_predictions(dates_test, y_test, preds_lr, preds_rf, ticker):
    plt.figure(figsize=(14, 6))
    plt.plot(dates_test, y_test,   label='Actual',            color='black',  lw=2)
    plt.plot(dates_test, preds_lr, label='Linear Regression', color='blue',   lw=1.5, linestyle='--')
    plt.plot(dates_test, preds_rf, label='Random Forest',     color='green',  lw=1.5, linestyle='-.')
    plt.title(f'{ticker} — Stock Price Prediction', fontsize=14)
    plt.xlabel('Date'); plt.ylabel('Price (USD)')
    plt.legend(); plt.grid(alpha=0.3); plt.tight_layout()
    plt.savefig('/mnt/user-data/outputs/stock_prediction/predictions_plot.png', dpi=150)
    plt.close()
    print("\n📊 Prediction plot saved.")


def plot_technical_indicators(df, ticker):
    fig, axes = plt.subplots(3, 1, figsize=(14, 12))

    # Price + MAs + Bollinger
    axes[0].plot(df['Date'], df['Close'],    label='Close',    color='black')
    axes[0].plot(df['Date'], df['MA_20'],    label='MA 20',    color='blue',   lw=1)
    axes[0].plot(df['Date'], df['MA_50'],    label='MA 50',    color='orange', lw=1)
    axes[0].fill_between(df['Date'], df['BB_lower'], df['BB_upper'],
                         alpha=0.1, color='purple', label='Bollinger Bands')
    axes[0].set_title('Price & Moving Averages'); axes[0].legend(fontsize=8)

    # RSI
    axes[1].plot(df['Date'], df['RSI'], color='purple')
    axes[1].axhline(70, color='red',   linestyle='--', lw=1)
    axes[1].axhline(30, color='green', linestyle='--', lw=1)
    axes[1].set_title('RSI (14)'); axes[1].set_ylim(0, 100)

    # MACD
    axes[2].plot(df['Date'], df['MACD'],        label='MACD',   color='blue')
    axes[2].plot(df['Date'], df['MACD_signal'], label='Signal', color='red', lw=1)
    axes[2].bar(df['Date'], df['MACD'] - df['MACD_signal'],
                label='Histogram', color='gray', alpha=0.4)
    axes[2].set_title('MACD'); axes[2].legend(fontsize=8)

    for ax in axes:
        ax.grid(alpha=0.3)
    fig.suptitle(f'{ticker} — Technical Indicators', fontsize=15, y=1.01)
    plt.tight_layout()
    plt.savefig('/mnt/user-data/outputs/stock_prediction/technical_indicators.png', dpi=150)
    plt.close()
    print("📈 Technical indicators plot saved.")


def plot_metrics_comparison(results):
    models = [r['Model'] for r in results]
    rmse   = [r['RMSE']  for r in results]
    r2     = [r['R2']    for r in results]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    colors = ['#4C72B0', '#55A868', '#C44E52'][:len(models)]

    axes[0].bar(models, rmse, color=colors)
    axes[0].set_title('RMSE (lower is better)'); axes[0].set_ylabel('RMSE')

    axes[1].bar(models, r2, color=colors)
    axes[1].set_title('R² Score (higher is better)'); axes[1].set_ylabel('R²')

    for ax in axes:
        ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig('/mnt/user-data/outputs/stock_prediction/model_comparison.png', dpi=150)
    plt.close()
    print("📉 Model comparison plot saved.")


# ============================================================
# 6.  MAIN PIPELINE
# ============================================================

def main():
    TICKER = "AAPL"
    print("=" * 55)
    print("   📈 STOCK MARKET PRICE PREDICTION SYSTEM")
    print("=" * 55)

    # Load & engineer features
    df_raw = load_stock_data(ticker=TICKER)
    df     = add_technical_indicators(df_raw)

    print(f"\nDataset shape after feature engineering: {df.shape}")
    print(df[['Date', 'Close', 'MA_20', 'RSI', 'MACD']].tail(5).to_string(index=False))

    # Plot technical indicators
    plot_technical_indicators(df, TICKER)

    # ── Prepare ML features ──────────────────────────────────
    feature_cols = ['Open', 'High', 'Low', 'Volume',
                    'MA_7', 'MA_20', 'MA_50',
                    'RSI', 'MACD', 'MACD_signal',
                    'BB_upper', 'BB_lower',
                    'Daily_Return', 'Volatility_10',
                    'Lag_1', 'Lag_2', 'Lag_3', 'Lag_5']

    X = df[feature_cols].values
    y = df['Close'].values

    split = int(len(X) * 0.8)
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]
    dates_test = df['Date'].values[split:]

    print(f"\nTrain size: {len(X_train)} | Test size: {len(X_test)}")

    # ── Run models ───────────────────────────────────────────
    results = []

    metrics_lr, preds_lr = run_linear_regression(X_train, X_test, y_train, y_test)
    results.append(metrics_lr)

    metrics_rf, preds_rf = run_random_forest(X_train, X_test, y_train, y_test)
    results.append(metrics_rf)

    lstm_result, lstm_data = run_lstm(df)
    if lstm_result:
        results.append(lstm_result)

    # ── Visualise ────────────────────────────────────────────
    plot_predictions(dates_test, y_test, preds_lr, preds_rf, TICKER)
    plot_metrics_comparison(results)

    # ── Summary table ────────────────────────────────────────
    print("\n" + "=" * 55)
    print("   📋 FINAL MODEL COMPARISON")
    print("=" * 55)
    summary = pd.DataFrame(results)
    print(summary.to_string(index=False))

    # Save summary CSV
    summary.to_csv('/mnt/user-data/outputs/stock_prediction/model_summary.csv', index=False)
    print("\n✅ model_summary.csv saved.")
    print("\n🎉 All done! Check the output folder for plots and CSV.")


if __name__ == "__main__":
    main()
