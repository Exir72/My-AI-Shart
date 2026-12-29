import ccxt
import yfinance as yf
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
import warnings
warnings.filterwarnings('ignore')

def fetch_market_data(market_type, symbol, timeframe, limit=300):
    """جلب بيانات السوق الحية للعملات أو المعادن والأسهم والصناديق"""
    if market_type == "العملات الرقمية (Crypto)":
        try:
            exchange = ccxt.kraken({'enableRateLimit': True})
            tf_map = {'5m': '5m', '15m': '15m', '1h': '1h', '4h': '4h', '1d': '1d'}
            ohlcv = exchange.fetch_ohlcv(symbol, timeframe=tf_map[timeframe], limit=limit)
            df = pd.DataFrame(ohlcv, columns=['timestamp', 'Open', 'High', 'Low', 'Close', 'Volume'])
            df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
            df.set_index('timestamp', inplace=True)
            return df
        except Exception:
            yf_sym = symbol.replace('/USDT', '-USD')
            period_map = {'5m': '5d', '15m': '15d', '1h': '60d', '4h': '180d', '1d': '2y'}
            yf_tf = '1h' if timeframe == '4h' else timeframe
            df = yf.download(yf_sym, period=period_map[timeframe], interval=yf_tf, progress=False)
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
            if timeframe == '4h':
                df = df.resample('4h').agg({'Open': 'first', 'High': 'max', 'Low': 'min', 'Close': 'last', 'Volume': 'sum'}).dropna()
            return df.tail(limit)
    else:
        period_map = {'5m': '5d', '15m': '15d', '1h': '60d', '4h': '180d', '1d': '2y'}
        yf_tf = '1h' if timeframe == '4h' else timeframe
        df = yf.download(symbol, period=period_map[timeframe], interval=yf_tf, progress=False)
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        if timeframe == '4h':
            df = df.resample('4h').agg({'Open': 'first', 'High': 'max', 'Low': 'min', 'Close': 'last', 'Volume': 'sum'}).dropna()
        return df.tail(limit)

def calculate_indicators_and_filters(df):
    """حساب الفلاتر الثلاثة، Order Flow، ومناطق الأوردر بلوك"""
    df = df.copy()
    
    # 1. حساب التقلب ATR
    high_low = df['High'] - df['Low']
    high_close = np.abs(df['High'] - df['Close'].shift())
    low_close = np.abs(df['Low'] - df['Close'].shift())
    tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    df['ATR'] = tr.rolling(14).mean().bfill()

    # 2. حساب تدفق الأوامر (Order Flow Delta & CVD)
    candle_range = (df['High'] - df['Low']).replace(0, np.nan)
    buy_pressure = (df['Close'] - df['Low']) / candle_range
    sell_pressure = (df['High'] - df['Close']) / candle_range
    df['Buy_Vol'] = df['Volume'] * buy_pressure.fillna(0.5)
    df['Sell_Vol'] = df['Volume'] * sell_pressure.fillna(0.5)
    df['Delta'] = df['Buy_Vol'] - df['Sell_Vol']
    df['CVD'] = df['Delta'].cumsum()

    # 3. الفلتر الأول: سحب السيولة (Liquidity Sweep)
    lookback = 12
    df['Prev_High'] = df['High'].rolling(lookback).max().shift(1)
    df['Prev_Low'] = df['Low'].rolling(lookback).min().shift(1)
    df['Bull_Sweep'] = (df['Low'] < df['Prev_Low']) & (df['Close'] > df['Prev_Low'])
    df['Bear_Sweep'] = (df['High'] > df['Prev_High']) & (df['Close'] < df['Prev_High'])

    # 4. الفلتر الثاني: الحركة الاندفاعية وكسر الهيكل (Displacement & BOS/MSS)
    body = np.abs(df['Close'] - df['Open'])
    df['Displacement'] = body > (df['ATR'] * 1.1)
    df['Bull_BOS'] = (df['Close'] > df['High'].rolling(8).max().shift(1)) & df['Displacement']
    df['Bear_BOS'] = (df['Close'] < df['Low'].rolling(8).min().shift(1)) & df['Displacement']

    # 5. الفلتر الثالث: فجوة القيمة العادلة (Fair Value Gap - FVG)
    df['Bull_FVG'] = df['Low'] > df['High'].shift(2)
    df['Bear_FVG'] = df['High'] < df['Low'].shift(2)

    # 6. تحديد الأوردر بلوك الحقيقي (تطابق الفلاتر الثلاثة + تدفق الأوامر)
    df['Bull_OB_Valid'] = False
    df['Bear_OB_Valid'] = False
    df['OB_Top'] = np.nan
    df['OB_Bottom'] = np.nan

    for i in range(5, len(df)):
        recent_bull_sweep = df['Bull_Sweep'].iloc[i-4:i+1].any()
        if recent_bull_sweep and df['Bull_BOS'].iloc[i] and df['Bull_FVG'].iloc[i] and df['Delta'].iloc[i] > 0:
            for j in range(i-1, max(i-5, 0), -1):
                if df['Close'].iloc[j] < df['Open'].iloc[j]:
                    df.loc[df.index[j], 'Bull_OB_Valid'] = True
                    df.loc[df.index[j], 'OB_Top'] = df['High'].iloc[j]
                    df.loc[df.index[j], 'OB_Bottom'] = df['Low'].iloc[j]
                    break

        recent_bear_sweep = df['Bear_Sweep'].iloc[i-4:i+1].any()
        if recent_bear_sweep and df['Bear_BOS'].iloc[i] and df['Bear_FVG'].iloc[i] and df['Delta'].iloc[i] < 0:
            for j in range(i-1, max(i-5, 0), -1):
                if df['Close'].iloc[j] > df['Open'].iloc[j]:
                    df.loc[df.index[j], 'Bear_OB_Valid'] = True
                    df.loc[df.index[j], 'OB_Top'] = df['High'].iloc[j]
                    df.loc[df.index[j], 'OB_Bottom'] = df['Low'].iloc[j]
                    break

    return df

def train_and_predict_ai(df):
    """نموذج الذكاء الاصطناعي للتعلم الذاتي وتحديد الإشارات والأهداف"""
    df = df.copy()
    
    df['Feat_Delta_Ratio'] = df['Delta'] / (df['Volume'] + 1e-9)
    df['Feat_Body_ATR'] = np.abs(df['Close'] - df['Open']) / (df['ATR'] + 1e-9)
    df['Feat_Vol_Ratio'] = df['Volume'] / (df['Volume'].rolling(20).mean() + 1e-9)
    df['Feat_Trend'] = (df['Close'] - df['Close'].rolling(20).mean()) / (df['ATR'] + 1e-9)

    future_max = df['High'].rolling(6).max().shift(-6)
    future_min = df['Low'].rolling(6).min().shift(-6)
    df['Target_Buy'] = ((future_max - df['Close']) > (df['ATR'] * 1.5)).astype(int)
    df['Target_Sell'] = ((df['Close'] - future_min) > (df['ATR'] * 1.5)).astype(int)

    features = ['Feat_Delta_Ratio', 'Feat_Body_ATR', 'Feat_Vol_Ratio', 'Feat_Trend']
    train_df = df.dropna(subset=features + ['Target_Buy', 'Target_Sell']).iloc[:-6]

    ai_accuracy = 0.0
    df['Buy_Signal'] = False
    df['Sell_Signal'] = False
    df['AI_Confidence'] = 0.0
    latest_setup = None

    if len(train_df) > 40:
        X = train_df[features]
        model_buy = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42)
        model_sell = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42)
        
        model_buy.fit(X, train_df['Target_Buy'])
        model_sell.fit(X, train_df['Target_Sell'])

        ai_accuracy = round((model_buy.score(X, train_df['Target_Buy']) + model_sell.score(X, train_df['Target_Sell'])) / 2 * 100, 1)

        active_bull_ob = None
        active_bear_ob = None

        for i in range(10, len(df)):
            if df['Bull_OB_Valid'].iloc[i]:
                active_bull_ob = (df['OB_Bottom'].iloc[i], df['OB_Top'].iloc[i])
            if df['Bear_OB_Valid'].iloc[i]:
                active_bear_ob = (df['OB_Bottom'].iloc[i], df['OB_Top'].iloc[i])

            row_feat = df[features].iloc[i:i+1].fillna(0)

            if active_bull_ob is not None:
                ob_bot, ob_top = active_bull_ob
                if df['Low'].iloc[i] <= ob_top and df['Close'].iloc[i] >= ob_bot:
                    prob_buy = model_buy.predict_proba(row_feat)[0][1] * 100
                    if prob_buy >= 52:
                        df.loc[df.index[i], 'Buy_Signal'] = True
                        df.loc[df.index[i], 'AI_Confidence'] = round(prob_buy, 1)
                        sl = ob_bot - (df['ATR'].iloc[i] * 0.5)
                        tp = df['Close'].iloc[i] + ((df['Close'].iloc[i] - sl) * 2.5)
                        latest_setup = {"type": "BUY", "entry": df['Close'].iloc[i], "sl": sl, "tp": tp, "conf": round(prob_buy, 1)}
                        active_bull_ob = None

            if active_bear_ob is not None:
                ob_bot, ob_top = active_bear_ob
                if df['High'].iloc[i] >= ob_bot and df['Close'].iloc[i] <= ob_top:
                    prob_sell = model_sell.predict_proba(row_feat)[0][1] * 100
                    if prob_sell >= 52:
                        df.loc[df.index[i], 'Sell_Signal'] = True
                        df.loc[df.index[i], 'AI_Confidence'] = round(prob_sell, 1)
                        sl = ob_top + (df['ATR'].iloc[i] * 0.5)
                        tp = df['Close'].iloc[i] - ((sl - df['Close'].iloc[i]) * 2.5)
                        latest_setup = {"type": "SELL", "entry": df['Close'].iloc[i], "sl": sl, "tp": tp, "conf": round(prob_sell, 1)}
                        active_bear_ob = None

    return df, ai_accuracy, latest_setup

def calculate_volume_profile(df, bins=24):
    """حساب نقطة التحكم POC ومنطقة القيمة VAH/VAL"""
    price_min = df['Low'].min()
    price_max = df['High'].max()
    bin_edges = np.linspace(price_min, price_max, bins + 1)
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
    vol_profile = np.zeros(bins)

    for _, row in df.iterrows():
        mask = (bin_centers >= row['Low']) & (bin_centers <= row['High'])
        if mask.any():
            vol_profile[mask] += row['Volume'] / mask.sum()
        else:
            idx = np.argmin(np.abs(bin_centers - row['Close']))
            vol_profile[idx] += row['Volume']

    poc_idx = np.argmax(vol_profile)
    poc_price = bin_centers[poc_idx]
    vah_price = np.percentile(bin_centers[vol_profile >= np.percentile(vol_profile, 70)], 90)
    val_price = np.percentile(bin_centers[vol_profile >= np.percentile(vol_profile, 70)], 10)
    return poc_price, vah_price, val_price
