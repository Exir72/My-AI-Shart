import streamlit as st
from streamlit_autorefresh import st_autorefresh
from streamlit_lightweight_charts import renderLightweightCharts
import yfinance as yf
import pandas as pd
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
import warnings

warnings.filterwarnings("ignore")
st.set_page_config(page_title="AI Live SMC Terminal", layout="wide", initial_sidebar_state="collapsed")
st_autorefresh(interval=2500, key="live_ws")

st.markdown("""<style>
.block-container{padding:0.5rem 1rem;max-width:100%}
header,footer{visibility:hidden}
.stApp{background:#090c10;color:#f0f6fc}
div[data-testid="metric-container"]{background:#161b22;border:1px solid #30363d;padding:8px 12px;border-radius:8px}
</style>""", unsafe_allow_html=True)

c_m, c_s, c_t = st.columns([1.2, 1.2, 1])
with c_m:
    m_type = st.selectbox("السوق", ["عملات رقمية", "معادن", "أسهم", "صناديق"], label_visibility="collapsed")
t_map = {
    "عملات رقمية": ["BTC-USD", "ETH-USD", "SOL-USD", "XRP-USD"],
    "معادن": ["GC=F", "SI=F", "PL=F"],
    "أسهم": ["NVDA", "AAPL", "TSLA", "MSFT"],
    "صناديق": ["SPY", "QQQ", "GLD", "IWM"]
}
with c_s:
    symbol = st.selectbox("الرمز", t_map[m_type], label_visibility="collapsed")
with c_t:
    tf = st.selectbox("الفريم", ["1m", "5m", "15m", "1h", "4h"], index=2, label_visibility="collapsed")

p_map = {"1m": "1d", "5m": "5d", "15m": "5d", "1h": "1mo", "4h": "3mo"}
df = yf.download(symbol, period=p_map[tf], interval=tf, progress=False)
if isinstance(df.columns, pd.MultiIndex): df.columns = df.columns.get_level_values(0)
df.dropna(inplace=True)

try:
    lp = yf.Ticker(symbol).fast_info.get('lastPrice')
    if lp and len(df) > 0:
        df.iloc[-1, df.columns.get_loc('Close')] = float(lp)
        df.iloc[-1, df.columns.get_loc('High')] = max(df['High'].iloc[-1], float(lp))
        df.iloc[-1, df.columns.get_loc('Low')] = min(df['Low'].iloc[-1], float(lp))
except Exception:
    pass

if df.empty or len(df) < 30:
    st.warning("جاري الاتصال بالسوق...")
    st.stop()

tr = pd.concat([df['High']-df['Low'], np.abs(df['High']-df['Close'].shift()), np.abs(df['Low']-df['Close'].shift())], axis=1).max(axis=1)
df['ATR'] = tr.rolling(14).mean().bfill()
vol = df['Volume'].replace(0, np.nan).ffill().fillna(1000)
b_rat = ((df['Close']-df['Low'])/(df['High']-df['Low']).replace(0, np.nan)).fillna(0.5)
df['Delta'] = (vol*b_rat) - (vol*(1-b_rat))

t = df.copy()
t['F1'], t['F2'], t['F3'], t['Target'] = np.abs(t['Close']-t['Open'])/t['ATR'], vol/vol.rolling(20).mean().bfill(), t['Delta']/(vol+1), (t['Close'].shift(-3)>t['Close']).astype(int)
tr_df = t.iloc[:-3].dropna()
clf = GradientBoostingClassifier(n_estimators=40, max_depth=3, random_state=42).fit(tr_df[['F1','F2','F3']], tr_df['Target'])
ai_conf = max(clf.predict_proba(t[['F1','F2','F3']].iloc[-1:].fillna(0))[0])*100
atr_m = 0.8 if ai_conf > 60 else 1.0

df = df.tail(150).copy()
times = [int(ts.timestamp()) for ts in df.index]
candles, vol_bars, markers = [], [], []
bull_ob, bear_ob = None, None

for i in range(len(df)):
    c_open, c_high, c_low, c_close = float(df['Open'].iloc[i]), float(df['High'].iloc[i]), float(df['Low'].iloc[i]), float(df['Close'].iloc[i])
    candles.append({"time": times[i], "open": c_open, "high": c_high, "low": c_low, "close": c_close})
    vol_bars.append({"time": times[i], "value": float(df['Delta'].iloc[i]), "color": "#00e676" if df['Delta'].iloc[i] >= 0 else "#ff1744"})

    if 8 <= i < len(df) - 3:
        p_low, p_high = df['Low'].iloc[i-7:i].min(), df['High'].iloc[i-7:i].max()
        # الفلاتر الثلاثة للشراء: سحب سيولة القاع + حركة اندفاعية وكسر هيكل + FVG
        if c_low <= p_low and c_close > p_low and (df['High'].iloc[i+1:i+4].max() - c_low) > atr_m * df['ATR'].iloc[i] and (df['Low'].iloc[i+2] > c_high or df['Close'].iloc[i+1:i+4].max() > p_high):
            bull_ob = (c_low, max(c_open, c_close))
        if bull_ob and c_low <= bull_ob[1] and c_close >= bull_ob[0]:
            markers.append({"time": times[i], "position": "belowBar", "color": "#00e676", "shape": "arrowUp", "text": "BUY"})
            bull_ob = None

        # الفلاتر الثلاثة للبيع: سحب سيولة القمة + حركة اندفاعية وكسر هيكل + FVG
        if c_high >= p_high and c_close < p_high and (c_high - df['Low'].iloc[i+1:i+4].min()) > atr_m * df['ATR'].iloc[i] and (df['High'].iloc[i+2] < c_low or df['Close'].iloc[i+1:i+4].min() < p_low):
            bear_ob = (min(c_open, c_close), c_high)
        if bear_ob and c_high >= bear_ob[0] and c_close <= bear_ob[1]:
            markers.append({"time": times[i], "position": "aboveBar", "color": "#ff1744", "shape": "arrowDown", "text": "SELL"})
            bear_ob = None

bins = np.linspace(df['Low'].min(), df['High'].max(), 20)
vp = [vol.loc[df.index][(df['Close'] >= bins[k]) & (df['Close'] < bins[k+1])].sum() for k in range(19)]
poc = float((bins[int(np.argmax(vp))] + bins[int(np.argmax(vp))+1]) / 2)

c_p, l_d = float(df['Close'].iloc[-1]), float(df['Delta'].iloc[-1])
k1, k2, k3, k4 = st.columns(4)
k1.metric("السعر الحي", f"{c_p:,.2f}", f"{((c_p - df['Open'].iloc[-1])/df['Open'].iloc[-1])*100:+.2f}%")
k2.metric("POC", f"{poc:,.2f}")
k3.metric("Order Flow", f"{l_d:,.0f}", "شراء" if l_d >= 0 else "بيع", delta_color="normal" if l_d >= 0 else "inverse")
k4.metric("AI Score", f"{ai_conf:.1f}%")

price_lines = [{"price": poc, "color": "#ffd600", "lineWidth": 1, "lineStyle": 2, "title": "POC"}]
if bull_ob: price_lines.append({"price": bull_ob[1], "color": "#00e676", "lineWidth": 2, "title": "Bull OB"})
if bear_ob: price_lines.append({"price": bear_ob[0], "color": "#ff1744", "lineWidth": 2, "title": "Bear OB"})

chart_opts = {
    "height": 640,
    "layout": {"background": {"type": "solid", "color": "#090c10"}, "textColor": "#d1d4dc"},
    "grid": {"vertLines": {"color": "#161b22"}, "horzLines": {"color": "#161b22"}},
    "rightPriceScale": {"borderColor": "#30363d"},
    "timeScale": {"borderColor": "#30363d", "timeVisible": True}
}
series = [
    {"type": "Candlestick", "data": candles, "markers": markers, "priceLines": price_lines,
     "options": {"upColor": "#00e676", "downColor": "#ff1744", "borderVisible": False, "wickUpColor": "#00e676", "wickDownColor": "#ff1744"}},
    {"type": "Histogram", "data": vol_bars, "options": {"priceFormat": {"type": "volume"}, "priceScaleId": "", "scaleMargins": {"top": 0.84, "bottom": 0}}}
]
renderLightweightCharts([{"chart": chart_opts, "series": series}], key="smc_chart")

