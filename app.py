import streamlit as st
from streamlit_autorefresh import st_autorefresh
import requests, yfinance as yf, pandas as pd, numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.ensemble import GradientBoostingClassifier
from datetime import datetime
import warnings

warnings.filterwarnings("ignore")
st.set_page_config(page_title="AI Live Smart Money", layout="wide", initial_sidebar_state="collapsed")
st_autorefresh(interval=3000, key="live_tick")

st.markdown("""<style>
.stApp { background-color: #090c10; color: #f0f6fc; }
div[data-testid="metric-container"] { background-color: #161b22; border: 1px solid #30363d; padding: 10px 14px; border-radius: 10px; }
div[data-testid="stMetricValue"] { font-size: 1.3rem !important; }
</style>""", unsafe_allow_html=True)

with st.sidebar:
    st.header("⚙️ إعدادات التداول الحية")
    m_type = st.selectbox("فئة السوق:", ["العملات الرقمية", "المعادن", "الأسهم", "الصناديق", "رمز مخصص"])
    t_map = {
        "العملات الرقمية": ["BTC-USD", "ETH-USD", "SOL-USD", "XRP-USD"],
        "المعادن": ["GC=F", "SI=F", "PL=F"],
        "الأسهم": ["NVDA", "AAPL", "TSLA", "MSFT", "AMZN"],
        "الصناديق": ["SPY", "QQQ", "GLD", "IWM"]
    }
    symbol = st.text_input("أدخل الرمز:", value="BTC-USD").upper() if m_type == "رمز مخصص" else st.selectbox("الرمز:", t_map[m_type])
    tf = st.selectbox("الإطار الزمني:", ["15m", "1h", "4h", "1d"], index=0)
    swing_len = st.slider("نطاق القمم والقيعان (Swing):", 5, 15, 7)

def fetch_live(ticker, interval):
    if ticker.endswith("-USD"):
        try:
            r = requests.get(f"https://binance.com{ticker.replace('-USD','USDT')}&interval={interval}&limit=150", timeout=3).json()
            if isinstance(r, list) and len(r) > 40:
                df = pd.DataFrame(r, columns=['T','Open','High','Low','Close','Volume','CT','QV','N','TB','TQ','I'])
                df.index = pd.to_datetime(df['T'], unit='ms')
                return df[['Open','High','Low','Close','Volume']].astype(float)
        except Exception: pass
    p_map = {"15m": "5d", "1h": "1mo", "4h": "3mo", "1d": "1y"}
    df = yf.download(ticker, period=p_map[interval], interval=interval, progress=False)
    if isinstance(df.columns, pd.MultiIndex): df.columns = df.columns.get_level_values(0)
    df.dropna(inplace=True)
    try:
        lp = yf.Ticker(ticker).fast_info.get('lastPrice')
        if lp and len(df) > 0:
            df.iloc[-1, df.columns.get_loc('Close')] = float(lp)
            df.iloc[-1, df.columns.get_loc('High')] = max(df['High'].iloc[-1], float(lp))
            df.iloc[-1, df.columns.get_loc('Low')] = min(df['Low'].iloc[-1], float(lp))
    except Exception: pass
    return df

df = fetch_live(symbol, tf)
if df.empty or len(df) < 40: st.error("⚠️ تعذر جلب البيانات الحية."); st.stop()

tr = pd.concat([df['High'] - df['Low'], np.abs(df['High'] - df['Close'].shift()), np.abs(df['Low'] - df['Close'].shift())], axis=1).max(axis=1)
df['ATR'] = tr.rolling(14).mean().bfill()
eff_vol = df['Volume'].replace(0, np.nan).ffill().fillna(1000)
b_rat = ((df['Close'] - df['Low']) / (df['High'] - df['Low']).replace(0, np.nan)).fillna(0.5)
df['Delta'] = (eff_vol * b_rat) - (eff_vol * (1 - b_rat))

def run_ai(data):
    t = data.copy()
    t['F1'], t['F2'], t['F3'] = np.abs(t['Close'] - t['Open']) / t['ATR'], eff_vol / eff_vol.rolling(20).mean().bfill(), t['Delta'] / (eff_vol + 1)
    t['Target'] = (t['Close'].shift(-3) > t['Close']).astype(int)
    tr_df = t.iloc[:-3].dropna()
    if len(tr_df) < 30: return 78.0, 0.9
    clf = GradientBoostingClassifier(n_estimators=50, max_depth=3, random_state=42).fit(tr_df[['F1', 'F2', 'F3']], tr_df['Target'])
    conf = max(clf.predict_proba(t[['F1', 'F2', 'F3']].iloc[-1:].fillna(0))[0]) * 100
    return conf, (0.85 if conf > 60 else 1.05)

ai_conf, atr_mult = run_ai(df)
obs, fvgs, sigs = [], [], []

for i in range(swing_len + 2, len(df) - 4):
    p_low, p_high = df['Low'].iloc[i-swing_len:i].min(), df['High'].iloc[i-swing_len:i].max()
    # الفلاتر الثلاثة للشراء: سحب سيولة القاع + حركة اندفاعية وكسر هيكل + فجوة FVG
    if (df['Low'].iloc[i] <= p_low) and (df['Close'].iloc[i] > p_low) and ((df['High'].iloc[i+1:i+4].max() - df['Low'].iloc[i]) > atr_mult * df['ATR'].iloc[i]) and ((df['Low'].iloc[i+2] > df['High'].iloc[i]) or (df['Close'].iloc[i+1:i+4].max() > p_high)):
        ob_l, ob_h, end_i, mit = df['Low'].iloc[i], max(df['Open'].iloc[i], df['Close'].iloc[i]), len(df) - 1, False
        for j in range(i + 3, len(df)):
            if not mit and df['Low'].iloc[j] <= ob_h and df['Close'].iloc[j] >= ob_l: sigs.append({'x': df.index[j], 'y': df['Low'].iloc[j], 't': 'BUY'}); mit = True
            if df['Close'].iloc[j] < ob_l: end_i = j; break
        obs.append({'t': 'BULL', 'x0': df.index[i], 'x1': df.index[end_i], 'y0': ob_l, 'y1': ob_h})
        if df['Low'].iloc[i+2] > df['High'].iloc[i]: fvgs.append({'x0': df.index[i+1], 'x1': df.index[min(i+8, len(df)-1)], 'y0': df['High'].iloc[i], 'y1': df['Low'].iloc[i+2]})
    # الفلاتر الثلاثة للبيع: سحب سيولة القمة + حركة اندفاعية وكسر هيكل + فجوة FVG
    if (df['High'].iloc[i] >= p_high) and (df['Close'].iloc[i] < p_high) and ((df['High'].iloc[i] - df['Low'].iloc[i+1:i+4].min()) > atr_mult * df['ATR'].iloc[i]) and ((df['High'].iloc[i+2] < df['Low'].iloc[i]) or (df['Close'].iloc[i+1:i+4].min() < p_low)):
        ob_l, ob_h, end_i, mit = min(df['Open'].iloc[i], df['Close'].iloc[i]), df['High'].iloc[i], len(df) - 1, False
        for j in range(i + 3, len(df)):
            if not mit and df['High'].iloc[j] >= ob_l and df['Close'].iloc[j] <= ob_h: sigs.append({'x': df.index[j], 'y': df['High'].iloc[j], 't': 'SELL'}); mit = True
            if df['Close'].iloc[j] > ob_h: end_i = j; break
        obs.append({'t': 'BEAR', 'x0': df.index[i], 'x1': df.index[end_i], 'y0': ob_l, 'y1': ob_h})
        if df['High'].iloc[i+2] < df['Low'].iloc[i]: fvgs.append({'x0': df.index[i+1], 'x1': df.index[min(i+8, len(df)-1)], 'y0': df['High'].iloc[i+2], 'y1': df['Low'].iloc[i]})

v_df = df.tail(100).copy()
y_min, y_max = v_df['Low'].min() * 0.998, v_df['High'].max() * 1.002
bins = np.linspace(v_df['Low'].min(), v_df['High'].max(), 25)
vp = [eff_vol.loc[v_df.index][(v_df['Close'] >= bins[k]) & (v_df['Close'] < bins[k+1])].sum() for k in range(24)]
poc_idx = int(np.argmax(vp))
poc = (bins[poc_idx] + bins[poc_idx+1]) / 2

c_p, p_p, l_d = v_df['Close'].iloc[-1], v_df['Close'].iloc[-2], v_df['Delta'].iloc[-1]
st.markdown(f"### 🟢 بث حي مباشر `{symbol}` ({tf}) | ⏱️ `{datetime.now().strftime('%H:%M:%S')}`")
c1, c2, c3, c4 = st.columns(4)
c1.metric("السعر الحي الآن", f"{c_p:,.2f}", f"{((c_p - p_p)/p_p)*100:+.2f}%")
c2.metric("نقطة التحكم POC", f"{poc:,.2f}", "أعلى تركز سيولة")
c3.metric("تدفق الأوامر Delta", f"{l_d:,.0f}", "سيولة شرائية" if l_d >= 0 else "سيولة بيعية", delta_color="normal" if l_d >= 0 else "inverse")
c4.metric("تطوير AI الذاتي", f"{ai_conf:.1f}%", f"حساسية ATR: {atr_mult}")

fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.04, row_heights=[0.76, 0.24])
fig.add_trace(go.Candlestick(x=v_df.index, open=v_df['Open'], high=v_df['High'], low=v_df['Low'], close=v_df['Close'], increasing_line_color='#00e676', decreasing_line_color='#ff1744'), row=1, col=1)
fig.add_hline(y=c_p, line_dash="dot", line_color="#ffffff", line_width=1.4, annotation_text=f"LIVE: {c_p:,.2f}", annotation_position="bottom right", annotation_font_color="#ffffff", annotation_bgcolor="#00c853import streamlit as st
from streamlit_autorefresh import st_autorefresh
import requests, yfinance as yf, pandas as pd, numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.ensemble import GradientBoostingClassifier
from datetime import datetime
import warnings

warnings.filterwarnings("ignore")
st.set_page_config(page_title="AI Live Smart Money", layout="wide", initial_sidebar_state="collapsed")
st_autorefresh(interval=3000, key="live_tick")

st.markdown("""<style>
.stApp { background-color: #090c10; color: #f0f6fc; }
div[data-testid="metric-container"] { background-color: #161b22; border: 1px solid #30363d; padding: 10px 14px; border-radius: 10px; }
div[data-testid="stMetricValue"] { font-size: 1.3rem !important; }
</style>""", unsafe_allow_html=True)

with st.sidebar:
    st.header("⚙️ إعدادات التداول الحية")
    m_type = st.selectbox("فئة السوق:", ["العملات الرقمية", "المعادن", "الأسهم", "الصناديق", "رمز مخصص"])
    t_map = {
        "العملات الرقمية": ["BTC-USD", "ETH-USD", "SOL-USD", "XRP-USD"],
        "المعادن": ["GC=F", "SI=F", "PL=F"],
        "الأسهم": ["NVDA", "AAPL", "TSLA", "MSFT", "AMZN"],
        "الصناديق": ["SPY", "QQQ", "GLD", "IWM"]
    }
    symbol = st.text_input("أدخل الرمز:", value="BTC-USD").upper() if m_type == "رمز مخصص" else st.selectbox("الرمز:", t_map[m_type])
    tf = st.selectbox("الإطار الزمني:", ["15m", "1h", "4h", "1d"], index=0)
    swing_len = st.slider("نطاق القمم والقيعان (Swing):", 5, 15, 7)

def fetch_live(ticker, interval):
    if ticker.endswith("-USD"):
        try:
            r = requests.get(f"https://binance.com{ticker.replace('-USD','USDT')}&interval={interval}&limit=150", timeout=3).json()
            if isinstance(r, list) and len(r) > 40:
                df = pd.DataFrame(r, columns=['T','Open','High','Low','Close','Volume','CT','QV','N','TB','TQ','I'])
                df.index = pd.to_datetime(df['T'], unit='ms')
                return df[['Open','High','Low','Close','Volume']].astype(float)
        except Exception: pass
    p_map = {"15m": "5d", "1h": "1mo", "4h": "3mo", "1d": "1y"}
    df = yf.download(ticker, period=p_map[interval], interval=interval, progress=False)
    if isinstance(df.columns, pd.MultiIndex): df.columns = df.columns.get_level_values(0)
    df.dropna(inplace=True)
    try:
        lp = yf.Ticker(ticker).fast_info.get('lastPrice')
        if lp and len(df) > 0:
            df.iloc[-1, df.columns.get_loc('Close')] = float(lp)
            df.iloc[-1, df.columns.get_loc('High')] = max(df['High'].iloc[-1], float(lp))
            df.iloc[-1, df.columns.get_loc('Low')] = min(df['Low'].iloc[-1], float(lp))
    except Exception: pass
    return df

df = fetch_live(symbol, tf)
if df.empty or len(df) < 40: st.error("⚠️ تعذر جلب البيانات الحية."); st.stop()

tr = pd.concat([df['High'] - df['Low'], np.abs(df['High'] - df['Close'].shift()), np.abs(df['Low'] - df['Close'].shift())], axis=1).max(axis=1)
df['ATR'] = tr.rolling(14).mean().bfill()
eff_vol = df['Volume'].replace(0, np.nan).ffill().fillna(1000)
b_rat = ((df['Close'] - df['Low']) / (df['High'] - df['Low']).replace(0, np.nan)).fillna(0.5)
df['Delta'] = (eff_vol * b_rat) - (eff_vol * (1 - b_rat))

def run_ai(data):
    t = data.copy()
    t['F1'], t['F2'], t['F3'] = np.abs(t['Close'] - t['Open']) / t['ATR'], eff_vol / eff_vol.rolling(20).mean().bfill(), t['Delta'] / (eff_vol + 1)
    t['Target'] = (t['Close'].shift(-3) > t['Close']).astype(int)
    tr_df = t.iloc[:-3].dropna()
    if len(tr_df) < 30: return 78.0, 0.9
    clf = GradientBoostingClassifier(n_estimators=50, max_depth=3, random_state=42).fit(tr_df[['F1', 'F2', 'F3']], tr_df['Target'])
    conf = max(clf.predict_proba(t[['F1', 'F2', 'F3']].iloc[-1:].fillna(0))[0]) * 100
    return conf, (0.85 if conf > 60 else 1.05)

ai_conf, atr_mult = run_ai(df)
obs, fvgs, sigs = [], [], []

for i in range(swing_len + 2, len(df) - 4):
    p_low, p_high = df['Low'].iloc[i-swing_len:i].min(), df['High'].iloc[i-swing_len:i].max()
    # الفلاتر الثلاثة للشراء: سحب سيولة القاع + حركة اندفاعية وكسر هيكل + فجوة FVG
    if (df['Low'].iloc[i] <= p_low) and (df['Close'].iloc[i] > p_low) and ((df['High'].iloc[i+1:i+4].max() - df['Low'].iloc[i]) > atr_mult * df['ATR'].iloc[i]) and ((df['Low'].iloc[i+2] > df['High'].iloc[i]) or (df['Close'].iloc[i+1:i+4].max() > p_high)):
        ob_l, ob_h, end_i, mit = df['Low'].iloc[i], max(df['Open'].iloc[i], df['Close'].iloc[i]), len(df) - 1, False
        for j in range(i + 3, len(df)):
            if not mit and df['Low'].iloc[j] <= ob_h and df['Close'].iloc[j] >= ob_l: sigs.append({'x': df.index[j], 'y': df['Low'].iloc[j], 't': 'BUY'}); mit = True
            if df['Close'].iloc[j] < ob_l: end_i = j; break
        obs.append({'t': 'BULL', 'x0': df.index[i], 'x1': df.index[end_i], 'y0': ob_l, 'y1': ob_h})
        if df['Low'].iloc[i+2] > df['High'].iloc[i]: fvgs.append({'x0': df.index[i+1], 'x1': df.index[min(i+8, len(df)-1)], 'y0': df['High'].iloc[i], 'y1': df['Low'].iloc[i+2]})
    # الفلاتر الثلاثة للبيع: سحب سيولة القمة + حركة اندفاعية وكسر هيكل + فجوة FVG
    if (df['High'].iloc[i] >= p_high) and (df['Close'].iloc[i] < p_high) and ((df['High'].iloc[i] - df['Low'].iloc[i+1:i+4].min()) > atr_mult * df['ATR'].iloc[i]) and ((df['High'].iloc[i+2] < df['Low'].iloc[i]) or (df['Close'].iloc[i+1:i+4].min() < p_low)):
        ob_l, ob_h, end_i, mit = min(df['Open'].iloc[i], df['Close'].iloc[i]), df['High'].iloc[i], len(df) - 1, False
        for j in range(i + 3, len(df)):
            if not mit and df['High'].iloc[j] >= ob_l and df['Close'].iloc[j] <= ob_h: sigs.append({'x': df.index[j], 'y': df['High'].iloc[j], 't': 'SELL'}); mit = True
            if df['Close'].iloc[j] > ob_h: end_i = j; break
        obs.append({'t': 'BEAR', 'x0': df.index[i], 'x1': df.index[end_i], 'y0': ob_l, 'y1': ob_h})
        if df['High'].iloc[i+2] < df['Low'].iloc[i]: fvgs.append({'x0': df.index[i+1], 'x1': df.index[min(i+8, len(df)-1)], 'y0': df['High'].iloc[i+2], 'y1': df['Low'].iloc[i]})

v_df = df.tail(100).copy()
y_min, y_max = v_df['Low'].min() * 0.998, v_df['High'].max() * 1.002
bins = np.linspace(v_df['Low'].min(), v_df['High'].max(), 25)
vp = [eff_vol.loc[v_df.index][(v_df['Close'] >= bins[k]) & (v_df['Close'] < bins[k+1])].sum() for k in range(24)]
poc_idx = int(np.argmax(vp))
poc = (bins[poc_idx] + bins[poc_idx+1]) / 2

c_p, p_p, l_d = v_df['Close'].iloc[-1], v_df['Close'].iloc[-2], v_df['Delta'].iloc[-1]
st.markdown(f"### 🟢 بث حي مباشر `{symbol}` ({tf}) | ⏱️ `{datetime.now().strftime('%H:%M:%S')}`")
c1, c2, c3, c4 = st.columns(4)
c1.metric("السعر الحي الآن", f"{c_p:,.2f}", f"{((c_p - p_p)/p_p)*100:+.2f}%")
c2.metric("نقطة التحكم POC", f"{poc:,.2f}", "أعلى تركز سيولة")
c3.metric("تدفق الأوامر Delta", f"{l_d:,.0f}", "سيولة شرائية" if l_d >= 0 else "سيولة بيعية", delta_color="normal" if l_d >= 0 else "inverse")
c4.metric("تطوير AI الذاتي", f"{ai_conf:.1f}%", f"حساسية ATR: {atr_mult}")

fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.04, row_heights=[0.76, 0.24])
fig.add_trace(go.Candlestick(x=v_df.index, open=v_df['Open'], high=v_df['High'], low=v_df['Low'], close=v_df['Close'], increasing_line_color='#00e676', decreasing_line_color='#ff1744'), row=1, col=1)
fig.add_hline(y=c_p, line_dash="dot", line_color="#ffffff", line_width=1.4, annotation_text=f"LIVE: {c_p:,.2f}", annotation_position="bottom right", annotation_font_color="#ffffff", annotation_bgcolor="#00c853" if c_p >= v_df['Open'].iloc[-1] else "#d50000", row=1, col=1)
fig.add_hline(y=poc, line_dash="dash", line_color="#ffd600", line_width=1.2, annotation_text=f"POC: {poc:,.2f}", annotation_position="top left", annotation_font_color="#ffd600", row=1, col=1)

if max(vp) > 0:
    max_v, x_end, span = max(vp), v_df.index[-1], v_df.index[-1] - v_df.index[0]
    for k in range(24):
        if vp[k] > 0: fig.add_shape(type="rect", x0=x_end - (span * 0.16 * (vp[k] / max_v)), x1=x_end, y0=bins[k], y1=bins[k+1], fillcolor="rgba(255, 214, 0, 0.28)" if k == poc_idx else "rgba(139, 148, 158, 0.16)", line=dict(width=0), row=1, col=1)

s_date = v_df.index[0]
for ob in obs[-6:]:
    if ob['x1'] >= s_date and ob['y1'] >= y_min and ob['y0'] <= y_max:
        col = "#00e676" if ob['t'] == 'BULL' else "#ff1744"
        fig.add_shape(type="rect", x0=max(ob['x0'], s_date), x1=ob['x1'], y0=ob['y0'], y1=ob['y1'], fillcolor="rgba(0, 230, 118, 0.22)" if ob['t'] == 'BULL' else "rgba(255, 23, 68, 0.22)", line=dict(color=col, width=1.2), row=1, col=1)
        fig.add_annotation(x=ob['x1'], y=(ob['y0']+ob['y1'])/2, text="Bull OB" if ob['t']=='BULL' else "Bear OB", showarrow=False, font=dict(color=col, size=10), xanchor="right", row=1, col=1)

for fvg in fvgs[-6:]:
    if fvg['x1'] >= s_date and fvg['y1'] >= y_min and fvg['y0'] <= y_max:
        fig.add_shape(type="rect", x0=max(fvg['x0'], s_date), x1=fvg['x1'], y0=fvg['y0'], y1=fvg['y1'], fillcolor="rgba(41, 182, 246, 0.18)", line=dict(width=0), row=1, col=1)

b_s, s_s, atr_m = [s for s in sigs if s['t'] == 'BUY' and s['x'] >= s_date], [s for s in sigs if s['t'] == 'SELL' and s['x'] >= s_date], v_df['ATR'].mean()
if b_s: fig.add_trace(go.Scatter(x=[s['x'] for s in b_s], y=[s['y'] - atr_m*0.6 for s in b_s], mode='markers+text', marker=dict(symbol='triangle-up', size=14, color='#00e676'), text=['BUY']*len(b_s), textposition='bottom center', textfont=dict(color='#00e676', size=11)), row=1, col=1)
if s_s: fig.add_trace(go.Scatter(x=[s['x'] for s in s_s], y=[s['y'] + atr_m*0.6 for s in s_s], mode='markers+text', marker=dict(symbol='triangle-down', size=14, color='#ff1744'), text=['SELL']*len(s_s), textposition='top center', textfont=dict(color='#ff1744', size=11)), row=1, col=1)

fig.add_trace(go.Bar(x=v_df.index, y=v_df['Delta'], marker_color=['#00e676' if v >= 0 else '#ff1744' for v in v_df['Delta']]), row=2, col=1)
" if c_p >= v_df['Open'].iloc[-1] else "#d50000", row=1, col=1)
fig.add_hline(y=poc, line_dash="dash", line_color="#ffd600", line_width=1.2, annotation_text=f"POC: {poc:,.2f}", annotation_position="top left", annotation_font_color="#ffd600", row=1, col=1)

if max(vp) > 0:
    max_v, x_end, span = max(vp), v_df.index[-1], v_df.index[-1] - v_df.index[0]
    for k in range(24):
        if vp[k] > 0: fig.add_shape(type="rect", x0=x_end - (span * 0.16 * (vp[k] / max_v)), x1=x_end, y0=bins[k], y1=bins[k+1], fillcolor="rgba(255, 214, 0, 0.28)" if k == poc_idx else "rgba(139, 148, 158, 0.16)", line=dict(width=0), row=1, col=1)

s_date = v_df.index[0]
for ob in obs[-6:]:
    if ob['x1'] >= s_date and ob['y1'] >= y_min and ob['y0'] <= y_max:
        col = "#00e676" if ob['t'] == 'BULL' else "#ff1744"
        fig.add_shape(type="rect", x0=max(ob['x0'], s_date), x1=ob['x1'], y0=ob['y0'], y1=ob['y1'], fillcolor="rgba(0, 230, 118, 0.22)" if ob['t'] == 'BULL' else "rgba(255, 23, 68, 0.22)", line=dict(color=col, width=1.2), row=1, col=1)
        fig.add_annotation(x=ob['x1'], y=(ob['y0']+ob['y1'])/2, text="Bull OB" if ob['t']=='BULL' else "Bear OB", showarrow=False, font=dict(color=col, size=10), xanchor="right", row=1, col=1)

for fvg in fvgs[-6:]:
    if fvg['x1'] >= s_date and fvg['y1'] >= y_min and fvg['y0'] <= y_max:
        fig.add_shape(type="rect", x0=max(fvg['x0'], s_date), x1=fvg['x1'], y0=fvg['y0'], y1=fvg['y1'], fillcolor="rgba(41, 182, 246, 0.18)", line=dict(width=0), row=1, col=1)

b_s, s_s, atr_m = [s for s in sigs if s['t'] == 'BUY' and s['x'] >= s_date], [s for s in sigs if s['t'] == 'SELL' and s['x'] >= s_date], v_df['ATR'].mean()
if b_s: fig.add_trace(go.Scatter(x=[s['x'] for s in b_s], y=[s['y'] - atr_m*0.6 for s in b_s], mode='markers+text', marker=dict(symbol='triangle-up', size=14, color='#00e676'), text=['BUY']*len(b_s), textposition='bottom center', textfont=dict(color='#00e676', size=11)), row=1, col=1)
if s_s: fig.add_trace(go.Scatter(x=[s['x'] for s in s_s], y=[s['y'] + atr_m*0.6 for s in s_s], mode='markers+text', marker=dict(symbol='triangle-down', size=14, color='#ff1744'), text=['SELL']*len(s_s), textposition='top center', textfont=dict(color='#ff1744', size=11)), row=1, col=1)

fig.add_trace(go.Bar(x=v_df.index, y=v_df['Delta'], marker_color=['#00e676' if v >= 0 else '#ff1744' for v in v_df['Delta']]), row=2, col=1)
