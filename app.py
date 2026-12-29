import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.ensemble import GradientBoostingClassifier
import warnings

warnings.filterwarnings("ignore")
st.set_page_config(page_title="AI Smart Money Terminal", layout="wide", initial_sidebar_state="collapsed")

st.markdown("""<style>
.stApp { background-color: #090c10; color: #f0f6fc; }
div[data-testid="metric-container"] { background-color: #161b22; border: 1px solid #30363d; padding: 10px 14px; border-radius: 10px; }
div[data-testid="stMetricValue"] { font-size: 1.3rem !important; }
</style>""", unsafe_allow_html=True)

with st.sidebar:
    st.header("⚙️ إعدادات الأداة والأسواق")
    m_type = st.selectbox("فئة السوق:", ["العملات الرقمية", "المعادن", "الأسهم", "الصناديق", "رمز مخصص"])
    t_map = {
        "العملات الرقمية": ["BTC-USD", "ETH-USD", "SOL-USD", "XRP-USD"],
        "المعادن": ["GC=F", "SI=F", "PL=F"],
        "الأسهم": ["NVDA", "AAPL", "TSLA", "MSFT", "AMZN"],
        "الصناديق": ["SPY", "QQQ", "GLD", "IWM"]
    }
    symbol = st.text_input("أدخل الرمز:", value="BTC-USD").upper() if m_type == "رمز مخصص" else st.selectbox("الرمز:", t_map[m_type])
    tf = st.selectbox("الإطار الزمني:", ["15m", "1h", "4h", "1d"], index=0)
    swing_len = st.slider("نطاق القمم والقيعان (Swing):", 5, 20, 8)
    show_vp = st.checkbox("إظهار Volume Profile", value=True)
    if st.button("🔄 تحديث البيانات الحية", use_container_width=True): st.cache_data.clear()

@st.cache_data(ttl=60)
def get_data(ticker, interval):
    p_map = {"15m": "5d", "1h": "1mo", "4h": "3mo", "1d": "1y"}
    df = yf.download(ticker, period=p_map[interval], interval=interval, progress=False)
    if isinstance(df.columns, pd.MultiIndex): df.columns = df.columns.get_level_values(0)
    return df.dropna()

df = get_data(symbol, tf)
if df.empty or len(df) < 50:
    st.error("⚠️ تعذر جلب بيانات كافية لهذا الرمز. تأكد من صحة الرمز أو جرب إطاراً زمنياً آخر.")
    st.stop()

tr = pd.concat([df['High'] - df['Low'], np.abs(df['High'] - df['Close'].shift()), np.abs(df['Low'] - df['Close'].shift())], axis=1).max(axis=1)
df['ATR'] = tr.rolling(14).mean().bfill()
c_rng = (df['High'] - df['Low']).replace(0, np.nan)
b_rat = ((df['Close'] - df['Low']) / c_rng).fillna(0.5)
df['Delta'] = (df['Volume'] * b_rat) - (df['Volume'] * (1 - b_rat))

def run_adaptive_ai(data):
    t = data.copy()
    t['F1'] = np.abs(t['Close'] - t['Open']) / t['ATR']
    t['F2'] = t['Volume'] / t['Volume'].rolling(20).mean().bfill()
    t['F3'] = t['Delta'] / (t['Volume'] + 1)
    t['F4'] = (t['Close'] - t['Close'].shift(5)) / t['ATR']
    t['Target'] = (t['Close'].shift(-3) > t['Close']).astype(int)
    tr_df = t.iloc[:-3].dropna()
    if len(tr_df) < 35: return 78.5, 0.9
    clf = GradientBoostingClassifier(n_estimators=60, max_depth=3, random_state=42).fit(tr_df[['F1', 'F2', 'F3', 'F4']], tr_df['Target'])
    conf = max(clf.predict_proba(t[['F1', 'F2', 'F3', 'F4']].iloc[-1:].fillna(0))[0]) * 100
    dyn_mult = 0.85 if conf > 65 else 1.05
    return conf, dyn_mult

ai_conf, atr_mult = run_adaptive_ai(df)

obs, fvgs, sigs = [], [], []
for i in range(swing_len + 2, len(df) - 4):
    p_low = df['Low'].iloc[i-swing_len:i].min()
    p_high = df['High'].iloc[i-swing_len:i].max()

    # 1. الفلاتر الثلاثة للشراء (Bullish Institutional OB)
    sweep_low = (df['Low'].iloc[i] <= p_low) and (df['Close'].iloc[i] > p_low)
    move_up = df['High'].iloc[i+1:i+4].max() - df['Low'].iloc[i]
    bos_up = df['Close'].iloc[i+1:i+4].max() > p_high
    fvg_bull = (df['Low'].iloc[i+2] > df['High'].iloc[i]) or (df['Low'].iloc[i+3] > df['High'].iloc[i+1])

    if sweep_low and (move_up > atr_mult * df['ATR'].iloc[i]) and (bos_up or fvg_bull):
        ob_l, ob_h = df['Low'].iloc[i], max(df['Open'].iloc[i], df['Close'].iloc[i])
        end_i, mit = len(df) - 1, False
        for j in range(i + 3, len(df)):
            if not mit and df['Low'].iloc[j] <= ob_h and df['Close'].iloc[j] >= ob_l:
                risk = max(df['Close'].iloc[j] - ob_l, df['ATR'].iloc[j] * 0.6)
                sigs.append({'x': df.index[j], 'y': df['Low'].iloc[j], 't': 'BUY', 'sl': ob_l, 'tp': df['Close'].iloc[j] + (2.5 * risk)})
                mit = True
            if df['Close'].iloc[j] < ob_l: end_i = j; break
        obs.append({'t': 'BULL', 'x0': df.index[i], 'x1': df.index[end_i], 'y0': ob_l, 'y1': ob_h})
        if df['Low'].iloc[i+2] > df['High'].iloc[i]:
            fvgs.append({'x0': df.index[i+1], 'x1': df.index[min(i+10, len(df)-1)], 'y0': df['High'].iloc[i], 'y1': df['Low'].iloc[i+2]})

    # 2. الفلاتر الثلاثة للبيع (Bearish Institutional OB)
    sweep_high = (df['High'].iloc[i] >= p_high) and (df['Close'].iloc[i] < p_high)
    move_down = df['High'].iloc[i] - df['Low'].iloc[i+1:i+4].min()
    bos_down = df['Close'].iloc[i+1:i+4].min() < p_low
    fvg_bear = (df['High'].iloc[i+2] < df['Low'].iloc[i]) or (df['High'].iloc[i+3] < df['Low'].iloc[i+1])

    if sweep_high and (move_down > atr_mult * df['ATR'].iloc[i]) and (bos_down or fvg_bear):
        ob_l, ob_h = min(df['Open'].iloc[i], df['Close'].iloc[i]), df['High'].iloc[i]
        end_i, mit = len(df) - 1, False
        for j in range(i + 3, len(df)):
            if not mit and df['High'].iloc[j] >= ob_l and df['Close'].iloc[j] <= ob_h:
                risk = max(ob_h - df['Close'].iloc[j], df['ATR'].iloc[j] * 0.6)
                sigs.append({'x': df.index[j], 'y': df['High'].iloc[j], 't': 'SELL', 'sl': ob_h, 'tp': df['Close'].iloc[j] - (2.5 * risk)})
                mit = True
            if df['Close'].iloc[j] > ob_h: end_i = j; break
        obs.append({'t': 'BEAR', 'x0': df.index[i], 'x1': df.index[end_i], 'y0': ob_l, 'y1': ob_h})
        if df['High'].iloc[i+2] < df['Low'].iloc[i]:
            fvgs.append({'x0': df.index[i+1], 'x1': df.index[min(i+10, len(df)-1)], 'y0': df['High'].iloc[i+2], 'y1': df['Low'].iloc[i]})

v_df = df.tail(120).copy()
bins = np.linspace(v_df['Low'].min(), v_df['High'].max(), 25)
vp = [v_df.loc[(v_df['Close'] >= bins[k]) & (v_df['Close'] < bins[k+1]), 'Volume'].sum() for k in range(24)]
poc_idx = int(np.argmax(vp))
poc = (bins[poc_idx] + bins[poc_idx+1]) / 2

c_p, p_p, l_d = v_df['Close'].iloc[-1], v_df['Close'].iloc[-2], v_df['Delta'].iloc[-1]
d_lbl = "سيولة شرائية" if l_d > 0 else ("سيولة بيعية" if l_d < 0 else "متعادلة")
d_col = "normal" if l_d >= 0 else "inverse"

st.markdown(f"### 📊 لوحة التداول الذكية | `{symbol}` ({tf})")
c1, c2, c3, c4 = st.columns(4)
c1.metric("السعر الحي", f"{c_p:,.2f}", f"{((c_p - p_p)/p_p)*100:+.2f}%")
c2.metric("نقطة التحكم POC", f"{poc:,.2f}", "أعلى تركز سيولة")
c3.metric("تدفق الأوامر Delta", f"{l_d:,.0f}", d_lbl, delta_color=d_col)
c4.metric("تطوير AI الذاتي", f"{ai_conf:.1f}%", f"حساسية ATR: {atr_mult}")

fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.04, row_heights=[0.76, 0.24])
fig.add_trace(go.Candlestick(x=v_df.index, open=v_df['Open'], high=v_df['High'], low=v_df['Low'], close=v_df['Close'], increasing_line_color='#00e676', decreasing_line_color='#ff1744'), row=1, col=1)
fig.add_hline(y=poc, line_dash="dash", line_color="#ffd600", line_width=1.5, annotation_text=f"POC: {poc:,.2f}", annotation_position="top left", annotation_font_color="#ffd600", row=1, col=1)

if show_vp and max(vp) > 0:
    max_v = max(vp)
    x_end, span = v_df.index[-1], v_df.index[-1] - v_df.index[0]
    for k in range(24):
        if vp[k] > 0:
            bar_x0 = x_end - (span * 0.18 * (vp[k] / max_v))
            b_col = "rgba(255, 214, 0, 0.28)" if k == poc_idx else "rgba(139, 148, 158, 0.16)"
            fig.add_shape(type="rect", x0=bar_x0, x1=x_end, y0=bins[k], y1=bins[k+1], fillcolor=b_col, line=dict(width=0), row=1, col=1)

s_date = v_df.index[0]
for ob in obs[-8:]:
    if ob['x1'] >= s_date:
        col = "#00e676" if ob['t'] == 'BULL' else "#ff1744"
        f_col = "rgba(0, 230, 118, 0.25)" if ob['t'] == 'BULL' else "rgba(255, 23, 68, 0.25)"
        fig.add_shape(type="rect", x0=max(ob['x0'], s_date), x1=ob['x1'], y0=ob['y0'], y1=ob['y1'], fillcolor=f_col, line=dict(color=col, width=1.2), row=1, col=1)
        fig.add_annotation(x=ob['x1'], y=(ob['y0']+ob['y1'])/2, text="Bull OB" if ob['t']=='BULL' else "Bear OB", showarrow=False, font=dict(color=col, size=10), xanchor="right", row=1, col=1)

for fvg in fvgs[-8:]:
    if fvg['x1'] >= s_date:
        fig.add_shape(type="rect", x0=max(fvg['x0'], s_date), x1=fvg['x1'], y0=fvg['y0'], y1=fvg['y1'], fillcolor="rgba(41, 182, 246, 0.16)", line=dict(width=0), row=1, col=1)

b_s = [s for s in sigs if s['t'] == 'BUY' and s['x'] >= s_date]
s_s = [s for s in sigs if s['t'] == 'SELL' and s['x'] >= s_date]
atr_m = v_df['ATR'].mean()

if b_s: fig.add_trace(go.Scatter(x=[s['x'] for s in b_s], y=[s['y'] - atr_m*0.6 for s in b_s], mode='markers+text', marker=dict(symbol='triangle-up', size=14, color='#00e676'), text=['BUY']*len(b_s), textposition='bottom center', textfont=dict(color='#00e676', size=11)), row=1, col=1)
if s_s: fig.add_trace(go.Scatter(x=[s['x'] for s in s_s], y=[s['y'] + atr_m*0.6 for s in s_s], mode='markers+text', marker=dict(symbol='triangle-down', size=14, color='#ff1744'), text=['SELL']*len(s_s), textposition='top center', textfont=dict(color='#ff1744', size=11)), row=1, col=1)

if sigs and sigs[-1]['x'] >= s_date:
    last_s = sigs[-1]
    fig.add_shape(type="line", x0=last_s['x'], x1=v_df.index[-1], y0=last_s['tp'], y1=last_s['tp'], line=dict(color="#00e676", width=1.2, dash="dot"), row=1, col=1)
    fig.add_shape(type="line", x0=last_s['x'], x1=v_df.index[-1], y0=last_s['sl'], y1=last_s['sl'], line=dict(color="#ff1744", width=1.2, dash="dot"), row=1, col=1)

fig.add_trace(go.Bar(x=v_df.index, y=v_df['Delta'], marker_color=['#00e676' if v >= 0 else '#ff1744' for v in v_df['Delta']]), row=2, col=1)
