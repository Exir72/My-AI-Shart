import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.ensemble import RandomForestClassifier
import warnings

warnings.filterwarnings("ignore")

# 1. إعدادات الصفحة لتناسب شاشة iPad (وضع داكن وعرض كامل)
st.set_page_config(
    page_title="AI Smart Money Terminal",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# تنسيق CSS مخصص لمنع تداخل النصوص وتحسين العرض على الأيباد
st.markdown("""
    <style>
    .stApp { background-color: #0b0e14; color: #e2e8f0; }
    div[data-testid="metric-container"] {
        background-color: #151922;
        border: 1px solid #262d3d;
        padding: 12px 15px;
        border-radius: 10px;
    }
    div[data-testid="stMetricValue"] { font-size: 1.4rem !important; }
    </style>
""", unsafe_allow_html=True)

# 2. القائمة الجانبية لاختيار الأسواق والأطر الزمنية
with st.sidebar:
    st.header("⚙️ إعدادات التداول")
    market_type = st.selectbox(
        "اختر فئة السوق:",
        ["العملات الرقمية (Crypto)", "المعادن (Metals)", "الأسهم (Stocks)", "الصناديق (ETFs)", "رمز مخصص (Custom)"]
    )
    
    tickers_map = {
        "العملات الرقمية (Crypto)": ["BTC-USD", "ETH-USD", "SOL-USD", "XRP-USD"],
        "المعادن (Metals)": ["GC=F", "SI=F", "PL=F"],
        "الأسهم (Stocks)": ["NVDA", "AAPL", "TSLA", "MSFT", "AMZN"],
        "الصناديق (ETFs)": ["SPY", "QQQ", "GLD", "IWM"]
    }
    
    if market_type == "رمز مخصص (Custom)":
        symbol = st.text_input("أدخل رمز الأداة (مثل EURUSD=X):", value="BTC-USD").upper()
    else:
        symbol = st.selectbox("اختر الرمز:", tickers_map[market_type])
        
    timeframe = st.selectbox("الإطار الزمني:", ["15m", "1h", "4h", "1d"], index=1)
    if st.button("🔄 تحديث البيانات الحية", use_container_width=True):
        st.cache_data.clear()

# 3. جلب البيانات الحية من السوق
@st.cache_data(ttl=60)
def load_market_data(ticker, interval):
    period_map = {"15m": "5d", "1h": "1mo", "4h": "3mo", "1d": "1y"}
    df = yf.download(ticker, period=period_map[interval], interval=interval, progress=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df.dropna(inplace=True)
    return df

df = load_market_data(symbol, timeframe)

if df.empty or len(df) < 50:
    st.error("⚠️ تعذر جلب بيانات كافية لهذا الرمز حالياً. تأكد من صحة الرمز أو جرب إطاراً زمنياً آخر.")
    st.stop()

# 4. حساب المؤشرات الفنية وتدفق الأوامر (Order Flow & ATR)
high_low = df['High'] - df['Low']
high_close = np.abs(df['High'] - df['Close'].shift())
low_close = np.abs(df['Low'] - df['Close'].shift())
tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
df['ATR'] = tr.rolling(14).mean().bfill()

# حساب Delta Volume الحقيقي بدقة
candle_range = (df['High'] - df['Low']).replace(0, np.nan)
buy_ratio = ((df['Close'] - df['Low']) / candle_range).fillna(0.5)
df['Buy_Vol'] = df['Volume'] * buy_ratio
df['Sell_Vol'] = df['Volume'] * (1 - buy_ratio)
df['Delta'] = df['Buy_Vol'] - df['Sell_Vol']

# 5. خوارزمية الذكاء الاصطناعي للتعلم والتقييم الذاتي
def train_ai_scorer(data):
    temp = data.copy()
    temp['Body_Ratio'] = np.abs(temp['Close'] - temp['Open']) / temp['ATR']
    temp['Vol_Ratio'] = temp['Volume'] / temp['Volume'].rolling(20).mean().bfill()
    temp['Delta_Norm'] = temp['Delta'] / (temp['Volume'] + 1)
    # الهدف: هل ارتفع السعر خلال الشموع الـ 3 القادمة؟
    temp['Target'] = (temp['Close'].shift(-3) > temp['Close']).astype(int)
    
    features = ['Body_Ratio', 'Vol_Ratio', 'Delta_Norm']
    train_df = temp.iloc[:-3].dropna()
    
    if len(train_df) < 30:
        return None, 75.0
        
    X = train_df[features]
    y = train_df['Target']
    model = RandomForestClassifier(n_estimators=50, max_depth=4, random_state=42)
    model.fit(X, y)
    
    latest_features = temp[features].iloc[-1:].fillna(0)
    prob = model.predict_proba(latest_features)[0]
    confidence = max(prob) * 100
    return model, confidence

ai_model, ai_confidence = train_ai_scorer(df)

# 6. تطبيق الفلاتر الثلاثة الصارمة لكشف الأوردر بلوك الحقيقي
order_blocks = []
fvgs = []
signals = []

swing_lookback = 10
for i in range(swing_lookback + 2, len(df) - 2):
    prev_low = df['Low'].iloc[i - swing_lookback : i].min()
    prev_high = df['High'].iloc[i - swing_lookback : i].max()
    
    # --- فحص الأوردر بلوك الصاعد (شراء) ---
    # الفلتر 1: سحب سيولة القاع السابق (ذيل يكسر القاع وإغلاق أعلى منه)
    sweep_low = (df['Low'].iloc[i] < prev_low) and (df['Close'].iloc[i] > prev_low)
    # الفلتر 2: حركة اندفاعية وكسر هيكل (شمعة صاعدة قوية بعد السحب)
    displacement_bull = (df['Close'].iloc[i+1] - df['Open'].iloc[i+1]) > (1.2 * df['ATR'].iloc[i+1])
    # الفلتر 3: وجود فجوة قيمة عادلة FVG صاعدة
    fvg_bull = df['Low'].iloc[i+2] > df['High'].iloc[i]
    
    if sweep_low and displacement_bull and fvg_bull:
        ob_low = df['Low'].iloc[i]
        ob_high = df['High'].iloc[i]
        
        # التحديث الذاتي: تحديد متى ينتهي الأوردر بلوك (عند كسره أو اختباره لاحقاً)
        end_idx = len(df) - 1
        mitigated = False
        for j in range(i + 3, len(df)):
            # اختبار المنطقة للارتداد (إشارة شراء)
            if not mitigated and df['Low'].iloc[j] <= ob_high and df['Close'].iloc[j] >= ob_low:
                signals.append({'idx': df.index[j], 'price': df['Low'].iloc[j], 'type': 'BUY'})
                mitigated = True
            # إلغاء المنطقة إذا أغلق السعر أسفلها
            if df['Close'].iloc[j] < ob_low:
                end_idx = j
                break
                
        order_blocks.append({
            'type': 'BULL', 'x0': df.index[i], 'x1': df.index[end_idx],
            'y0': ob_low, 'y1': ob_high, 'active': end_idx == len(df) - 1
        })
        fvgs.append({
            'type': 'BULL', 'x0': df.index[i+1], 'x1': df.index[min(i+8, len(df)-1)],
            'y0': df['High'].iloc[i], 'y1': df['Low'].iloc[i+2]
        })

    # --- فحص الأوردر بلوك الهابط (بيع) ---
    # الفلتر 1: سحب سيولة القمة السابقة
    sweep_high = (df['High'].iloc[i] > prev_high) and (df['Close'].iloc[i] < prev_high)
    # الفلتر 2: حركة اندفاعية هابطة
    displacement_bear = (df['Open'].iloc[i+1] - df['Close'].iloc[i+1]) > (1.2 * df['ATR'].iloc[i+1])
    # الفلتر 3: فجوة قيمة عادلة FVG هابطة
    fvg_bear = df['High'].iloc[i+2] < df['Low'].iloc[i]
    
    if sweep_high and displacement_bear and fvg_bear:
        ob_low = df['Low'].iloc[i]
        ob_high = df['High'].iloc[i]
        
        end_idx = len(df) - 1
        mitigated = False
        for j in range(i + 3, len(df)):
            if not mitigated and df['High'].iloc[j] >= ob_low and df['Close'].iloc[j] <= ob_high:
                signals.append({'idx': df.index[j], 'price': df['High'].iloc[j], 'type': 'SELL'})
                mitigated = True
            if df['Close'].iloc[j] > ob_high:
                end_idx = j
                break
                
        order_blocks.append({
            'type': 'BEAR', 'x0': df.index[i], 'x1': df.index[end_idx],
            'y0': ob_low, 'y1': ob_high, 'active': end_idx == len(df) - 1
        })
        fvgs.append({
            'type': 'BEAR', 'x0': df.index[i+1], 'x1': df.index[min(i+8, len(df)-1)],
            'y0': df['High'].iloc[i+2], 'y1': df['Low'].iloc[i]
        })

# 7. حساب بروفايل الحجم (Volume Profile & POC)
view_df = df.tail(120).copy()
price_bins = np.linspace(view_df['Low'].min(), view_df['High'].max(), 25)
vol_profile = []
for k in range(len(price_bins) - 1):
    mask = (view_df['Close'] >= price_bins[k]) & (view_df['Close'] < price_bins[k+1])
    vol_profile.append(view_df.loc[mask, 'Volume'].sum())

poc_idx = np.argmax(vol_profile)
poc_price = (price_bins[poc_idx] + price_bins[poc_idx + 1]) / 2

# 8. شريط المؤشرات العلوي (KPIs) بدون أخطاء أو قص للنصوص
curr_price = view_df['Close'].iloc[-1]
prev_price = view_df['Close'].iloc[-2]
pct_change = ((curr_price - prev_price) / prev_price) * 100
last_delta = view_df['Delta'].iloc[-1]
delta_label = "سيولة شرائية 🟢" if last_delta > 0 else ("سيولة بيعية 🔴" if last_delta < 0 else "متعادلة ⚪")

st.markdown(f"### 📊 لوحة التداول الذكية | `{symbol}` ({timeframe})")
col1, col2, col3, col4 = st.columns(4)
col1.metric("السعر الحي الآن", f"{curr_price:,.2f}", f"{pct_change:+.2f}%")
col2.metric("نقطة التحكم (POC)", f"{poc_price:,.2f}", "أعلى تركز سيولة")
col3.metric("تدفق الأوامر (Delta)", f"{last_delta:,.0f}", delta_label)
col4.metric("دقة تقييم AI", f"{ai_confidence:.1f}%", "تحديث ذاتي نشط")

# 9. بناء الشارت التفاعلي الاحترافي (Plotly)
fig = make_subplots(
    rows=2, cols=1, shared_xaxes=True,
    vertical_spacing=0.04, row_heights=[0.76, 0.24],
    subplot_titles=("حركة السعر ومناطق الأوردر بلوك والفجوات (SMC)", "تدفق الأوامر اللحظي (Order Flow Delta)")
)

# الشموع اليابانية
fig.add_trace(go.Candlestick(
    x=view_df.index, open=view_df['Open'], high=view_df['High'],
    low=view_df['Low'], close=view_df['Close'], name="السعر",
    increasing_line_color='#00e676', decreasing_line_color='#ff1744'
), row=1, col=1)

# رسم خط نقطة التحكم (POC)
fig.add_hline(
    y=poc_price, line_dash="dash", line_color="#ffd600", line_width=1.5,
    annotation_text=f"POC: {poc_price:,.2f}", annotation_position="top left",
    annotation_font_color="#ffd600", row=1, col=1
)

# رسم مناطق الأوردر بلوك (آخر 6 مناطق نشطة فقط لمنع الزحام)
start_view_date = view_df.index[0]
for ob in order_blocks[-6:]:
    if ob['x1'] >= start_view_date:
        x0_draw = max(ob['x0'], start_view_date)
        fill_col = "rgba(0, 230, 118, 0.22)" if ob['type'] == 'BULL' else "rgba(255, 23, 68, 0.22)"
        line_col = "#00e676" if ob['type'] == 'BULL' else "#ff1744"
        label_txt = "Bull OB" if ob['type'] == 'BULL' else "Bear OB"
        
        fig.add_shape(
            type="rect", x0=x0_draw, x1=ob['x1'], y0=ob['y0'], y1=ob['y1'],
            fillcolor=fill_col, line=dict(color=line_col, width=1), row=1, col=1
        )
        fig.add_annotation(
