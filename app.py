import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from engine import fetch_market_data, calculate_indicators_and_filters, train_and_predict_ai, calculate_volume_profile

# إعدادات الصفحة لتناسب الآيباد بملء الشاشة
st.set_page_config(page_title="AI Smart Money Terminal", layout="wide", initial_sidebar_state="collapsed")

# تنسيق CSS داكن واحترافي بدون أي إعلانات
st.markdown("""
    <style>
    .stApp { background-color: #0b0e14; color: #e0e6ed; }
    .metric-card { background-color: #151924; padding: 12px; border-radius: 10px; border: 1px solid #262c3a; text-align: center; }
    </style>
""", unsafe_allow_html=True)

# --- نظام الحماية بكلمة مرور خاصة بك ---
if "authenticated" not in st.session_state:
    st.session_state.authenticated = False

if not st.session_state.authenticated:
    st.title("🔒 منصة التداول الذكية الخاصة")
    pwd = st.text_input("أدخل كلمة المرور الخاصة بك للدخول:", type="password")
    if st.button("دخول"):
        # يمكنك تغيير كلمة المرور الافتراضية 123456 إلى أي كلمة مرور تريدها
        if pwd == "123456":
            st.session_state.authenticated = True
            st.rerun()
        else:
            st.error("كلمة المرور غير صحيحة!")
    st.stop()

# --- القائمة الجانبية لاختيار السوق والأصل ---
with st.sidebar:
    st.header("⚙️ إعدادات الشارت والذكاء الاصطناعي")
    market = st.selectbox("اختر السوق:", [
        "العملات الرقمية (Crypto)",
        "المعادن (الذهب والفضة)",
        "الأسهم والصناديق (Stocks & ETFs)"
    ])

    if market == "العملات الرقمية (Crypto)":
        symbol = st.selectbox("العملة:", ["BTC/USDT", "ETH/USDT", "SOL/USDT", "XRP/USDT", "BNB/USDT"])
    elif market == "المعادن (الذهب والفضة)":
        symbol = st.selectbox("المعدن:", ["GC=F", "SI=F"], format_func=lambda x: "الذهب (Gold Futures)" if x == "GC=F" else "الفضة (Silver Futures)")
    else:
        symbol = st.selectbox("السهم أو الصندوق:", ["SPY", "QQQ", "NVDA", "AAPL", "TSLA", "GLD"])

    timeframe = st.selectbox("الإطار الزمني:", ["5m", "15m", "1h", "4h", "1d"], index=2)
    
    if st.button("🔄 تحديث البيانات وإعادة تدريب الذكاء الاصطناعي"):
        st.rerun()

# --- جلب البيانات وتشغيل المحرك ---
with st.spinner("جاري تحليل السيولة وتدريب نموذج الذكاء الاصطناعي..."):
    raw_df = fetch_market_data(market, symbol, timeframe)
    df = calculate_indicators_and_filters(raw_df)
    df, ai_acc = train_and_predict_ai(df)
    vp_prices, vp_vols, poc_price = calculate_volume_profile(df)

# --- شريط المعلومات العلوي (HUD Dashboard) ---
last_close = df['Close'].iloc[-1]
last_delta = df['Delta'].iloc[-1]
buy_count = df['Buy_Signal'].sum()
sell_count = df['Sell_Signal'].sum()

col1, col2, col3, col4, col5 = st.columns(5)
col1.metric("الأصل الحالي", symbol, f"{last_close:,.2f}")
col2.metric("نقطة التحكم (POC)", f"{poc_price:,.2f}", "Volume Profile")
col3.metric("تدفق الأوامر (Order Flow)", f"{last_delta:,.0f}", "شرائي" if last_delta > 0 else "بيعي")
col4.metric("دقة التعلم الذاتي للـ AI", f"{ai_acc}%", "Random Forest")
col5.metric("إشارات الفلاتر الثلاثة", f"🟢 {buy_count} | 🔴 {sell_count}", "مؤكدة")

# --- بناء الشارت التفاعلي (شموع + أوردر بلوك + إشارات + Volume Profile + Order Flow) ---
fig = make_subplots(
    rows=2, cols=2,
    shared_xaxes=True,
    shared_yaxes=True,
    column_widths=[0.85, 0.15],
    row_heights=[0.78, 0.22],
    horizontal_spacing=0.01,
    vertical_spacing=0.03
)

# 1. الشموع اليابانية
fig.add_trace(go.Candlestick(
    x=df.index, open=df['Open'], high=df['High'], low=df['Low'], close=df['Close'],
    increasing_line_color='#00E676', decreasing_line_color='#FF1744', name="السعر"
), row=1, col=1)

# 2. رسم مناطق الأوردر بلوك الحقيقية (المؤكدة بالفلاتر الثلاثة)
for idx, row in df[df['Bull_OB_Valid'] | df['Bear_OB_Valid']].iterrows():
    color = "rgba(0, 230, 118, 0.18)" if row['Bull_OB_Valid'] else "rgba(255, 23, 68, 0.18)"
    border = "#00E676" if row['Bull_OB_Valid'] else "#FF1744"
    fig.add_shape(
        type="rect", x0=idx, x1=df.index[-1], y0=row['OB_Bottom'], y1=row['OB_Top'],
        fillcolor=color, line=dict(color=border, width=1, dash="dot"), row=1, col=1
    )

# 3. رسم خط نقطة التحكم (POC)
fig.add_hline(y=poc_price, line_dash="dash", line_color="#FFD700", annotation_text="POC", row=1, col=1)

# 4. إشارات الشراء الخضراء (BUY)
buys = df[df['Buy_Signal']]
fig.add_trace(go.Scatter(
    x=buys.index, y=buys['Low'] - (buys['ATR'] * 0.5),
    mode='markers+text',
    marker=dict(symbol='triangle-up', size=16, color='#00E676', line=dict(width=1, color='white')),
    text=[f"BUY ({c}%)" for c in buys['AI_Confidence']],
    textposition="bottom center",
    textfont=dict(color='#00E676', size=11),
    name="أمر شراء (AI)"
), row=1, col=1)

# 5. إشارات البيع الحمراء (SELL)
sells = df[df['Sell_Signal']]
fig.add_trace(go.Scatter(
    x=sells.index, y=sells['High'] + (sells['ATR'] * 0.5),
    mode='markers+text',
    marker=dict(symbol='triangle-down', size=16, color='#FF1744', line=dict(width=1, color='white')),
    text=[f"SELL ({c}%)" for c in sells['AI_Confidence']],
    textposition="top center",
    textfont=dict(color='#FF1744', size=11),
    name="أمر بيع (AI)"
), row=1, col=1)

# 6. رسم Volume Profile الأفقي على يمين الشارت
fig.add_trace(go.Bar(
    x=vp_vols, y=vp_prices, orientation='h',
    marker_color='rgba(100, 149, 237, 0.35)', name="Volume Profile"
), row=1, col=2)

# 7. رسم مؤشر Order Flow Delta في الأسفل
delta_colors = ['#00E676' if val >= 0 else '#FF1744' for val in df['Delta']]
fig.add_trace(go.Bar(
    x=df.index, y=df['Delta'], marker_color=delta_colors, name="Order Flow Delta"
), row=2, col=1)

fig.update_layout(
    template="plotly_dark",
    paper_bgcolor="#0b0e14",
    plot_bgcolor="#0b0e14",
    height=680,
    margin=dict(l=10, r=10, t=20, b=10),
    xaxis_rangeslider_visible=False,
    showlegend=False,
    dragmode="pan"
)

st.plotly_chart(fig, use_container_width=True, config={'scrollZoom': True})
