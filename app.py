import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from engine import fetch_market_data, calculate_indicators_and_filters, train_and_predict_ai, calculate_volume_profile

# إعدادات الصفحة لتناسب الآيباد بملء الشاشة
st.set_page_config(page_title="AI Smart Money Terminal", layout="wide", initial_sidebar_state="collapsed")

# تنسيق CSS داكن واحترافي وتصغير حجم خط البطاقات لعدم انقطاع الأرقام على الآيباد
st.markdown("""
    <style>
    .stApp { background-color: #0b0e14; color: #e0e6ed; }
    [data-testid="stMetricValue"] { font-size: 1.35rem !important; }
    [data-testid="stMetricLabel"] { font-size: 0.85rem !important; }
    </style>
""", unsafe_allow_html=True)

# --- نظام الحماية بكلمة مرور خاصة بك ---
if "authenticated" not in st.session_state:
    st.session_state.authenticated = False

if not st.session_state.authenticated:
    st.title("🔒 منصة التداول الذكية الخاصة")
    pwd = st.text_input("أدخل كلمة المرور الخاصة بك للدخول:", type="password")
    if st.button("دخول"):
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
buy_count = int(df['Buy_Signal'].sum())
sell_count = int(df['Sell_Signal'].sum())

col1, col2, col3, col4, col5 = st.columns(5)
col1.metric("الأصل الحالي", symbol, f"{last_close:,.2f}")
col2.metric("نقطة التحكم POC", f"{poc_price:,.2f}", "Volume Profile")
col3.metric("تدفق الأوامر", f"{last_delta:,.0f}", "شرائي" if last_delta > 0 else "بيعي")
col4.metric("دقة الذكاء AI", f"{ai_acc}%", "تعلم ذاتي")
col5.metric("إشارات مؤكدة", f"🟢 {buy_count} | 🔴 {sell_count}", "3 فلاتر")

# --- استخدام فهرس نصي للوقت لإزالة فجوات عطلة نهاية الأسبوع وإغلاق السوق تماماً ---
time_labels = df.index.strftime('%m-%d %H:%M')

fig = make_subplots(
    rows=2, cols=2,
    shared_xaxes=True,
    shared_yaxes=True,
    column_widths=[0.88, 0.12],
    row_heights=[0.78, 0.22],
    horizontal_spacing=0.01,
    vertical_spacing=0.03
)

# 1. الشموع اليابانية متصلة بدون فجوات زمنية
fig.add_trace(go.Candlestick(
    x=time_labels, open=df['Open'], high=df['High'], low=df['Low'], close=df['Close'],
    increasing_line_color='#00E676', decreasing_line_color='#FF1744', name="السعر"
), row=1, col=1)

# 2. رسم مناطق الأوردر بلوك الحقيقية (المؤكدة بالفلاتر الثلاثة)
for i in range(len(df)):
    if df['Bull_OB_Valid'].iloc[i] or df['Bear_OB_Valid'].iloc[i]:
        is_bull = df['Bull_OB_Valid'].iloc[i]
        color = "rgba(0, 230, 118, 0.20)" if is_bull else "rgba(255, 23, 68, 0.20)"
        border = "#00E676" if is_bull else "#FF1744"
        fig.add_shape(
            type="rect", x0=time_labels[i], x1=time_labels[-1],
            y0=df['OB_Bottom'].iloc[i], y1=df['OB_Top'].iloc[i],
            fillcolor=color, line=dict(color=border, width=1, dash="dot"), row=1, col=1
        )

# 3. رسم خط نقطة التحكم (POC)
fig.add_hline(y=poc_price, line_dash="dash", line_color="#FFD700", annotation_text="POC", row=1, col=1)

# 4. إشارات الشراء الخضراء (BUY)
buys_mask = df['Buy_Signal']
if buys_mask.any():
    buys = df[buys_mask]
    buy_x = time_labels[buys_mask]
    fig.add_trace(go.Scatter(
        x=buy_x, y=buys['Low'] - (buys['ATR'] * 0.5),
        mode='markers+text',
        marker=dict(symbol='triangle-up', size=16, color='#00E676', line=dict(width=1, color='white')),
        text=[f"BUY ({c}%)" for c in buys['AI_Confidence']],
        textposition="bottom center",
        textfont=dict(color='#00E676', size=11),
        name="أمر شراء (AI)"
    ), row=1, col=1)

# 5. إشارات البيع الحمراء (SELL)
sells_mask = df['Sell_Signal']
if sells_mask.any():
    sells = df[sells_mask]
    sell_x = time_labels[sells_mask]
    fig.add_trace(go.Scatter(
        x=sell_x, y=sells['High'] + (sells['ATR'] * 0.5),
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
    x=time_labels, y=df['Delta'], marker_color=delta_colors, name="Order Flow Delta"
), row=2, col=1)

# التركيز الافتراضي على آخر 120 شمعة لوضوح الشموع على شاشة الآيباد مع إمكانية التمرير للخلف
start_idx = max(0, len(time_labels) - 120)

fig.update_layout(
    template="plotly_dark",
    paper_bgcolor="#0b0e14",
    plot_bgcolor="#0b0e14",
    height=680,
    margin=dict(l=10, r=10, t=15, b=10),
    xaxis_rangeslider_visible=False,
    showlegend=False,
    dragmode="pan",
    xaxis=dict(range=[start_idx, len(time_labels) - 1], nticks=8)
)

st.plotly_chart(fig, use_container_width=True, config={'scrollZoom': True})
