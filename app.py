import streamlit as st
from streamlit_lightweight_charts import renderLightweightCharts
from streamlit_autorefresh import st_autorefresh
from engine import fetch_market_data, calculate_indicators_and_filters, train_and_predict_ai, calculate_volume_profile

# إعدادات الشاشة الكاملة للآيباد
st.set_page_config(page_title="AI Pro Trading Terminal", layout="wide", initial_sidebar_state="collapsed")

# تنسيق احترافي داكن يشبه TradingView Pro
st.markdown("""
    <style>
    .stApp { background-color: #0b0e14; color: #e0e6ed; }
    [data-testid="stMetricValue"] { font-size: 1.25rem !important; font-weight: 700; }
    [data-testid="stMetricLabel"] { font-size: 0.80rem !important; color: #8b949e; }
    .live-badge { background-color: rgba(0, 230, 118, 0.15); color: #00E676; padding: 4px 10px; border-radius: 12px; font-size: 12px; font-weight: bold; border: 1px solid #00E676; }
    </style>
""", unsafe_allow_html=True)

# --- نظام الحماية بكلمة مرور ---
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

# --- القائمة الجانبية ---
with st.sidebar:
    st.header("⚙️ إعدادات المنصة الحية")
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

    timeframe = st.selectbox("الإطار الزمني:", ["5m", "15m", "1h", "4h", "1d"], index=1)
    live_mode = st.toggle("🟢 البث الحي للأسعار (تحديث كل 10 ثوانٍ)", value=True)

# تفعيل التحديث الحي التلقائي
if live_mode:
    st_autorefresh(interval=10000, key="live_price_refresh")

# --- جلب البيانات وتشغيل الذكاء الاصطناعي ---
raw_df = fetch_market_data(market, symbol, timeframe)
df = calculate_indicators_and_filters(raw_df)
df, ai_acc, latest_setup = train_and_predict_ai(df)
poc_price, vah_price, val_price = calculate_volume_profile(df)

# --- شريط الأسعار الحي والمؤشرات العلوية ---
last_close = float(df['Close'].iloc[-1])
prev_close = float(df['Close'].iloc[-2])
price_change = last_close - prev_close
price_pct = (price_change / prev_close) * 100
last_delta = float(df['Delta'].iloc[-1])

st.markdown(f"<span class='live-badge'>● LIVE STREAMING | {symbol} ({timeframe})</span>", unsafe_allow_html=True)

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("السعر الحي الآن", f"{last_close:,.2f}", f"{price_change:+.2f} ({price_pct:+.2f}%)")
c2.metric("نقطة التحكم POC", f"{poc_price:,.2f}", f"VAH: {vah_price:,.1f} | VAL: {val_price:,.1f}")
c3.metric("تدفق الأوامر (Delta)", f"{last_delta:,.0f}", "سيولة شرائية" if last_delta > 0 else "سيولة بيعية")
c4.metric("دقة التعلم الذاتي AI", f"{ai_acc}%", "Random Forest")

if latest_setup:
    setup_color = "🟢" if latest_setup["type"] == "BUY" else "🔴"
    c5.metric(f"آخر صفقة ({setup_color} {latest_setup['type']})", f"TP: {latest_setup['tp']:,.2f}", f"SL: {latest_setup['sl']:,.2f}")
else:
    c5.metric("حالة الفلاتر الثلاثة", "قيد المراقبة", "انتظار تطابق الشروط")

# --- تجهيز بيانات شارت TradingView التفاعلي الحي ---
candles_data = []
delta_data = []
markers = []

for idx, row in df.iterrows():
    ts = int(idx.timestamp())
    candles_data.append({
        "time": ts,
        "open": float(row['Open']),
        "high": float(row['High']),
        "low": float(row['Low']),
        "close": float(row['Close'])
    })
    delta_data.append({
        "time": ts,
        "value": float(row['Delta']),
        "color": "rgba(0, 230, 118, 0.75)" if row['Delta'] >= 0 else "rgba(255, 23, 68, 0.75)"
    })

    # علامات الأوردر بلوك الحقيقي
    if row['Bull_OB_Valid']:
        markers.append({"time": ts, "position": "belowBar", "color": "#2962FF", "shape": "square", "text": "Bull OB"})
    if row['Bear_OB_Valid']:
        markers.append({"time": ts, "position": "aboveBar", "color": "#FF6D00", "shape": "square", "text": "Bear OB"})

    # أسهم الشراء الخضراء والبيع الحمراء المؤكدة بالذكاء الاصطناعي
    if row['Buy_Signal']:
        markers.append({
            "time": ts, "position": "belowBar", "color": "#00E676",
            "shape": "arrowUp", "text": f"BUY {row['AI_Confidence']}%"
        })
    if row['Sell_Signal']:
        markers.append({
            "time": ts, "position": "aboveBar", "color": "#FF1744",
            "shape": "arrowDown", "text": f"SELL {row['AI_Confidence']}%"
        })

# --- إعدادات شارت الشموع الرئيسي (مطابق لـ TradingView) ---
chart_options = [
    {
        "height": 480,
        "layout": {
            "background": {"type": "solid", "color": "#0b0e14"},
            "textColor": "#d1d4dc",
        },
        "grid": {
            "vertLines": {"color": "rgba(42, 46, 57, 0.4)"},
            "horzLines": {"color": "rgba(42, 46, 57, 0.4)"},
        },
        "crosshair": {"mode": 0},
        "timeScale": {"timeVisible": True, "secondsVisible": False, "borderColor": "#2B2B43"},
        "rightPriceScale": {"borderColor": "#2B2B43"},
        "series": [
            {
                "type": "Candlestick",
                "data": candles_data,
                "options": {
                    "upColor": "#00E676",
                    "downColor": "#FF1744",
                    "borderVisible": False,
                    "wickUpColor": "#00E676",
                    "wickDownColor": "#FF1744",
                },
                "markers": markers,
                "priceLineVisible": True,
            }
        ]
    },
    {
        "height": 140,
        "layout": {
            "background": {"type": "solid", "color": "#0b0e14"},
            "textColor": "#d1d4dc",
        },
        "grid": {
            "vertLines": {"color": "rgba(42, 46, 57, 0.2)"},
            "horzLines": {"color": "rgba(42, 46, 57, 0.2)"},
        },
        "timeScale": {"timeVisible": True, "borderColor": "#2B2B43"},
        "series": [
            {
                "type": "Histogram",
                "data": delta_data,
                "options": {"title": "Order Flow Delta"}
            }
        ]
    }
]

renderLightweightCharts(chart_options, key="pro_tv_chart")
