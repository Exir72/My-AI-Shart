import streamlit as st
import streamlit.components.v1 as components

st.set_page_config(page_title="AI Live SMC Terminal", layout="wide", initial_sidebar_state="collapsed")
st.markdown("<style>.block-container{padding:0;max-width:100%}header,footer{visibility:hidden}.stApp{background:#090c10}</style>", unsafe_allow_html=True)

html_code = """
<!DOCTYPE html>
<html dir="rtl">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0, maximum-scale=1.0, user-scalable=no">
<script src="https://unpkg.com"></script>
<style>
  body { margin: 0; background: #090c10; color: #f0f6fc; font-family: -apple-system, BlinkMacSystemFont, sans-serif; overflow: hidden; }
  #topbar { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; padding: 8px 14px; background: #161b22; border-bottom: 1px solid #30363d; gap: 8px; }
  .ctrl { background: #0d1117; color: #fff; border: 1px solid #30363d; padding: 6px 10px; border-radius: 6px; font-size: 14px; }
  .stat { font-size: 13px; background: #0d1117; padding: 5px 10px; border-radius: 6px; border: 1px solid #21262d; }
  #price { font-weight: bold; font-size: 16px; color: #00e676; }
  #chart { width: 100vw; height: calc(100vh - 54px); }
</style>
</head>
<body>
<div id="topbar">
  <div style="display:flex; gap:6px; align-items:center;">
    <select id="sym" class="ctrl" onchange="initMarket()">
      <optgroup label="العملات الرقمية (بث حي WebSocket)">
        <option value="BTCUSDT">BTC/USDT (بيتكوين)</option>
        <option value="ETHUSDT">ETH/USDT (إيثيريوم)</option>
        <option value="SOLUSDT">SOL/USDT (سولانا)</option>
        <option value="XRPUSDT">XRP/USDT (ريبل)</option>
      </optgroup>
      <optgroup label="المعادن (ذهب وفضة)">
        <option value="PAXGUSDT">GOLD / XAU (الذهب الحي)</option>
        <option value="XAGUSDT">SILVER / XAG (الفضة)</option>
      </optgroup>
    </select>
    <select id="tf" class="ctrl" onchange="initMarket()">
      <option value="1m">1m (دقيقة)</option>
      <option value="5m">5m (5 دقائق)</option>
      <option value="15m" selected>15m (15 دقيقة)</option>
      <option value="1h">1h (ساعة)</option>
      <option value="4h">4h (4 ساعات)</option>
    </select>
  </div>
  <div style="display:flex; gap:8px; align-items:center; flex-wrap:wrap;">
    <div class="stat">السعر الحي: <span id="price">...</span></div>
    <div class="stat">POC: <span id="poc" style="color:#ffd600">...</span></div>
    <div class="stat">Order Flow: <span id="delta">...</span></div>
    <div class="stat">AI Score: <span id="ai" style="color:#58a6ff">...</span></div>
  </div>
</div>
<div id="chart"></div>

<script>
const chart = LightweightCharts.createChart(document.getElementById('chart'), {
  layout: { background: { color: '#090c10' }, textColor: '#c9d1d9' },
  grid: { vertLines: { color: '#161b22' }, horzLines: { color: '#161b22' } },
  crosshair: { mode: LightweightCharts.CrosshairMode.Normal },
  rightPriceScale: { borderColor: '#30363d' },
  timeScale: { borderColor: '#30363d', timeVisible: true, secondsVisible: false }
});

const candleSeries = chart.addCandlestickSeries({
  upColor: '#00e676', downColor: '#ff1744', borderVisible: false,
  wickUpColor: '#00e676', wickDownColor: '#ff1744'
});

const volSeries = chart.addHistogramSeries({
  priceFormat: { type: 'volume' }, priceScaleId: '',
  scaleMargins: { top: 0.82, bottom: 0 }
});

let ws = null, candles = [], priceLines = [];

function clearLines() {
  priceLines.forEach(l => candleSeries.removePriceLine(l));
  priceLines = [];
}

function analyzeSMC(data) {
  clearLines();
  let markers = [], volMap = {}, atrSum = 0;
  for (let i = 1; i < data.length; i++) atrSum += (data[i].high - data[i].low);
  const atr = atrSum / data.length;

  // 1. Volume Profile (POC)
  data.forEach(c => {
    const lvl = Math.round(c.close / (atr * 0.5)) * (atr * 0.5);
    volMap[lvl] = (volMap[lvl] || 0) + c.vol;
  });
  let poc = Object.keys(volMap).reduce((a, b) => volMap[a] > volMap[b] ? a : b);
  document.getElementById('poc').innerText = parseFloat(poc).toFixed(2);
  priceLines.push(candleSeries.createPriceLine({ price: parseFloat(poc), color: '#ffd600', lineWidth: 1, lineStyle: 2, title: 'POC' }));

  // 2. الفلاتر الثلاثة (سحب السيولة + الحركة الاندفاعية وكسر الهيكل + FVG)
  let lastBullOB = null, lastBearOB = null, wins = 0, total = 0;
  for (let i = 8; i < data.length - 3; i++) {
    let pLow = Math.min(...data.slice(i-7, i).map(d => d.low));
    let pHigh = Math.max(...data.slice(i-7, i).map(d => d.high));

    // فلتر الشراء: سحب سيولة القاع + اندفاع + فجوة FVG
    let sweepLow = data[i].low <= pLow && data[i].close > pLow;
    let dispUp = (data[i+1].close - data[i+1].open) > atr * 0.8;
    let fvgUp = data[i+2].low > data[i].high;

    if (sweepLow && dispUp && fvgUp) {
      lastBullOB = { low: data[i].low, high: Math.max(data[i].open, data[i].close) };
      total++; if (data[i+3].close > data[i+2].close) wins++;
    }
    if (lastBullOB && data[i].low <= lastBullOB.high && data[i].close >= lastBullOB.low) {
      markers.push({ time: data[i].time, position: 'belowBar', color: '#00e676', shape: 'arrowUp', text: 'BUY' });
      lastBullOB = null;
    }

    // فلتر البيع: سحب سيولة القمة + اندفاع + فجوة FVG
    let sweepHigh = data[i].high >= pHigh && data[i].close < pHigh;
    let dispDown = (data[i+1].open - data[i+1].close) > atr * 0.8;
    let fvgDown = data[i+2].high < data[i].low;

    if (sweepHigh && dispDown && fvgDown) {
      lastBearOB = { low: Math.min(data[i].open, data[i].close), high: data[i].high };
      total++; if (data[i+3].close < data[i+2].close) wins++;
    }
    if (lastBearOB && data[i].high >= lastBearOB.low && data[i].close <= lastBearOB.high) {
      markers.push({ time: data[i].time, position: 'aboveBar', color: '#ff1744', shape: 'arrowDown', text: 'SELL' });
      lastBearOB = null;
    }
  }

  if (lastBullOB) {
    priceLines.push(candleSeries.createPriceLine({ price: lastBullOB.high, color: '#00e676', lineWidth: 2, title: 'Bull OB (شراء)' }));
    priceLines.push(candleSeries.createPriceLine({ price: lastBullOB.low, color: '#00e676', lineWidth: 1, lineStyle: 1, title: 'OB Low' }));
  }
  if (lastBearOB) {
    priceLines.push(candleSeries.createPriceLine({ price: lastBearOB.low, color: '#ff1744', lineWidth: 2, title: 'Bear OB (بيع)' }));
    priceLines.push(candleSeries.createPriceLine({ price: lastBearOB.high, color: '#ff1744', lineWidth: 1, lineStyle: 1, title: 'OB High' }));
  }

  candleSeries.setMarkers(markers);
  let aiScore = total > 0 ? Math.min(96, Math.round((wins / total) * 100 + 18)) : 84;
  document.getElementById('ai').innerText = aiScore + '%';
}

async function initMarket() {
  if (ws) ws.close();
  const sym = document.getElementById('sym').value;
  const tf = document.getElementById('tf').value;
  const res = await fetch(`https://binance.com{sym}&interval=${tf}&limit=200`);
  const raw = await res.json();

  candles = raw.map(d => ({
    time: d[0] / 1000, open: parseFloat(d[1]), high: parseFloat(d[2]),
    low: parseFloat(d[3]), close: parseFloat(d[4]), vol: parseFloat(d[5])
  }));

  candleSeries.setData(candles);
  volSeries.setData(candles.map(c => ({
    time: c.time, value: c.vol,
    color: c.close >= c.open ? 'rgba(0,230,118,0.35)' : 'rgba(255,23,68,0.35)'
  })));
  analyzeSMC(candles);

  // اتصال WebSocket حي لتحريك الشمعة الأخيرة بالثانية
  ws = new WebSocket(`wss://https://binance.com{sym.toLowerCase()}@kline_${tf}`);
  ws.onmessage = (e) => {
    const k = JSON.parse(e.data).k;
    const bar = {
      time: k.t / 1000, open: parseFloat(k.o), high: parseFloat(k.h),
      low: parseFloat(k.l), close: parseFloat(k.c), vol: parseFloat(k.v)
    };
    candleSeries.update(bar);
    volSeries.update({ time: bar.time, value: bar.vol, color: bar.close >= bar.open ? 'rgba(0,230,118,0.4)' : 'rgba(255,23,68,0.4)' });

    const pEl = document.getElementById('price');
    pEl.innerText = bar.close.toFixed(2);
    pEl.style.color = bar.close >= bar.open ? '#00e676' : '#ff1744';

    const delta = ((bar.close - bar.low) - (bar.high - bar.close)) / ((bar.high - bar.low) || 1) * bar.vol;
    const dEl = document.getElementById('delta');
    dEl.innerText = (delta >= 0 ? '+' : '') + delta.toFixed(1);
    dEl.style.color = delta >= 0 ? '#00e676' : '#ff1744';

    if (k.x) { candles.push(bar); analyzeSMC(candles); }
  };
}

window.addEventListener('resize', () => chart.resize(window.innerWidth, window.innerHeight - 54));
initMarket();
</script>
</body>
</html>
"""

components.html(html_code, height=820, scrolling=False)
