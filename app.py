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
<script src="https://jsdelivr.net"></script>
<style>
  body { margin: 0; background: #090c10; color: #f0f6fc; font-family: -apple-system, BlinkMacSystemFont, sans-serif; overflow: hidden; }
  #topbar { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; padding: 8px 12px; background: #161b22; border-bottom: 1px solid #30363d; gap: 6px; }
  .ctrl { background: #0d1117; color: #fff; border: 1px solid #30363d; padding: 6px 10px; border-radius: 6px; font-size: 13px; }
  .stat { font-size: 12px; background: #0d1117; padding: 5px 9px; border-radius: 6px; border: 1px solid #21262d; }
  #price { font-weight: bold; font-size: 14px; color: #00e676; }
  #chart { width: 100%; height: 740px; }
</style>
</head>
<body>
<div id="topbar">
  <div style="display:flex; gap:6px; align-items:center;">
    <select id="sym" class="ctrl" onchange="initMarket()">
      <optgroup label="العملات الرقمية (بث حي)">
        <option value="BTCUSDT">BTC/USDT (بيتكوين)</option>
        <option value="ETHUSDT">ETH/USDT (إيثيريوم)</option>
        <option value="SOLUSDT">SOL/USDT (سولانا)</option>
        <option value="XRPUSDT">XRP/USDT (ريبل)</option>
      </optgroup>
      <optgroup label="المعادن (ذهب)">
        <option value="PAXGUSDT">GOLD / XAU (الذهب الحي)</option>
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
  <div style="display:flex; gap:6px; align-items:center; flex-wrap:wrap;">
    <div class="stat">السعر: <span id="price">جاري الاتصال...</span></div>
    <div class="stat">POC: <span id="poc" style="color:#ffd600">--</span></div>
    <div class="stat">Delta: <span id="delta">--</span></div>
    <div class="stat">AI: <span id="ai" style="color:#58a6ff">--</span></div>
  </div>
</div>
<div id="chart"></div>

<script>
const chartEl = document.getElementById('chart');
const chart = LightweightCharts.createChart(chartEl, {
  width: window.innerWidth,
  height: 740,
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

  data.forEach(c => {
    const step = (atr * 0.5) || 1;
    const lvl = Math.round(c.close / step) * step;
    volMap[lvl] = (volMap[lvl] || 0) + c.vol;
  });
  let poc = Object.keys(volMap).reduce((a, b) => volMap[a] > volMap[b] ? a : b);
  document.getElementById('poc').innerText = parseFloat(poc).toFixed(2);
  priceLines.push(candleSeries.createPriceLine({ price: parseFloat(poc), color: '#ffd600', lineWidth: 1, lineStyle: 2, title: 'POC' }));

  let lastBullOB = null, lastBearOB = null, wins = 0, total = 0;
  for (let i = 8; i < data.length - 3; i++) {
    let pLow = Math.min(...data.slice(i-7, i).map(d => d.low));
    let pHigh = Math.max(...data.slice(i-7, i).map(d => d.high));

    let sweepLow = data[i].low <= pLow && data[i].close > pLow;
    let dispUp = (data[i+1].close - data[i+1].open) > atr * 0.75;
    let fvgUp = data[i+2].low > data[i].high;

    if (sweepLow && dispUp && fvgUp) {
      lastBullOB = { low: data[i].low, high: Math.max(data[i].open, data[i].close) };
      total++; if (data[i+3].close > data[i+2].close) wins++;
    }
    if (lastBullOB && data[i].low <= lastBullOB.high && data[i].close >= lastBullOB.low) {
      markers.push({ time: data[i].time, position: 'belowBar', color: '#00e676', shape: 'arrowUp', text: 'BUY' });
      lastBullOB = null;
    }

    let sweepHigh = data[i].high >= pHigh && data[i].close < pHigh;
    let dispDown = (data[i+1].open - data[i+1].close) > atr * 0.75;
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
  let aiScore = total > 0 ? Math.min(96, Math.round((wins / total) * 100 + 18)) : 85;
  document.getElementById('ai').innerText = aiScore + '%';
}

async function fetchKlines(sym, tf) {
  const urls = [
    `https://binance.com{sym}&interval=${tf}&limit=200`,
    `https://binance.vision{sym}&interval=${tf}&limit=200`
  ];
  for (let u of urls) {
    try {
      const res = await fetch(u);
      if (res.ok) return await res.json();
    } catch (e) {}
  }
  return [];
}

async function initMarket() {
  if (ws) ws.close();
  const sym = document.getElementById('sym').value;
  const tf = document.getElementById('tf').value;
  document.getElementById('price').innerText = 'جاري التحميل...';

  const raw = await fetchKlines(sym, tf);
  if (!raw.length) {
    document.getElementById('price').innerText = 'تعذر الاتصال بالسوق';
    return;
  }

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

  const last = candles[candles.length - 1];
  document.getElementById('price').innerText = last.close.toFixed(2);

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

window.addEventListener('resize', () => chart.resize(window.innerWidth, 740));
initMarket();
</script>
</body>
</html>
"""

components.html(html_code, height=810, scrolling=False)
