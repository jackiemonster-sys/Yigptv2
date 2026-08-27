
import math
import random
from datetime import datetime, date, time
from io import BytesIO

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf


# ============================================================
# App configuration
# ============================================================

st.set_page_config(
    page_title="易經 × 台股量化研究 V2",
    page_icon="☯️",
    layout="centered",
)

st.markdown(
    """
    <style>
    .block-container {
        max-width: 980px;
        padding-top: 1rem;
        padding-left: 1rem;
        padding-right: 1rem;
    }
    .signal {
        border: 1px solid rgba(128,128,128,.35);
        border-radius: 16px;
        padding: 18px;
        text-align: center;
        margin: 8px 0 16px 0;
    }
    .signal-title {
        font-size: 30px;
        font-weight: 700;
    }
    .muted {
        color: #777;
        font-size: 13px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# I Ching data
#
# Binary convention:
# six bits are line 1 -> line 6 (bottom -> top).
# 1 = yang, 0 = yin.
#
# King Wen binary mapping cross-checked against standard
# lower/upper trigram structure.
# ============================================================

TRIGRAM_BITS = {
    "乾": "111",
    "兌": "110",
    "離": "101",
    "震": "100",
    "巽": "011",
    "坎": "010",
    "艮": "001",
    "坤": "000",
}

TRIGRAM_ELEMENT = {
    "乾": "天",
    "兌": "澤",
    "離": "火",
    "震": "雷",
    "巽": "風",
    "坎": "水",
    "艮": "山",
    "坤": "地",
}

KING_WEN_NAMES = [
    "乾為天","坤為地","水雷屯","山水蒙","水天需","天水訟","地水師","水地比",
    "風天小畜","天澤履","地天泰","天地否","天火同人","火天大有","地山謙","雷地豫",
    "澤雷隨","山風蠱","地澤臨","風地觀","火雷噬嗑","山火賁","山地剝","地雷復",
    "天雷无妄","山天大畜","山雷頤","澤風大過","坎為水","離為火","澤山咸","雷風恆",
    "天山遯","雷天大壯","火地晉","地火明夷","風火家人","火澤睽","水山蹇","雷水解",
    "山澤損","風雷益","澤天夬","天風姤","澤地萃","地風升","澤水困","水風井",
    "澤火革","火風鼎","震為雷","艮為山","風山漸","雷澤歸妹","雷火豐","火山旅",
    "巽為風","兌為澤","風水渙","水澤節","風澤中孚","雷山小過","水火既濟","火水未濟",
]

KING_WEN_BITS = [
    "111111","000000","100010","010001","111010","010111","010000","000010",
    "111011","110111","000111","111000","111101","101111","000100","001000",
    "100110","011001","110000","000011","100101","101001","000001","100000",
    "100111","111001","100001","011110","010010","101101","001110","011100",
    "001111","111100","000101","101000","101011","110101","001010","010100",
    "110001","100011","111110","011111","000110","011000","010110","011010",
    "101100","011101","100100","001001","001011","110100","110001","100011",
    "011011","110110","010011","110010","101110","001101","010101","101010",
]

# The final four rows above are not used for trigram lookup directly;
# build the canonical mapping from the King Wen trigram matrix instead.
# This matrix is the authoritative lookup: row=lower, column=upper.
TRIGRAM_ORDER = ["乾","兌","離","震","巽","坎","艮","坤"]
KING_WEN_MATRIX = [
    [1,43,14,34,9,5,26,11],
    [10,58,38,54,61,60,41,19],
    [13,49,30,55,37,63,22,36],
    [25,17,21,51,42,3,27,24],
    [44,28,50,32,57,48,18,46],
    [6,47,64,40,59,29,4,7],
    [33,31,56,62,53,39,52,15],
    [12,45,35,16,20,8,23,2],
]

KW_BY_BITS = {}
HEXAGRAM_BY_NO = {}
for li, lower in enumerate(TRIGRAM_ORDER):
    for ui, upper in enumerate(TRIGRAM_ORDER):
        number = KING_WEN_MATRIX[li][ui]
        bits = TRIGRAM_BITS[lower] + TRIGRAM_BITS[upper]
        KW_BY_BITS[bits] = number
        HEXAGRAM_BY_NO[number] = {
            "name": KING_WEN_NAMES[number - 1],
            "lower": lower,
            "upper": upper,
            "bits": bits,
        }


# Neutral starting priors only.
# They are deliberately not presented as empirical market probabilities.
HEXAGRAM_PRIOR = {
    1: 0.30, 2: 0.00, 3: -0.10, 4: 0.00, 5: 0.05, 6: -0.10, 7: 0.00, 8: 0.05,
    9: 0.10, 10: 0.05, 11: 0.20, 12: -0.20, 13: 0.15, 14: 0.25, 15: 0.05, 16: 0.10,
    17: 0.10, 18: -0.05, 19: 0.15, 20: 0.05, 21: 0.05, 22: 0.05, 23: -0.20, 24: 0.15,
    25: 0.05, 26: 0.15, 27: 0.05, 28: -0.05, 29: -0.15, 30: 0.15, 31: 0.10, 32: 0.10,
    33: -0.10, 34: 0.15, 35: 0.15, 36: -0.15, 37: 0.05, 38: -0.05, 39: -0.15, 40: 0.10,
    41: -0.05, 42: 0.15, 43: 0.05, 44: -0.05, 45: 0.10, 46: 0.15, 47: -0.15, 48: 0.05,
    49: 0.10, 50: 0.15, 51: 0.05, 52: 0.00, 53: 0.10, 54: -0.05, 55: 0.15, 56: -0.05,
    57: 0.05, 58: 0.05, 59: 0.00, 60: 0.00, 61: 0.10, 62: -0.05, 63: 0.10, 64: -0.05,
}


# ============================================================
# Utility
# ============================================================

def clamp(x, lo=-1.0, hi=1.0):
    return float(max(lo, min(hi, x)))


def ticker_symbol(raw: str) -> str:
    raw = raw.strip().upper()
    if raw.endswith(".TW") or raw.endswith(".TWO") or raw.startswith("^"):
        return raw
    if raw.isdigit():
        return raw + ".TW"
    return raw


def next_trading_day(d: pd.Timestamp) -> pd.Timestamp:
    x = d + pd.Timedelta(days=1)
    while x.weekday() >= 5:
        x += pd.Timedelta(days=1)
    return x


def safe_float(x):
    try:
        return float(x)
    except Exception:
        return np.nan


# ============================================================
# Hexagram mechanics
# ============================================================

def bits_to_name(bits):
    number = KW_BY_BITS.get("".join(str(int(x)) for x in bits))
    return HEXAGRAM_BY_NO[number]["name"] if number else "未知卦"


def bits_to_number(bits):
    return KW_BY_BITS.get("".join(str(int(x)) for x in bits))


def line_state_to_binary(v):
    return 1 if v in (7, 9) else 0


def change_line_value(v):
    if v == 6:
        return 7
    if v == 9:
        return 8
    return v


def transform_bits(bits, moving_lines):
    out = list(bits)
    for line_no in moving_lines:
        idx = line_no - 1
        out[idx] = 1 - out[idx]
    return out


def mutual_bits(bits):
    # Lower = lines 2,3,4; upper = lines 3,4,5.
    return [bits[1], bits[2], bits[3], bits[2], bits[3], bits[4]]


def opposite_bits(bits):
    return [1 - x for x in bits]


def inverse_bits(bits):
    return list(reversed(bits))


def line_display(bits, moving_lines=None):
    moving_lines = set(moving_lines or [])
    rows = []
    for line_no in range(6, 0, -1):
        b = bits[line_no - 1]
        if b == 1:
            glyph = "━━━━━━"
        else:
            glyph = "━━  ━━"
        mark = "  ← 動爻" if line_no in moving_lines else ""
        rows.append(f"第{line_no}爻  {glyph}{mark}")
    return "\n".join(rows)


# ============================================================
# Casting methods
# ============================================================

def time_cast(dt: datetime):
    # A deterministic time-based method for reproducible daily research.
    # This is one possible numerological implementation, not a claim
    # that it is the only traditional method.
    y, m, d, h = dt.year, dt.month, dt.day, dt.hour
    upper_idx = (y + m + d) % 8
    lower_idx = (y + m + d + h) % 8
    moving = (y + m + d + h) % 6 + 1
    upper = TRIGRAM_ORDER[upper_idx]
    lower = TRIGRAM_ORDER[lower_idx]
    bits = list(map(int, TRIGRAM_BITS[lower] + TRIGRAM_BITS[upper]))
    return bits, [moving], {"upper": upper, "lower": lower}


def number_cast(a: int, b: int):
    upper = TRIGRAM_ORDER[a % 8]
    lower = TRIGRAM_ORDER[b % 8]
    moving = (a + b) % 6 + 1
    bits = list(map(int, TRIGRAM_BITS[lower] + TRIGRAM_BITS[upper]))
    return bits, [moving], {"upper": upper, "lower": lower}


def coin_cast(seed=None):
    rng = random.Random(seed)
    lines = []
    moving = []
    values = []
    for line_no in range(1, 7):
        # Three coins: heads=3, tails=2.
        total = sum(rng.choice([2, 3]) for _ in range(3))
        values.append(total)
        lines.append(line_state_to_binary(total))
        if total in (6, 9):
            moving.append(line_no)
    return lines, moving, {"coin_values": values}


def cast_from_date(d: pd.Timestamp, hour=13, minute=30):
    dt = datetime(d.year, d.month, d.day, hour, minute)
    return time_cast(dt)


# ============================================================
# Market data
# ============================================================

@st.cache_data(ttl=1800, show_spinner=False)
def download_history(symbol, period="5y"):
    df = yf.download(
        symbol,
        period=period,
        auto_adjust=True,
        progress=False,
        threads=False,
    )
    if df is None or df.empty:
        return pd.DataFrame()

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    needed = ["Open", "High", "Low", "Close", "Volume"]
    missing = [c for c in needed if c not in df.columns]
    if missing:
        return pd.DataFrame()

    df = df[needed].copy()
    df = df.dropna()
    df.index = pd.to_datetime(df.index).tz_localize(None)
    return df


@st.cache_data(ttl=1800, show_spinner=False)
def download_market_index(period="5y"):
    return download_history("^TWII", period)


def indicators(df):
    x = df.copy()

    x["ret_1d"] = x["Close"].pct_change()
    x["ret_5d"] = x["Close"].pct_change(5)

    x["MA5"] = x["Close"].rolling(5).mean()
    x["MA20"] = x["Close"].rolling(20).mean()
    x["MA60"] = x["Close"].rolling(60).mean()

    delta = x["Close"].diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1/14, adjust=False, min_periods=14).mean()
    avg_loss = loss.ewm(alpha=1/14, adjust=False, min_periods=14).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    x["RSI14"] = 100 - (100 / (1 + rs))

    ema12 = x["Close"].ewm(span=12, adjust=False).mean()
    ema26 = x["Close"].ewm(span=26, adjust=False).mean()
    x["MACD"] = ema12 - ema26
    x["MACDSignal"] = x["MACD"].ewm(span=9, adjust=False).mean()
    x["MACDHist"] = x["MACD"] - x["MACDSignal"]

    tr = pd.concat(
        [
            x["High"] - x["Low"],
            (x["High"] - x["Close"].shift()).abs(),
            (x["Low"] - x["Close"].shift()).abs(),
        ],
        axis=1,
    ).max(axis=1)
    x["ATR14"] = tr.rolling(14).mean()
    x["ATR_pct"] = x["ATR14"] / x["Close"]

    x["VOL20"] = x["Volume"].rolling(20).mean()
    x["VOL_RATIO"] = x["Volume"] / x["VOL20"]

    x["BB_MID"] = x["Close"].rolling(20).mean()
    bb_std = x["Close"].rolling(20).std()
    x["BB_UPPER"] = x["BB_MID"] + 2 * bb_std
    x["BB_LOWER"] = x["BB_MID"] - 2 * bb_std

    return x


def technical_score(row):
    score = 0.0

    if row["Close"] > row["MA20"]:
        score += 0.22
    else:
        score -= 0.22

    if row["MA20"] > row["MA60"]:
        score += 0.22
    else:
        score -= 0.22

    if row["RSI14"] >= 55:
        score += 0.18
    elif row["RSI14"] <= 45:
        score -= 0.18

    if row["MACDHist"] > 0:
        score += 0.18
    else:
        score -= 0.18

    if row["VOL_RATIO"] >= 1.1:
        score += 0.10
    elif row["VOL_RATIO"] <= 0.8:
        score -= 0.05

    if row["Close"] > row["BB_MID"]:
        score += 0.10
    else:
        score -= 0.10

    return clamp(score)


def market_score(index_row):
    score = 0.0
    if index_row["Close"] > index_row["MA20"]:
        score += 0.5
    else:
        score -= 0.5
    if index_row["MA20"] > index_row["MA60"]:
        score += 0.5
    else:
        score -= 0.5
    return clamp(score)


def moving_line_adjustment(moving_lines):
    if not moving_lines:
        return 0.0
    # Small modifier only; do not pretend that line-level effect is
    # empirically established before the backtest.
    center = np.mean(moving_lines)
    return float((3.5 - center) / 20.0)


def composite_score(hex_no, moving_lines, tech, market, use_prior=True):
    prior = HEXAGRAM_PRIOR.get(hex_no, 0.0) if use_prior else 0.0
    line_adj = moving_line_adjustment(moving_lines)
    iching = clamp(0.85 * prior + 0.15 * line_adj)
    final = clamp(0.30 * iching + 0.50 * tech + 0.20 * market)
    return iching, final


def signal_from_score(score):
    if score >= 0.60:
        return "🚀 強勢偏多"
    if score >= 0.20:
        return "↗️ 偏多"
    if score > -0.20:
        return "➡️ 震盪"
    if score > -0.60:
        return "↘️ 偏空"
    return "🔻 強勢偏空"


# ============================================================
# Historical backtest
# ============================================================

def build_daily_cast_features(stock_df, index_df, cast_hour=13):
    s = indicators(stock_df)
    m = indicators(index_df)

    common = s.join(
        m[["Close", "MA20", "MA60", "RSI14", "MACDHist"]].add_prefix("MKT_"),
        how="inner",
    )

    rows = []

    for idx, row in common.iterrows():
        if pd.isna(row["MA60"]) or pd.isna(row["MKT_MA60"]):
            continue

        bits, moving, _ = cast_from_date(idx, hour=cast_hour)
        no = bits_to_number(bits)
        if no is None:
            continue

        rows.append(
            {
                "Date": idx,
                "HexNo": no,
                "Hexagram": HEXAGRAM_BY_NO[no]["name"],
                "MovingLine": moving[0] if moving else 0,
                "TechScore": technical_score(row),
                "MarketScore": market_score(
                    pd.Series(
                        {
                            "Close": row["MKT_Close"],
                            "MA20": row["MKT_MA20"],
                            "MA60": row["MKT_MA60"],
                        }
                    )
                ),
                "Close": row["Close"],
                "RSI14": row["RSI14"],
                "VOL_RATIO": row["VOL_RATIO"],
                "ATR_pct": row["ATR_pct"],
                "Ret1": row["ret_1d"],
                "Ret5": row["ret_5d"],
            }
        )

    out = pd.DataFrame(rows)
    if out.empty:
        return out

    out["Future1"] = s["Close"].shift(-1).reindex(out["Date"]).values / out["Close"].values - 1
    out["Future5"] = s["Close"].shift(-5).reindex(out["Date"]).values / out["Close"].values - 1

    out["IChingScore"] = [
        clamp(0.85 * HEXAGRAM_PRIOR.get(n, 0.0) + 0.15 * moving_line_adjustment([ml]) )
        for n, ml in zip(out["HexNo"], out["MovingLine"])
    ]
    out["CompositeScore"] = [
        clamp(0.30 * i + 0.50 * t + 0.20 * m)
        for i, t, m in zip(out["IChingScore"], out["TechScore"], out["MarketScore"])
    ]
    out["Pred1"] = np.sign(out["CompositeScore"])
    out["Win1"] = np.where(
        out["Future1"].notna(),
        ((out["Pred1"] > 0) & (out["Future1"] > 0)) |
        ((out["Pred1"] < 0) & (out["Future1"] < 0)),
        np.nan,
    )
    out["Win5"] = np.where(
        out["Future5"].notna(),
        ((out["Pred1"] > 0) & (out["Future5"] > 0)) |
        ((out["Pred1"] < 0) & (out["Future5"] < 0)),
        np.nan,
    )
    return out.dropna(subset=["Future1", "Future5"])


def summarize_backtest(bt, min_score=0.20):
    if bt.empty:
        return {}

    subset = bt[bt["CompositeScore"].abs() >= min_score].copy()
    if subset.empty:
        subset = bt.copy()

    def metric(series):
        return float(series.mean()) if len(series) else np.nan

    return {
        "samples": int(len(subset)),
        "direction_1d": metric(subset["Win1"]) if len(subset) else np.nan,
        "direction_5d": metric(subset["Win5"]) if len(subset) else np.nan,
        "avg_1d": metric(subset["Future1"]),
        "avg_5d": metric(subset["Future5"]),
        "median_1d": float(subset["Future1"].median()),
        "median_5d": float(subset["Future5"].median()),
    }


def hexagram_stats(bt):
    if bt.empty:
        return pd.DataFrame()

    g = bt.groupby(["HexNo", "Hexagram"], as_index=False).agg(
        samples=("Future1", "size"),
        up_1d=("Future1", lambda s: (s > 0).mean()),
        avg_1d=("Future1", "mean"),
        up_5d=("Future5", lambda s: (s > 0).mean()),
        avg_5d=("Future5", "mean"),
    )
    return g.sort_values(["samples", "up_1d"], ascending=[False, False])


def equity_curve_from_signals(bt):
    if bt.empty:
        return pd.DataFrame()

    x = bt.sort_values("Date").copy()
    x["SignalReturn1"] = np.sign(x["CompositeScore"]) * x["Future1"]
    x["CumStrategy"] = (1 + x["SignalReturn1"].fillna(0)).cumprod() - 1
    x["CumBuyHold"] = (1 + x["Future1"].fillna(0)).cumprod() - 1
    return x


# ============================================================
# Charts
# ============================================================

def price_chart(df, days=180):
    x = df.tail(days)
    fig = go.Figure()
    fig.add_trace(
        go.Candlestick(
            x=x.index,
            open=x["Open"],
            high=x["High"],
            low=x["Low"],
            close=x["Close"],
            name="K線",
        )
    )
    fig.add_trace(go.Scatter(x=x.index, y=x["MA20"], name="MA20"))
    fig.add_trace(go.Scatter(x=x.index, y=x["MA60"], name="MA60"))
    fig.update_layout(
        height=470,
        xaxis_rangeslider_visible=False,
        margin=dict(l=10, r=10, t=30, b=10),
    )
    return fig


def equity_chart(curve):
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=curve["Date"], y=curve["CumStrategy"] * 100,
        mode="lines", name="模型"
    ))
    fig.add_trace(go.Scatter(
        x=curve["Date"], y=curve["CumBuyHold"] * 100,
        mode="lines", name="基準"
    ))
    fig.update_layout(
        height=380,
        yaxis_title="累積報酬 (%)",
        margin=dict(l=10, r=10, t=30, b=10),
    )
    return fig


# ============================================================
# CSV helpers
# ============================================================

@st.cache_data
def dataframe_csv(df):
    return df.to_csv(index=False).encode("utf-8-sig")


# ============================================================
# Sidebar
# ============================================================

with st.sidebar:
    st.header("⚙️ 分析設定")

    ticker_raw = st.text_input("台股代號", "2330")
    history_period = st.selectbox(
        "行情資料",
        ["2y", "5y", "10y", "max"],
        index=1,
    )

    cast_method = st.selectbox(
        "起卦方式",
        ["時間起卦", "數字起卦", "三枚銅錢"],
    )

    if cast_method == "數字起卦":
        n1 = st.number_input("數字一", value=2330, step=1)
        n2 = st.number_input("數字二", value=1330, step=1)
    else:
        n1, n2 = 2330, 1330

    if cast_method == "三枚銅錢":
        seed = st.number_input("隨機種子（可留 0）", value=0, step=1)
    else:
        seed = 0

    st.divider()
    st.caption("回測使用每日收盤資料，以固定起卦時刻產生歷史時間卦。")
    cast_hour = st.slider("歷史回測起卦小時", 0, 23, 13)
    min_score = st.slider("訊號門檻", 0.0, 0.8, 0.2, 0.05)

    analyze = st.button("🔮 開始分析", type="primary", use_container_width=True)


# ============================================================
# Main
# ============================================================

st.title("☯️ 易經 × 台股量化研究 V2")
st.caption("卦象、技術指標、台股大盤環境與歷史回測整合版")

if not analyze:
    st.info("請在左側輸入股票代號後按「開始分析」。例如 2330。")
    st.markdown(
        """
        ### V2 主要功能

        - 時間起卦／數字起卦／三枚銅錢
        - 本卦、互卦、變卦、錯卦、綜卦
        - MA5 / MA20 / MA60 / RSI / MACD / ATR / 布林帶 / 成交量
        - 加權指數環境
        - 易經 × 技術面 × 大盤綜合分數
        - 逐日歷史時間卦回測
        - 隔日與 5 交易日方向統計
        - 卦象統計排行榜
        - 累積報酬曲線
        - CSV 匯出
        """
    )
    st.warning(
        "本工具是研究與娛樂用途；歷史回測不代表未來結果，也不構成投資建議。"
    )
    st.stop()


symbol = ticker_symbol(ticker_raw)

with st.spinner("下載行情資料並計算指標..."):
    stock = download_history(symbol, history_period)
    market = download_market_index(history_period)

if stock.empty:
    st.error(f"無法取得 {symbol} 的行情資料。請確認代號，例如 2330。")
    st.stop()

if market.empty:
    st.error("無法取得 ^TWII 大盤資料。")
    st.stop()

stock_i = indicators(stock)
market_i = indicators(market)

latest = stock_i.iloc[-1]
latest_mkt = market_i.iloc[-1]

# ------------------------------------------------------------
# Current cast
# ------------------------------------------------------------

if cast_method == "時間起卦":
    bits, moving, cast_meta = time_cast(datetime.now())
elif cast_method == "數字起卦":
    bits, moving, cast_meta = number_cast(int(n1), int(n2))
else:
    bits, moving, cast_meta = coin_cast(seed if seed != 0 else None)

base_no = bits_to_number(bits)
base_name = HEXAGRAM_BY_NO[base_no]["name"]

changed = transform_bits(bits, moving)
changed_no = bits_to_number(changed)
changed_name = HEXAGRAM_BY_NO[changed_no]["name"]

mutual = mutual_bits(bits)
mutual_no = bits_to_number(mutual)
mutual_name = HEXAGRAM_BY_NO[mutual_no]["name"]

opposite = opposite_bits(bits)
opposite_name = HEXAGRAM_BY_NO[bits_to_number(opposite)]["name"]

inverse = inverse_bits(bits)
inverse_name = HEXAGRAM_BY_NO[bits_to_number(inverse)]["name"]

tech = technical_score(latest)
mkt = market_score(latest_mkt)
iching, composite = composite_score(base_no, moving, tech, mkt)
signal = signal_from_score(composite)

# ------------------------------------------------------------
# Header
# ------------------------------------------------------------

st.success(f"{symbol}｜資料截至 {stock.index[-1].date()}")

c1, c2, c3 = st.columns(3)
with c1:
    st.metric("最新價", f"{latest['Close']:.2f}")
with c2:
    st.metric("RSI14", f"{latest['RSI14']:.1f}")
with c3:
    st.metric("綜合分數", f"{composite:+.2f}")

st.markdown(
    f"""
    <div class="signal">
        <div class="muted">模型方向</div>
        <div class="signal-title">{signal}</div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ------------------------------------------------------------
# Tabs
# ------------------------------------------------------------

tab1, tab2, tab3, tab4 = st.tabs(
    ["☯️ 卦象", "📈 技術面", "📊 歷史回測", "📋 資料"]
)

with tab1:
    st.subheader(f"本卦：{base_name}")
    st.code(line_display(bits, moving))

    a, b, c = st.columns(3)
    with a:
        st.metric("本卦", base_name)
    with b:
        st.metric("動爻", "、".join(str(x) for x in moving) if moving else "無")
    with c:
        st.metric("變卦", changed_name)

    st.write(f"互卦：**{mutual_name}**")
    st.write(f"錯卦：**{opposite_name}**")
    st.write(f"綜卦：**{inverse_name}**")

    if cast_method == "三枚銅錢":
        st.write(f"銅錢結果：`{cast_meta['coin_values']}`")

    st.divider()
    st.subheader("模型分解")

    d1, d2, d3 = st.columns(3)
    with d1:
        st.metric("易經因子", f"{iching:+.2f}")
    with d2:
        st.metric("技術因子", f"{tech:+.2f}")
    with d3:
        st.metric("大盤因子", f"{mkt:+.2f}")

    st.caption(
        "V2 的易經分數是研究用先驗因子；正式驗證時應以樣本外回測重新估計權重，"
        "避免把主觀卦象解讀誤當成統計事實。"
    )

with tab2:
    st.subheader("價格與均線")
    st.plotly_chart(price_chart(stock_i), use_container_width=True)

    t = pd.DataFrame(
        {
            "指標": ["MA5", "MA20", "MA60", "RSI14", "MACD", "MACD Signal", "ATR14", "成交量比"],
            "數值": [
                latest["MA5"],
                latest["MA20"],
                latest["MA60"],
                latest["RSI14"],
                latest["MACD"],
                latest["MACDSignal"],
                latest["ATR14"],
                latest["VOL_RATIO"],
            ],
        }
    )
    st.dataframe(t, hide_index=True, use_container_width=True)

    st.subheader("大盤環境")
    st.write(
        f"台灣加權指數：**{latest_mkt['Close']:.2f}**｜"
        f"MA20：**{latest_mkt['MA20']:.2f}**｜"
        f"MA60：**{latest_mkt['MA60']:.2f}**"
    )

with tab3:
    st.subheader("逐日時間卦回測")

    with st.spinner("建立歷史卦象與未來報酬資料..."):
        bt = build_daily_cast_features(stock, market, cast_hour=cast_hour)

    if bt.empty:
        st.warning("資料不足，無法完成回測。請增加行情期間。")
    else:
        summary = summarize_backtest(bt, min_score=min_score)

        m1, m2, m3, m4 = st.columns(4)
        with m1:
            st.metric("樣本數", summary["samples"])
        with m2:
            st.metric("隔日方向命中", f"{summary['direction_1d']*100:.1f}%")
        with m3:
            st.metric("5日方向命中", f"{summary['direction_5d']*100:.1f}%")
        with m4:
            st.metric("平均5日報酬", f"{summary['avg_5d']*100:+.2f}%")

        st.write(
            f"平均隔日報酬：**{summary['avg_1d']*100:+.2f}%**｜"
            f"中位數：**{summary['median_1d']*100:+.2f}%**"
        )

        curve = equity_curve_from_signals(
            bt[bt["CompositeScore"].abs() >= min_score]
        )

        if not curve.empty:
            st.subheader("模型累積報酬（簡化、不含交易成本）")
            st.plotly_chart(equity_chart(curve), use_container_width=True)

        st.subheader("64 卦歷史統計")
        stats = hexagram_stats(bt)

        if not stats.empty:
            view = stats.copy()
            view["隔日上漲率"] = (view["up_1d"] * 100).round(1)
            view["平均隔日"] = (view["avg_1d"] * 100).round(2)
            view["5日上漲率"] = (view["up_5d"] * 100).round(1)
            view["平均5日"] = (view["avg_5d"] * 100).round(2)
            view = view[
                ["HexNo", "Hexagram", "samples", "隔日上漲率",
                 "平均隔日", "5日上漲率", "平均5日"]
            ]
            view.columns = [
                "卦序", "卦名", "樣本", "隔日上漲率",
                "平均隔日%", "5日上漲率", "平均5日%"
            ]
            st.dataframe(view, hide_index=True, use_container_width=True)

        st.download_button(
            "⬇️ 匯出完整回測 CSV",
            dataframe_csv(bt),
            file_name=f"{symbol.replace('.', '_')}_iching_backtest.csv",
            mime="text/csv",
            use_container_width=True,
        )

with tab4:
    st.subheader("最近行情")
    show = stock_i.tail(100).reset_index()
    st.dataframe(show, use_container_width=True)

    st.download_button(
        "⬇️ 匯出行情 CSV",
        dataframe_csv(show),
        file_name=f"{symbol.replace('.', '_')}_market_data.csv",
        mime="text/csv",
        use_container_width=True,
    )

st.divider()

st.warning(
    """
    ⚠️ 重要提醒

    1. 易經屬於傳統占筮文化，本 App 不宣稱卦象具有已被證實的股票預測能力。
    2. 回測存在資料探勘、樣本偏誤、交易成本、滑價與市場制度變化等問題。
    3. 本版本的「易經先驗分數」是研究用起點，不應直接視為投資訊號。
    4. 真正研究預測力時，應使用時間切分的訓練／驗證／樣本外測試。
    """
)

st.caption("易經 × 台股量化研究 V2｜僅供研究、學習與娛樂用途")
