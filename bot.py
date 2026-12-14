"""SMC signal bot — система A + фільтр об'єму.

H4 наратив -> H4 FVG -> тест -> свіп фітілем на H1 -> BOS M5 -> вхід по ринку,
стоп за маніпуляцію M5, тейк 1:4. Без п'ятниць. Об'єм руху свіп->BOS < 1.83x середнього.
Інструменти: EURUSD, GBPUSD, GER40, NAS100, AUDUSD, JP225 (котирування Capital.com, демо API).

Працює поруч із сервером FreeChart і пише від імені того самого бота, але НЕ читає повідомлення
(getUpdates лишається за сервером FreeChart, тож конфлікту немає). Сигнали йдуть лише в один особистий чат.

Змінні середовища:
  BOT_TOKEN       - токен бота FreeChart (той самий, що в сервісі freechart-server)
  CHAT_ID         - твій Telegram ID (дізнатися: @userinfobot); сигнали йдуть тільки сюди
  CAP_EMAIL       - email акаунта Capital.com
  CAP_API_KEY     - API-ключ (Settings -> API integrations)
  CAP_PASSWORD    - пароль, який ти задав для цього ключа
  CAP_ENV         - demo (за замовчуванням) або live
  STATE_DIR       - необов'язково: папка для state.json (напр. /data, якщо підключено Volume)
  FREECHART_URL, SIGNAL_KEY - необов'язково, на майбутнє: тоді сигнали ще й ідуть на графік FreeChart
  DEPOSIT         - розмір рахунку в USD для розрахунку лота (за замовчуванням 5000)
  RISK_PCT        - ризик на угоду у % (за замовчуванням 1)
  SPEC_GER40, SPEC_NAS100, SPEC_JP225 - розмір контракту індексу у брокера: "розмір,валюта",
                    напр. "1,EUR" = 1 лот дає 1 EUR за пункт (див. специфікацію символу на платформі)
"""
import json, os, time, traceback
from datetime import datetime, timezone, timedelta
from zoneinfo import ZoneInfo
import numpy as np, requests

# ---------------------------------------------------------------- settings
INSTR = {  # Capital.com epic: (display, spread used in backtest, price digits, pip size)
    "EURUSD": ("EURUSD", 0.00010, 5, 0.0001),
    "GBPUSD": ("GBPUSD", 0.00015, 5, 0.0001),
    "AUDUSD": ("AUDUSD", 0.00012, 5, 0.0001),
    "DE40": ("GER40", 1.5, 1, 1.0),
    "US100": ("NAS100", 1.5, 1, 1.0),
    "J225": ("JP225", 10.0, 0, 1.0),
}
SEARCH = {"GER40": "Germany 40", "NAS100": "US Tech 100", "JP225": "Japan 225", "US500": "US 500", "US30": "Wall Street",
          "UK100": "UK 100", "FR40": "France 40"}   # fallback search terms
RR = 4.0
DEPOSIT = float(os.environ.get("DEPOSIT", "5000") or 5000)
RISK_PCT = float(os.environ.get("RISK_PCT", "1") or 1)
RISK_PCT_APLUS = float(os.environ.get("RISK_PCT_APLUS", "1.5") or 1.5)   # risk on ⭐ A+ setups
SKIP_MONDAY = os.environ.get("SKIP_MONDAY", "0") == "1"
PEERS = {"EURUSD": ["GBPUSD", "AUDUSD"], "GBPUSD": ["EURUSD"], "AUDUSD": ["EURUSD"],
         "NAS100": ["GER40"], "GER40": ["NAS100"], "JP225": ["NAS100"]}
# contract size per 1 lot and the currency the price is quoted in
SPEC = {"EURUSD": (100000, "USD"), "GBPUSD": (100000, "USD"), "AUDUSD": (100000, "USD"),
        "GER40": (1, "EUR"), "NAS100": (1, "USD"), "JP225": (1, "JPY")}
for _k in ("GER40", "NAS100", "JP225", "US500", "US30", "UK100", "FR40"):
    _v = os.environ.get("SPEC_" + _k)
    if _v:
        try: _a, _c = _v.split(","); SPEC[_k] = (float(_a), _c.strip().upper())
        except Exception: print("bad SPEC_" + _k, _v)
VLEG_MAX = 1.83
D1VOL_MIN = 0.87      # skip setups when the last 5 days' volume is < 0.87x the 100-day average (quiet market)
SIGNAL_MAX_AGE = 15 * 60          # don't send setups older than this (s)
TG = os.environ.get("BOT_TOKEN") or os.environ.get("TELEGRAM_TOKEN", "")
CHAT_ID = os.environ.get("CHAT_ID", "").strip()
FREECHART_URL = os.environ.get("FREECHART_URL", "").rstrip("/")
SIGNAL_KEY = os.environ.get("SIGNAL_KEY", "")
FC_SYM = {"EURUSD": "EUR/USD", "GBPUSD": "GBP/USD", "AUDUSD": "AUD/USD", "GER40": "GER40", "NAS100": "NAS100", "JP225": "JP225"}
CAP_EMAIL = os.environ.get("CAP_EMAIL", "").strip()
CAP_KEY = os.environ.get("CAP_API_KEY", "").strip()
CAP_PASS = os.environ.get("CAP_PASSWORD", "")
CAP_HOST = "https://api-capital.backend-capital.com" if os.environ.get("CAP_ENV", "demo") == "live" else "https://demo-api-capital.backend-capital.com"
STATE = os.path.join(os.environ.get("STATE_DIR", "."), "state.json")


# ---------------------------------------------------------------- strategy (same code path as the backtest)
def fractals(h, l, n=2):
    N = len(h); sh = np.zeros(N, bool); sl = np.zeros(N, bool)
    for i in range(n, N - n):
        if h[i] == h[i - n:i + n + 1].max() and h[i] > h[i - n:i].max(): sh[i] = True
        if l[i] == l[i - n:i + n + 1].min() and l[i] < l[i - n:i].min(): sl[i] = True
    return sh, sl


def narrative(h4):
    h, l, c = h4["high"], h4["low"], h4["close"]
    sh, sl = fractals(h, l)
    nar = np.zeros(len(c), int); cur = 0; lsh = lsl = None
    for k in range(len(c)):
        if k >= 2 and sh[k - 2]: lsh = h[k - 2]
        if k >= 2 and sl[k - 2]: lsl = l[k - 2]
        if lsh is not None and c[k] > lsh: cur = 1; lsh = None
        elif lsl is not None and c[k] < lsl: cur = -1; lsl = None
        nar[k] = cur
    return nar


def d1_vol_regime(h1):
    """(close_time[], ratio[]) of daily volume: mean of last 5 UTC days / mean of last 100 days"""
    day = h1["t"] // 86400
    keys, inv = np.unique(day, return_inverse=True)
    vol = np.bincount(inv, weights=h1["volume"])
    v5 = np.convolve(vol, np.ones(5) / 5, mode="full")[:len(vol)]
    v100 = np.array([vol[max(0, i - 99):i + 1].mean() if i >= 99 else np.nan for i in range(len(vol))])
    return keys * 86400 + 86400, v5 / v100


def find_setups(m5, h1, h4, spread, since=0):
    """m5/h1/h4: dict of numpy arrays t(open time, s), open, high, low, close, volume — complete candles only.
    Returns setups whose entry time >= since."""
    nar = narrative(h4); h4t = h4["t"]; h4c = h4t + 14400
    nar_at = lambda tc: nar[np.searchsorted(h4c, tc, side="right") - 1] if np.searchsorted(h4c, tc, side="right") > 0 else 0
    T1, T5 = h1["t"], m5["t"]
    f1 = fractals(h1["high"], h1["low"]); f5 = fractals(m5["high"], m5["low"])
    dv_t, dv = d1_vol_regime(h1)
    out = []
    for k in range(2, len(h4t)):
        t_form = h4t[k] + 14400
        if t_form < since - 12 * 86400: continue
        for d in (1, -1):
            if nar_at(t_form) != d: continue
            if d == 1:
                if not h4["low"][k] > h4["high"][k - 2]: continue
                top, bot = h4["low"][k], h4["high"][k - 2]
            else:
                if not h4["high"][k] < h4["low"][k - 2]: continue
                top, bot = -h4["high"][k], -h4["low"][k - 2]
            L = h1["low"] if d == 1 else -h1["high"]; C = h1["close"] if d == 1 else -h1["close"]
            swl = f1[1] if d == 1 else f1[0]
            i = np.searchsorted(T1, t_form); i0 = None
            for x in range(i, min(i + 120, len(L))):
                if L[x] <= top: i0 = x; break
            if i0 is None: continue

            def invalid(x):
                tc = T1[x] + 3600
                return (tc % 14400 == 0 and C[x] < bot) or nar_at(tc) == -d
            j = None; bad = False
            for x in range(i0, min(i0 + 48, len(L) - 2)):
                if invalid(x): bad = True; break
                if swl[x] and L[x] <= top: j = x; break
            if bad or j is None: continue
            test_low = L[j]; m = None
            for x in range(j + 3, min(j + 51, len(L))):
                if L[x] < test_low:
                    m = x if C[x] > test_low else None; break
                if invalid(x): break
            if m is None: continue
            ts = T1[m]
            l5 = m5["low"] if d == 1 else -m5["high"]; h5 = m5["high"] if d == 1 else -m5["low"]
            c5 = m5["close"] if d == 1 else -m5["close"]; sh5 = f5[0] if d == 1 else f5[1]
            a = np.searchsorted(T5, ts)
            if a >= len(l5): continue
            s = a + int(np.argmin(l5[a:a + 12]))
            refs = [y for y in range(max(0, s - 600), s) if sh5[y] and y + 2 <= s]
            if not refs: continue
            ref = h5[refs[-1]]; man = l5[s]; start = np.searchsorted(T5, ts + 3600); y_bos = None
            for y in range(s + 1, min(s + 289, len(c5))):
                man = min(man, l5[y])
                if y >= start and c5[y] > ref: y_bos = y; break
            if y_bos is None: continue
            t_order = int(T5[y_bos] + 300)
            if t_order < since: continue
            entry = c5[y_bos] + spread; sl = man - spread; risk = entry - sl
            if risk <= 2 * spread: continue
            pre = m5["volume"][max(0, s - 60):s].mean(); leg = m5["volume"][s:y_bos + 1].mean()
            v_leg = leg / pre if pre > 0 else np.inf
            wd = datetime.fromtimestamp(t_order, timezone.utc).weekday()
            qd = np.searchsorted(dv_t, t_order, side="right") - 1
            d1v = float(dv[qd]) if qd >= 0 and np.isfinite(dv[qd]) else np.nan
            out.append(dict(d=d, t=t_order, entry=float(entry * d), sl=float(sl * d), tp=float((entry + RR * risk) * d),
                            fvg=(float(bot * d), float(top * d)), fvg_t=int(h4t[k]), test_t=int(T1[j]), sweep_t=int(ts),
                            ref=float(ref * d), v_leg=float(v_leg), friday=wd == 4, d1v=d1v,
                            ok=(wd != 4 and v_leg < VLEG_MAX and not (d1v < D1VOL_MIN))))
    return out


def daily_from_h1(h1):
    day = h1["t"] // 86400
    keys, idx = np.unique(day, return_index=True); idx = list(idx) + [len(day)]
    hi = np.array([h1["high"][a:b].max() for a, b in zip(idx[:-1], idx[1:])])
    lo = np.array([h1["low"][a:b].min() for a, b in zip(idx[:-1], idx[1:])])
    return keys * 86400, hi, lo


def enrich(sym, s, h1, m5, peer_h1):
    """SMT with correlated instruments, previous-day discount/premium and D1-FVG confluence (A+)"""
    d = s["d"]
    # SMT: correlated instrument did NOT take its own test-hour extreme between test and sweep
    v = []
    for p in PEERS.get(sym, []):
        ph = peer_h1.get(p)
        if ph is None or not len(ph["t"]): continue
        i = np.searchsorted(ph["t"], s["test_t"]); j = np.searchsorted(ph["t"], s["sweep_t"])
        if i >= len(ph["t"]) or j >= len(ph["t"]) or ph["t"][i] != s["test_t"] or ph["t"][j] != s["sweep_t"] or j < i + 3: continue
        if d == 1: v.append(ph["low"][i + 3:j + 1].min() > ph["low"][i])
        else: v.append(ph["high"][i + 3:j + 1].max() < ph["high"][i])
    s["smt"] = bool(v) and any(v)
    # previous UTC day range position (0 = discount for longs / premium for shorts)
    dt, dh, dl = daily_from_h1(h1)
    kd = np.searchsorted(dt + 86400, s["t"], side="right")
    s["pd"] = np.nan
    if kd >= 1 and dh[kd - 1] > dl[kd - 1]:
        x = (s["entry"] - dl[kd - 1]) / (dh[kd - 1] - dl[kd - 1]); s["pd"] = float(x if d == 1 else 1 - x)
    # A+: H4 FVG overlaps a same-direction D1 FVG that was formed before it and not yet filled at entry
    flo, fhi = sorted(s["fvg"]); s["aplus"] = False
    for i in range(2, kd):
        if d == 1 and dl[i] > dh[i - 2]: lo, hi = dh[i - 2], dl[i]
        elif d == -1 and dh[i] < dl[i - 2]: lo, hi = dh[i], dl[i - 2]
        else: continue
        tc = dt[i] + 86400
        if tc > s["fvg_t"] + 14400 or hi < flo or lo > fhi: continue
        a = np.searchsorted(h1["t"], tc); b = np.searchsorted(h1["t"] + 3600, s["t"], side="right")
        c0 = np.searchsorted(m5["t"], h1["t"][b - 1] + 3600 if b > a else tc); c1 = np.searchsorted(m5["t"] + 300, s["t"], side="right")
        if d == 1: filled = (h1["low"][a:b] <= lo).any() or (m5["low"][c0:c1] <= lo).any()
        else: filled = (h1["high"][a:b] >= hi).any() or (m5["high"][c0:c1] >= hi).any()
        if not filled: s["aplus"] = True; break
    wd = datetime.fromtimestamp(s["t"], timezone.utc).weekday()
    s["ok"] = s["ok"] and (s["smt"] or s["pd"] < 0.5) and not (SKIP_MONDAY and wd == 0)
    return s


# ---------------------------------------------------------------- data (Capital.com REST)
class Cap:
    def __init__(self):
        self.s = requests.Session(); self.t_login = 0; self.cache = {}

    def login(self):
        global CAP_HOST
        errs = []
        for host in [CAP_HOST] + [h for h in ("https://demo-api-capital.backend-capital.com", "https://api-capital.backend-capital.com") if h != CAP_HOST]:
            r = self.s.post(host + "/api/v1/session", timeout=30, headers={"X-CAP-API-KEY": CAP_KEY},
                            json={"identifier": CAP_EMAIL, "password": CAP_PASS, "encryptedPassword": False})
            if r.status_code == 200:
                if host != CAP_HOST: print("logged in via", host, flush=True)
                CAP_HOST = host; break
            errs.append(f"{'demo' if 'demo' in host else 'live'} {r.status_code}: {r.text[:200]}")
            print("LOGIN ERROR", errs[-1], flush=True)
        else:
            raise RuntimeError("login failed — " + " | ".join(errs))
        self.s.headers.update({"CST": r.headers["CST"], "X-SECURITY-TOKEN": r.headers["X-SECURITY-TOKEN"]})
        self.t_login = time.time()

    def get(self, path, params=None):
        if time.time() - self.t_login > 8 * 60: self.login()          # session dies after 10 min idle
        for attempt in range(3):
            r = self.s.get(CAP_HOST + path, params=params, timeout=30)
            if r.status_code == 401: self.login(); continue
            if r.status_code == 429: time.sleep(2); continue
            if r.status_code == 404: return None
            r.raise_for_status(); time.sleep(0.15); return r.json()
        raise RuntimeError(f"GET {path} failed")

    def price(self, epic):
        j = self.get(f"/api/v1/markets/{epic}") or {}
        sn = j.get("snapshot") or {}
        b, o = sn.get("bid"), sn.get("offer")
        return (float(b) + float(o)) / 2 if b and o else None

    def resolve(self, epic, sym):
        if self.get(f"/api/v1/markets/{epic}") is not None: return epic
        j = self.get("/api/v1/markets", {"searchTerm": SEARCH.get(sym, sym)}) or {}
        mk = j.get("markets") or []
        if not mk: raise RuntimeError(f"market not found: {sym}")
        print("epic", sym, "->", mk[0]["epic"], mk[0].get("instrumentName"), flush=True)
        return mk[0]["epic"]

    def _fetch(self, epic, res, frm, to):
        j = self.get(f"/api/v1/prices/{epic}", {"resolution": res, "max": 1000,
                     "from": datetime.fromtimestamp(frm, timezone.utc).strftime("%Y-%m-%dT%H:%M:%S"),
                     "to": datetime.fromtimestamp(to, timezone.utc).strftime("%Y-%m-%dT%H:%M:%S")}) or {}
        out = {}
        mid = lambda p: (float(p["bid"]) + float(p["ask"])) / 2 if p.get("ask") is not None else float(p["bid"])
        for p in j.get("prices", []):
            t = int(datetime.strptime(p["snapshotTimeUTC"][:19], "%Y-%m-%dT%H:%M:%S").replace(tzinfo=timezone.utc).timestamp())
            out[t] = (mid(p["openPrice"]), mid(p["highPrice"]), mid(p["lowPrice"]), mid(p["closePrice"]), float(p.get("lastTradedVolume") or 0))
        return out

    def bars(self, epic, res, sec, days):
        """cached candles; first call loads `days` of history in 1000-bar windows, later calls only the tail"""
        key = (epic, res); now = int(time.time()); c = self.cache.setdefault(key, {})
        if not hasattr(self, "keep"): self.keep = {}
        have = min(c) if c else None
        start = (max(c) - 6 * sec) if c and have <= now - days * 86400 + 4 * 86400 else now - days * 86400
        if c and start == now - days * 86400: c.clear()
        t = start
        while t < now:
            c.update(self._fetch(epic, res, t, min(now, t + 999 * sec))); t += 999 * sec
        keep = self.keep.setdefault(key, days); self.keep[key] = keep = max(keep, days)
        for k in [k for k in c if k < now - keep * 86400]: del c[k]
        ts = sorted(k for k in c if k + sec <= now and k >= now - days * 86400)   # complete candles, requested window
        a = np.array([c[k] for k in ts]) if ts else np.zeros((0, 5))
        return dict(t=np.array(ts, dtype=np.int64), open=a[:, 0], high=a[:, 1], low=a[:, 2], close=a[:, 3], volume=a[:, 4])


def h4_from_h1(h1):
    """build UTC-aligned H4 (00,04,08...) from H1, like the backtest"""
    if not len(h1["t"]): return {k: v[:0] for k, v in h1.items()}
    g = h1["t"] // 14400 * 14400; keys, idx = np.unique(g, return_index=True); idx = list(idx) + [len(g)]
    out = dict(t=keys, open=[], high=[], low=[], close=[], volume=[])
    for a, b in zip(idx[:-1], idx[1:]):
        out["open"].append(h1["open"][a]); out["high"].append(h1["high"][a:b].max()); out["low"].append(h1["low"][a:b].min())
        out["close"].append(h1["close"][b - 1]); out["volume"].append(h1["volume"][a:b].sum())
    out = {k: np.array(v) for k, v in out.items()}
    if (out["t"][-1] + 14400) > h1["t"][-1] + 3600:                    # drop the H4 still in progress
        out = {k: v[:-1] for k, v in out.items()}
    return out


CAP = Cap()


# ---------------------------------------------------------------- telegram + state
def load_state():
    try: return json.load(open(STATE))
    except Exception: return {"sent": [], "open": {}, "closed": []}


def save_state(st):
    tmp = STATE + ".tmp"; json.dump(st, open(tmp, "w")); os.replace(tmp, STATE)


def tg(method, **params):
    try:
        j = requests.post(f"https://api.telegram.org/bot{TG}/{method}", json=params, timeout=30).json()
        if not j.get("ok"): print("TELEGRAM ERROR:", j, flush=True)
        return j
    except Exception as e:
        print("tg error", e, flush=True); return {}


def send(st, text):
    tg("sendMessage", chat_id=CHAT_ID, text=text, parse_mode="HTML", disable_web_page_preview=True)


def to_freechart(sym, s):
    """optional: show the signal on the FreeChart chart (off unless FREECHART_URL and SIGNAL_KEY are set)"""
    if not (FREECHART_URL and SIGNAL_KEY): return
    try:
        requests.post(FREECHART_URL + "/api/signal", timeout=15, json=dict(
            key=SIGNAL_KEY, sym=FC_SYM.get(sym, sym), side="buy" if s["d"] == 1 else "sell", price=s["entry"],
            sl=s["sl"], tp=s["tp"], tf="5m", note="SMC: H4 FVG → свіп H1 → BOS M5", time=s["t"] * 1000))
    except Exception as e:
        print("freechart error", e)


def fmt_t(t): return datetime.fromtimestamp(t, timezone.utc).strftime("%d.%m %H:%M UTC")


def stats_text(st):
    cl = st["closed"]
    if not cl: return "Закритих сигналів ще немає."
    r = [c["R"] for c in cl]; w = sum(x > 0 for x in r)
    lines = [f"📊 <b>Результати сигналів</b>", f"Угод: {len(r)} · виграшних: {w} ({100*w/len(r):.0f}%)",
             f"Сума: <b>{sum(r):+.1f}R</b> · середня: {np.mean(r):+.2f}R"]
    by = {}
    for c in cl: by.setdefault(c["sym"], []).append(c["R"])
    lines += [f"{s}: {len(v)} угод, {sum(v):+.1f}R" for s, v in sorted(by.items())]
    return "\n".join(lines)


def usd_per_unit(ccy):
    """value in USD of 1 unit of the quote currency"""
    if ccy == "USD": return 1.0
    try:
        if ccy == "EUR": return CAP.price("EURUSD")
        if ccy == "JPY":
            p = CAP.price("USDJPY"); return 1 / p if p else None
        if ccy == "GBP": return CAP.price("GBPUSD")
    except Exception as e:
        print("fx rate error", e)
    return None


def risk_pct(s): return RISK_PCT_APLUS if s.get("aplus") else RISK_PCT


def position_size(sym, s):
    size, ccy = SPEC[sym]; rate = usd_per_unit(ccy)
    risk_usd = DEPOSIT * risk_pct(s) / 100
    dist = abs(s["entry"] - s["sl"])
    if not rate or dist <= 0: return None, risk_usd
    lots = risk_usd / (dist * size * rate)
    return int(lots * 100) / 100, risk_usd          # round DOWN to 0.01 so risk never exceeds the limit


def lot_line(sym, s):
    lots, risk_usd = position_size(sym, s)
    rp = risk_pct(s)
    if lots is None: return f"Об'єм: не вдалося порахувати (ризик {rp:g}% = ${risk_usd:,.0f})"
    if lots < 0.01: return f"Об'єм: менше 0.01 лота — стоп завеликий для ризику {rp:g}%"
    size, ccy = SPEC[sym]
    note = "" if size == 100000 else f" · контракт {size:g} {ccy}/пункт"
    return f"Об'єм: <b>{lots:.2f} лота</b> (ризик {rp:g}% = ${risk_usd:,.0f}){note}"


def signal_text(sym, s, digits, pip):
    side = "🟢 LONG" if s["d"] == 1 else "🔴 SHORT"
    risk = abs(s["entry"] - s["sl"]) / pip
    unit = "піпсів" if pip < 1 else "пунктів"
    p = lambda x: f"{x:.{digits}f}"
    head = "⭐ <b>A+</b> · H4 FVG всередині D1 FVG\n" if s.get("aplus") else ""
    conf = " · ".join(x for x in ["SMT ✅" if s.get("smt") else "", "дисконт попер. дня ✅" if s.get("pd", 1) < 0.5 else ""] if x)
    return (head + f"<b>{side} {sym}</b>\n"
            f"Вхід по ринку ≈ <b>{p(s['entry'])}</b>\n"
            f"Стоп: <b>{p(s['sl'])}</b> ({risk:.1f} {unit})\n"
            f"Тейк 1:4: <b>{p(s['tp'])}</b>\n"
            + lot_line(sym, s) + "\n\n"
            f"H4 FVG {p(min(s['fvg']))}–{p(max(s['fvg']))} ({fmt_t(s['fvg_t'])})\n"
            f"Тест H1: {fmt_t(s['test_t'])} · свіп H1: {fmt_t(s['sweep_t'])}\n"
            f"BOS M5 через {p(s['ref'])} · об'єм руху {s['v_leg']:.2f}× · денний об'єм {s['d1v']:.2f}×\n"
            f"Підтвердження: {conf}\n"
            f"Сигнал: {fmt_t(s['t'])}")


def skip_reasons(s):
    """why a found setup was not signalled (empty list = it passes all filters)"""
    r = []
    wd = datetime.fromtimestamp(s["t"], timezone.utc).weekday()
    if wd == 4: r.append("п'ятниця (п'ятниці виключені)")
    if SKIP_MONDAY and wd == 0: r.append("понеділок вимкнено (SKIP_MONDAY)")
    if not s["v_leg"] < VLEG_MAX: r.append(f"об'єм руху {s['v_leg']:.2f}× ≥ {VLEG_MAX}")
    if s["d1v"] < D1VOL_MIN: r.append(f"денний об'єм {s['d1v']:.2f}× < {D1VOL_MIN}")
    if not (s.get("smt") or s.get("pd", 1) < 0.5):
        r.append(f"немає SMT і вхід не в {'дисконті' if s['d'] == 1 else 'премії'} попер. дня ({s.get('pd', float('nan')):.2f})")
    return r


def setup_line(sym, s, digits):
    p = lambda x: f"{x:.{digits}f}"
    return (f"{sym} {'LONG' if s['d'] == 1 else 'SHORT'} · вхід {p(s['entry'])} · SL {p(s['sl'])} · {fmt_t(s['t'])}\n"
            f"FVG {p(min(s['fvg']))}–{p(max(s['fvg']))} · свіп {fmt_t(s['sweep_t'])}")


def check_open(st, sym_key, m5, info):
    """close open signals whose SL/TP was hit (SL first if both in one candle, as in the backtest)"""
    sym, _, digits, _ = info
    for key, v in list(st["open"].items()):
        if v["inst"] != sym_key: continue
        idx = np.flatnonzero(m5["t"] >= v["t"])
        for i in idx:
            lo, hi = m5["low"][i], m5["high"][i]
            hit_sl = lo <= v["sl"] if v["d"] == 1 else hi >= v["sl"]
            hit_tp = hi >= v["tp"] if v["d"] == 1 else lo <= v["tp"]
            if hit_sl or hit_tp:
                R = -1.0 if hit_sl else RR
                st["closed"].append(dict(sym=sym, d=v["d"], t=v["t"], exit=int(m5["t"][i]), R=R))
                del st["open"][key]
                send(st, f"{'✅ ТЕЙК' if R > 0 else '❌ СТОП'} {sym} {'LONG' if v['d']==1 else 'SHORT'} · {R:+.0f}R\n"
                         f"Вхід {v['entry']:.{digits}f} ({fmt_t(v['t'])}) → {fmt_t(int(m5['t'][i]))}\n\n" + stats_text(st))
                break


def scan(st):
    now = int(time.time()); D = {}
    for inst, info in INSTR.items():
        try:
            epic = EPIC.get(inst) or inst
            m5 = CAP.bars(epic, "MINUTE_5", 300, 24); h1 = CAP.bars(epic, "HOUR", 3600, 150)
            if len(m5["t"]) >= 500: D[inst] = (m5, h1, h4_from_h1(h1))
        except Exception as e:
            print(info[0], "data error", e)
    peer_h1 = {INSTR[i][0]: v[1] for i, v in D.items()}
    for inst, (m5, h1, h4) in D.items():
        info = INSTR[inst]; sym, spread, digits, pip = info
        check_open(st, inst, m5, info)
        for s in find_setups(m5, h1, h4, spread, since=now - SIGNAL_MAX_AGE):
            key = f"{sym}|{s['d']}|{s['fvg_t']}|{s['sweep_t']}"
            if key in st["sent"]: continue
            s = enrich(sym, s, h1, m5, peer_h1)
            why = skip_reasons(s)
            if not why and any(v["inst"] == inst for v in st["open"].values()):    # one position per instrument
                why = [f"по {sym} вже відкрита угода"]
            if why:
                st["sent"].append(key); st["sent"] = st["sent"][-500:]
                sk = f"{sym}|{s['d']}|{s['sweep_t']}"; st.setdefault("skipped", [])
                if SHOW_SKIPPED and sk not in st["skipped"]:
                    st["skipped"] = (st["skipped"] + [sk])[-300:]
                    send(st, "⚪ Сетап пропущено\n" + setup_line(sym, s, digits) + "\nПричина: " + "; ".join(why))
                print("SKIPPED", key, why, flush=True)
                continue
            st["sent"].append(key); st["sent"] = st["sent"][-500:]
            st["open"][key] = dict(inst=inst, sym=sym, d=s["d"], t=s["t"], entry=round(s["entry"], digits),
                                   sl=round(s["sl"], digits), tp=round(s["tp"], digits))
            send(st, signal_text(sym, s, digits, pip)); to_freechart(sym, s); print("SIGNAL", key, flush=True)


# ---------------------------------------------------------------- RSI(2) mean reversion on indices (daily, long only)
RSI2_ON = os.environ.get("RSI2", "1") == "1"
RSI_INSTR = {"DE40": ("GER40", 1), "US100": ("NAS100", 1), "US500": ("US500", 1), "US30": ("US30", 0),
             "UK100": ("UK100", 1), "FR40": ("FR40", 1), "J225": ("JP225", 0)}      # order = priority (as backtest)
RSI_LEVEL, RSI_ATR_MULT, RSI_MAX_DAYS, RSI_MAX_OPEN = 10.0, 2.0, 10, 3
NY = ZoneInfo("America/New_York")


def ny_day(t):
    """trading day key: day rolls at 17:00 New York (same as the backtest)"""
    return (datetime.fromtimestamp(int(t), NY) + timedelta(hours=7)).date().isoformat()


def rsi_daily_bars(h1, last_price=None, now=None):
    """D1 bars (17:00 NY roll) from H1; the running day is closed with the live price"""
    days = {}
    for i, t in enumerate(h1["t"]):
        k = ny_day(t); b = days.get(k)
        if b is None: days[k] = [h1["open"][i], h1["high"][i], h1["low"][i], h1["close"][i], 1]
        else: b[1] = max(b[1], h1["high"][i]); b[2] = min(b[2], h1["low"][i]); b[3] = h1["close"][i]; b[4] += 1
    if last_price is not None and now is not None:
        k = ny_day(now); b = days.get(k)
        if b is None: days[k] = [last_price, last_price, last_price, last_price, 5]
        else: b[1] = max(b[1], last_price); b[2] = min(b[2], last_price); b[3] = last_price; b[4] = max(b[4], 5)
    keys = [k for k in sorted(days) if days[k][4] >= 5]                 # drop stub days (backtest: >= 5 h of data)
    a = np.array([days[k][:4] for k in keys]) if keys else np.zeros((0, 4))
    return keys, a[:, 0], a[:, 1], a[:, 2], a[:, 3]


def rsi_ind(H, L, C):
    d = np.diff(C, prepend=C[0])
    def ewm(x, alpha):                                                   # pandas ewm(alpha, adjust=True)
        out = np.empty(len(x)); num = den = 0.0
        for i, v in enumerate(x):
            num = num * (1 - alpha) + v; den = den * (1 - alpha) + 1; out[i] = num / den
        return out
    up = ewm(np.maximum(d, 0), 0.5); dn = ewm(np.maximum(-d, 0), 0.5)
    rsi = 100 - 100 / (1 + up / np.where(dn == 0, 1e-12, dn))
    pc = np.r_[np.nan, C[:-1]]
    tr = np.maximum(H - L, np.maximum(np.abs(H - pc), np.abs(L - pc)))
    atr = np.array([np.mean(tr[i - 13:i + 1]) if i >= 14 else np.nan for i in range(len(C))])
    sma = lambda n: np.array([np.mean(C[i - n + 1:i + 1]) if i >= n - 1 else np.nan for i in range(len(C))])
    return rsi, sma(200), sma(5), atr


def rsi_lot_line(sym, entry, sl):
    risk_usd = DEPOSIT * RISK_PCT / 100; dist = abs(entry - sl)
    if sym in SPEC:
        lots, _ = position_size(sym, dict(entry=entry, sl=sl))
        size, ccy = SPEC[sym]
        if lots is not None and lots >= 0.01: return f"Об'єм: <b>{lots:.2f} лота</b> (ризик {RISK_PCT:g}% = ${risk_usd:,.0f}) · контракт {size:g} {ccy}/пункт"
        if lots is not None: return f"Об'єм: менше 0.01 лота — стоп завеликий для ризику {RISK_PCT:g}%"
    return (f"Об'єм: ризик {RISK_PCT:g}% = ${risk_usd:,.0f} → ${risk_usd / dist:,.2f} на 1 пункт ціни. "
            f"Лот = це число ÷ вартість пункту 1 лота у твоєму терміналі (додай SPEC_{sym} у Railway, і бот рахуватиме сам)")


def rsi_daily(st):
    """run ~10 min before the 17:00 NY daily close: manage open RSI(2) trades, then look for new entries"""
    now = int(time.time()); pos = st.setdefault("rsi_open", {}); today = ny_day(now)
    data = {}
    for epic, (sym, dg) in RSI_INSTR.items():
        try:
            ep = EPIC.get(epic) or epic
            h1 = CAP.bars(ep, "HOUR", 3600, 330); px = CAP.price(ep)
            if px is None or len(h1["t"]) < 1000: continue
            data[sym] = (ep, dg, h1, px)
        except Exception as e:
            print("rsi data error", sym, e, flush=True)
    # exits
    for sym, p in list(pos.items()):
        if sym not in data: continue
        ep, dg, h1, px = data[sym]
        keys, O, H, L, C = rsi_daily_bars(h1, px, now)
        rsi, s200, s5, atr = rsi_ind(H, L, C)
        lo_since = h1["low"][h1["t"] >= p["t"]]
        held = sum(1 for k in keys if k > p["day"])
        if len(lo_since) and lo_since.min() <= p["sl"]: R, why, ex = -1.0, "стоп", p["sl"]
        elif C[-1] > s5[-1]: R, why, ex = (px - p["entry"]) / (p["entry"] - p["sl"]), "закриття вище SMA5", px
        elif held >= RSI_MAX_DAYS: R, why, ex = (px - p["entry"]) / (p["entry"] - p["sl"]), f"{RSI_MAX_DAYS} днів у позиції", px
        else: continue
        del pos[sym]
        st["closed"].append(dict(sym=f"{sym} RSI2", d=1, t=p["t"], exit=now, R=round(R, 2)))
        send(st, f"{'✅' if R > 0 else '❌'} RSI(2) {sym}: <b>закрий по ринку</b> ≈ {ex:.{dg}f} · {R:+.2f}R\n"
                 f"Причина: {why} · вхід {p['entry']:.{dg}f} ({fmt_t(p['t'])})\n\n" + stats_text(st))
    # entries
    for sym in [v[0] for v in RSI_INSTR.values()]:
        if sym not in data or sym in pos or len(pos) >= RSI_MAX_OPEN: continue
        ep, dg, h1, px = data[sym]
        keys, O, H, L, C = rsi_daily_bars(h1, px, now)
        if len(C) < 201: continue
        rsi, s200, s5, atr = rsi_ind(H, L, C)
        if not (rsi[-1] < RSI_LEVEL and C[-1] > s200[-1] and np.isfinite(atr[-1])): continue
        entry = px; sl = entry - RSI_ATR_MULT * atr[-1]
        pos[sym] = dict(t=now, day=keys[-1], entry=entry, sl=sl)
        send(st, f"🟢 <b>RSI(2) LONG {sym}</b>\nВхід по ринку ≈ <b>{entry:.{dg}f}</b> (закриття дня)\n"
                 f"Стоп: <b>{sl:.{dg}f}</b> ({entry - sl:.{dg}f} пунктів, 2×ATR)\n{rsi_lot_line(sym, entry, sl)}\n\n"
                 f"Тейку немає. Вихід: коли денна свічка закриється вище SMA5 (зараз {s5[-1]:.{dg}f}) "
                 f"або через {RSI_MAX_DAYS} днів — бот напише «закрий».\n"
                 f"RSI(2) = {rsi[-1]:.1f} · ціна вище SMA200 ({s200[-1]:.{dg}f}) · відкрито RSI-угод: {len(pos)}/{RSI_MAX_OPEN}")
        print("RSI2 SIGNAL", sym, entry, sl, flush=True)


def rsi_stop_watch(st):
    """every scan: warn as soon as an open RSI(2) trade hits its stop"""
    for sym, p in list(st.get("rsi_open", {}).items()):
        ep = EPIC.get(next(e for e, v in RSI_INSTR.items() if v[0] == sym)) or sym
        try: px = CAP.price(ep)
        except Exception: continue
        if px is not None and px <= p["sl"]:
            del st["rsi_open"][sym]
            st["closed"].append(dict(sym=f"{sym} RSI2", d=1, t=p["t"], exit=int(time.time()), R=-1.0))
            send(st, f"❌ RSI(2) {sym}: стоп {p['sl']:.1f} · −1R\n\n" + stats_text(st))


def rsi_due(st, now):
    """True once per trading day, 16:50–16:59 New York time, Mon–Fri"""
    ny = datetime.fromtimestamp(now, NY)
    if ny.weekday() >= 5 or not (ny.hour == 16 and ny.minute >= 50): return False
    k = ny.date().isoformat()
    if st.get("rsi_last") == k: return False
    st["rsi_last"] = k; return True


EPIC = {}
SHOW_SKIPPED = os.environ.get("SHOW_SKIPPED", "1") == "1"


def report_today(st):
    """on start: list every setup found since 00:00 UTC today (signalled or not) — information only"""
    since = int(time.time()) // 86400 * 86400; D = {}
    for inst, info in INSTR.items():
        try:
            m5 = CAP.bars(EPIC.get(inst) or inst, "MINUTE_5", 300, 24); h1 = CAP.bars(EPIC.get(inst) or inst, "HOUR", 3600, 150)
            if len(m5["t"]) >= 500: D[inst] = (m5, h1, h4_from_h1(h1))
        except Exception as e:
            print(info[0], "data error", e)
    peer_h1 = {INSTR[i][0]: v[1] for i, v in D.items()}
    lines = []; seen = set()
    for inst, (m5, h1, h4) in D.items():
        sym, spread, digits, pip = INSTR[inst]
        for s in find_setups(m5, h1, h4, spread, since=since):
            s = enrich(sym, s, h1, m5, peer_h1); why = skip_reasons(s)
            key2 = (sym, s["d"], s["sweep_t"])
            if key2 in seen: continue
            seen.add(key2)
            lines.append(setup_line(sym, s, digits) + "\n" + ("✅ проходить усі фільтри" if not why else "⚪ " + "; ".join(why)))
    send(st, "📋 Сетапи за сьогодні (з 00:00 UTC):\n\n" + ("\n\n".join(lines) if lines else
         "жодного сетапу H4 FVG → тест H1 → свіп H1 → BOS M5 не знайдено") + "\n\nДані: " + ", ".join(INSTR[i][0] for i in D))


def main():
    assert TG and CHAT_ID and CAP_EMAIL and CAP_KEY and CAP_PASS, "Потрібні змінні BOT_TOKEN, CHAT_ID, CAP_EMAIL, CAP_API_KEY, CAP_PASSWORD"
    st = load_state(); last_bar = 0
    print(f"config: BOT_TOKEN={'set' if TG else 'EMPTY'} CHAT_ID={CHAT_ID!r} CAP_EMAIL={CAP_EMAIL!r} "
          f"CAP_API_KEY={len(CAP_KEY)} chars CAP_PASSWORD={len(CAP_PASS)} chars", flush=True)
    me = tg("getMe"); print("telegram bot:", (me.get("result") or {}).get("username"), flush=True)
    try:
        CAP.login()
    except Exception as e:
        send(st, "⚠️ Не вдалося увійти в Capital.com API. Перевір CAP_EMAIL, CAP_API_KEY і CAP_PASSWORD у Railway.\n" + str(e)[:300]); raise
    for inst, (sym, *_) in INSTR.items():
        EPIC[inst] = CAP.resolve(inst, sym)
    if RSI2_ON:
        for inst, (sym, _) in RSI_INSTR.items():
            if inst not in EPIC:
                try: EPIC[inst] = CAP.resolve(inst, sym)
                except Exception as e: print("rsi epic error", sym, e, flush=True)
    print("bot started", CAP_HOST, EPIC, flush=True)
    try:
        report_today(st)
    except Exception as e:
        print("report error", e, flush=True)
    send(st, "🤖 Сигнали SMC запущено.\nEURUSD, GBPUSD, AUDUSD, GER40, NAS100, JP225 · BOS M5 · тейк 1:4.\n"
             "Повідомлення приходять тільки тобі. Після кожного закриття — підсумок результатів."
             + ("\n➕ RSI(2): GER40, NAS100, US500, US30, UK100, FR40, JP225 · щодня о 16:50 Нью-Йорка · до 3 угод." if RSI2_ON else ""))
    while True:
        try:
            bar = int(time.time()) // 300
            if bar != last_bar and time.time() % 300 > 20:      # 20 s after each M5 close
                last_bar = bar; scan(st)
                if RSI2_ON:
                    rsi_stop_watch(st)
                    if rsi_due(st, int(time.time())): rsi_daily(st)
            save_state(st)
        except Exception:
            traceback.print_exc()
        time.sleep(5)


if __name__ == "__main__":
    main()
