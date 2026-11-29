"""
soccer_model.py - Dixon-Coles model + walk-forward backtest against closing odds.

Setup:
    pip install numpy pandas scipy

Usage:
    python soccer_model.py backtest --league E0
    python soccer_model.py predict  --league E0 --home Arsenal --away Chelsea
    python soccer_model.py fixtures --league E0 --file fixtures.csv

fixtures.csv needs columns Home, Away. Optional odds columns (leave blank if unknown):
    odds_home, odds_draw, odds_away, odds_over25, odds_under25,
    odds_btts_yes, odds_btts_no, ah_line, ah_odds   (ah_* = home side, e.g. -0.75 @ 1.95)
Rows with odds get an expected-value (EV) check; results are saved to predictions.csv.

League codes (football-data.co.uk):
    E0 Premier League | SP1 La Liga | D1 Bundesliga | I1 Serie A | F1 Ligue 1

Team names must match football-data spelling (e.g. "Man United", "Nott'm Forest").
If a name is not found, the script prints the valid names.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import gammaln
from scipy.stats import poisson

CACHE = Path("data")
SEASONS = ["2122", "2223", "2324", "2425", "2526", "2627"]
MAX_GOALS = 10
XI = 0.0018  # time decay per day: weight halves every ~385 days. Tune this.


# --------------------------------------------------------------------------
# 1. DATA
# --------------------------------------------------------------------------
def load_league(league, seasons=SEASONS):
    """Download (and cache) football-data.co.uk CSVs. The newest season is always refreshed."""
    CACHE.mkdir(exist_ok=True)
    frames = []
    for s in seasons:
        path = CACHE / f"{league}_{s}.csv"
        if not path.exists() or s == seasons[-1]:
            url = f"https://www.football-data.co.uk/mmz4281/{s}/{league}.csv"
            try:
                pd.read_csv(url, encoding="latin-1").to_csv(path, index=False)
            except Exception as e:
                print(f"skipping {s}: {e}")
                if not path.exists():
                    continue
        frames.append(pd.read_csv(path))
    df = pd.concat(frames, ignore_index=True)
    df = df.dropna(subset=["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG"])
    df["Date"] = pd.to_datetime(df["Date"], dayfirst=True, format="mixed")
    df[["FTHG", "FTAG"]] = df[["FTHG", "FTAG"]].astype(int)
    return df.sort_values("Date").reset_index(drop=True)


# --------------------------------------------------------------------------
# 2. MODEL
#    log(lambda_home) = c + home + att[h] - dfn[a]
#    log(lambda_away) = c + att[a] - dfn[h]
#    plus the Dixon-Coles low-score correction (rho) and exponential time decay.
# --------------------------------------------------------------------------
def _logpois(k, lam):
    return k * np.log(lam) - lam - gammaln(k + 1)


def _tau(x, y, lh, la, rho):
    t = np.ones_like(lh)
    m = (x == 0) & (y == 0); t[m] = 1 - lh[m] * la[m] * rho
    m = (x == 0) & (y == 1); t[m] = 1 + lh[m] * rho
    m = (x == 1) & (y == 0); t[m] = 1 + la[m] * rho
    m = (x == 1) & (y == 1); t[m] = 1 - rho
    return t


def _unpack(theta, n):
    att, dfn = theta[3:3 + n], theta[3 + n:3 + 2 * n]
    return theta[0], theta[1], theta[2], att - att.mean(), dfn - dfn.mean()


def _nll(theta, hi, ai, x, y, w, n, ridge):
    c, home, rho, att, dfn = _unpack(theta, n)
    lh = np.exp(c + home + att[hi] - dfn[ai])
    la = np.exp(c + att[ai] - dfn[hi])
    tau = np.clip(_tau(x, y, lh, la, rho), 1e-6, None)
    ll = np.log(tau) + _logpois(x, lh) + _logpois(y, la)
    return -(w * ll).sum() + ridge * ((att ** 2).sum() + (dfn ** 2).sum())


class DixonColes:
    def __init__(self, xi=XI, ridge=1.0):
        self.xi, self.ridge = xi, ridge

    def fit(self, df, as_of=None):
        as_of = as_of or df["Date"].max()
        self.teams = sorted(set(df.HomeTeam) | set(df.AwayTeam))
        self.idx = {t: i for i, t in enumerate(self.teams)}
        n = len(self.teams)
        hi = df.HomeTeam.map(self.idx).to_numpy()
        ai = df.AwayTeam.map(self.idx).to_numpy()
        x, y = df.FTHG.to_numpy(), df.FTAG.to_numpy()
        age = (as_of - df.Date).dt.days.to_numpy()
        w = np.exp(-self.xi * np.clip(age, 0, None))

        theta0 = np.zeros(3 + 2 * n)
        theta0[:2] = [0.2, 0.25]
        bounds = [(None, None), (None, None), (-0.3, 0.3)] + [(None, None)] * (2 * n)
        res = minimize(_nll, theta0, args=(hi, ai, x, y, w, n, self.ridge),
                       method="L-BFGS-B", bounds=bounds)
        self.c, self.home, self.rho, self.att, self.dfn = _unpack(res.x, n)
        return self

    def score_matrix(self, home, away):
        """P[i, j] = probability home scores i and away scores j."""
        i, j = self.idx[home], self.idx[away]
        lh = np.exp(self.c + self.home + self.att[i] - self.dfn[j])
        la = np.exp(self.c + self.att[j] - self.dfn[i])
        g = np.arange(MAX_GOALS + 1)
        P = np.outer(poisson.pmf(g, lh), poisson.pmf(g, la))
        P[0, 0] *= 1 - lh * la * self.rho
        P[0, 1] *= 1 + lh * self.rho
        P[1, 0] *= 1 + la * self.rho
        P[1, 1] *= 1 - self.rho
        return P / P.sum()


# --------------------------------------------------------------------------
# 3. MARKETS (all derived from the same score matrix)
# --------------------------------------------------------------------------
def asian_handicap(P, line):
    """Home side at `line` (e.g. -0.75). Returns (p_win, p_push, p_lose, fair_odds).
    Quarter lines are split into two half-stakes, as bookmakers settle them."""
    g = np.arange(P.shape[0])
    diff = g[:, None] - g[None, :]
    quarter = not np.isclose(abs(line * 4) % 2, 0)
    parts = [line - 0.25, line + 0.25] if quarter else [line]
    win = push = lose = 0.0
    for L in parts:
        r = diff + L
        win += P[r > 0.01].sum() / len(parts)
        push += P[np.abs(r) <= 0.01].sum() / len(parts)
        lose += P[r < -0.01].sum() / len(parts)
    fair = 1 + lose / win if win > 0 else np.inf
    return win, push, lose, fair


def markets(P, ah_lines=(-1.5, -1, -0.75, -0.5, -0.25, 0, 0.25, 0.5, 1)):
    g = np.arange(P.shape[0])
    diff, tot = g[:, None] - g[None, :], g[:, None] + g[None, :]
    out = {
        "1X2": {"home": P[diff > 0].sum(), "draw": P[diff == 0].sum(), "away": P[diff < 0].sum()},
        "OU_2.5": {"over": P[tot > 2].sum(), "under": P[tot <= 2].sum()},
        "BTTS": {"yes": P[1:, 1:].sum(), "no": 1 - P[1:, 1:].sum()},
        "AH_home": {L: asian_handicap(P, L) for L in ah_lines},
        "most_likely_score": np.unravel_index(P.argmax(), P.shape),
    }
    return out


def print_markets(home, away, m):
    print(f"\n{home} vs {away}")
    print("1X2      " + "  ".join(f"{k}: {v:.1%} (fair {1/v:.2f})" for k, v in m["1X2"].items()))
    print("O/U 2.5  " + "  ".join(f"{k}: {v:.1%} (fair {1/v:.2f})" for k, v in m["OU_2.5"].items()))
    print("BTTS     " + "  ".join(f"{k}: {v:.1%} (fair {1/v:.2f})" for k, v in m["BTTS"].items()))
    print("Most likely score: %d-%d" % m["most_likely_score"])
    print("\nAsian Handicap (home side)   win    push   lose   fair odds")
    for L, (w, p, l, f) in m["AH_home"].items():
        print(f"  {L:+.2f}                     {w:5.1%}  {p:5.1%}  {l:5.1%}   {f:.2f}")
    print("\nCompare 'fair' with the bookmaker's price: only bet when the offered odds are higher.")


# --------------------------------------------------------------------------
# 4. BACKTEST - walk forward, never train on the future
# --------------------------------------------------------------------------
def devig(odds):
    """Proportional margin removal. Rows are matches, columns are outcomes."""
    p = 1.0 / odds
    return p / p.sum(axis=1, keepdims=True)


def pick_cols(df, candidates):
    for cols in candidates:
        if all(c in df for c in cols) and df[list(cols)].notna().all(axis=1).mean() > 0.9:
            return list(cols)
    return None


def logloss(p, y):
    return -np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1)).mean()


def backtest(df, warmup=760, step=50, edge=0.03, xi=XI):
    odds_cols = pick_cols(df, [("PSCH", "PSCD", "PSCA"), ("AvgCH", "AvgCD", "AvgCA"),
                               ("B365CH", "B365CD", "B365CA")])
    ou_cols = pick_cols(df, [("PC>2.5", "PC<2.5"), ("AvgC>2.5", "AvgC<2.5")])
    print(f"{len(df)} matches | 1X2 odds: {odds_cols} | O/U odds: {ou_cols}")

    rows = []
    for start in range(warmup, len(df), step):
        train, test = df.iloc[:start], df.iloc[start:start + step]
        model = DixonColes(xi=xi).fit(train, as_of=test.Date.min())
        for _, r in test.iterrows():
            if r.HomeTeam not in model.idx or r.AwayTeam not in model.idx:
                continue  # newly promoted side, no history yet
            m = markets(model.score_matrix(r.HomeTeam, r.AwayTeam), ah_lines=())
            rec = {"p1": m["1X2"]["home"], "pX": m["1X2"]["draw"], "p2": m["1X2"]["away"],
                   "pOver": m["OU_2.5"]["over"], "pBTTS": m["BTTS"]["yes"],
                   "res": 0 if r.FTHG > r.FTAG else (1 if r.FTHG == r.FTAG else 2),
                   "over": int(r.FTHG + r.FTAG > 2), "btts": int(r.FTHG > 0 and r.FTAG > 0)}
            if odds_cols:
                rec.update(zip(["o1", "oX", "o2"], r[odds_cols].astype(float)))
            if ou_cols:
                rec.update(zip(["oOver", "oUnder"], r[ou_cols].astype(float)))
            rows.append(rec)
    R = pd.DataFrame(rows)
    y = R.res.to_numpy()
    model_p = R[["p1", "pX", "p2"]].to_numpy()

    print(f"\nTested on {len(R)} matches")
    print("\n--- 1X2 log loss (lower is better) ---")
    print(f"Model:  {logloss(model_p, y):.4f}")
    print(f"Naive (league base rates): {logloss(np.tile(np.bincount(y, minlength=3) / len(y), (len(y), 1)), y):.4f}")

    if odds_cols:
        mkt = R.dropna(subset=["o1", "oX", "o2"])
        yy = mkt.res.to_numpy()
        mp = devig(mkt[["o1", "oX", "o2"]].to_numpy())
        mdl = mkt[["p1", "pX", "p2"]].to_numpy()
        print(f"Market: {logloss(mp, yy):.4f}   <- the number to beat")
        print(f"50/50 blend: {logloss(0.5 * mp + 0.5 * mdl, yy):.4f}")

        # Flat-stake value bets at closing odds. Brutal but honest test.
        odds = mkt[["o1", "oX", "o2"]].to_numpy()
        stake = (mdl - mp) > edge
        profit = np.where(np.arange(3)[None, :] == yy[:, None], odds - 1, -1.0) * stake
        n_bets = stake.sum()
        if n_bets:
            print(f"\nValue bets (model prob > market prob + {edge:.0%}): {n_bets} bets, "
                  f"ROI at closing odds: {profit.sum() / n_bets:+.1%}")

    print("\n--- Over/Under 2.5 and BTTS ---")
    base = R.over.mean()
    print(f"O/U model log loss: {-np.mean(R.over * np.log(R.pOver) + (1 - R.over) * np.log(1 - R.pOver)):.4f} "
          f"(naive {-np.mean(R.over * np.log(base) + (1 - R.over) * np.log(1 - base)):.4f})")
    if ou_cols:
        ou = R.dropna(subset=["oOver", "oUnder"])
        pm = (1 / ou.oOver) / (1 / ou.oOver + 1 / ou.oUnder)
        print(f"O/U market log loss: {-np.mean(ou.over * np.log(pm) + (1 - ou.over) * np.log(1 - pm)):.4f}")
    b = R.btts.mean()
    print(f"BTTS model log loss: {-np.mean(R.btts * np.log(R.pBTTS) + (1 - R.btts) * np.log(1 - R.pBTTS)):.4f} "
          f"(naive {-np.mean(R.btts * np.log(b) + (1 - b) * np.log(1 - b)):.4f})")

    # Calibration: when the model says X%, how often does it happen?
    print("\n--- Calibration, home win ---")
    R["bin"] = pd.cut(R.p1, [0, .2, .3, .4, .5, .6, .7, 1])
    print(R.groupby("bin", observed=True).agg(n=("res", "size"), predicted=("p1", "mean"),
                                              actual=("res", lambda s: (s == 0).mean())).round(3))
    return R


# --------------------------------------------------------------------------
# 5. WEEKEND FIXTURES - model probabilities + EV against the odds you can actually get
# --------------------------------------------------------------------------
ODDS_TO_SELECTION = {
    "odds_home": "home", "odds_draw": "draw", "odds_away": "away",
    "odds_over25": "over2.5", "odds_under25": "under2.5",
    "odds_btts_yes": "btts_yes", "odds_btts_no": "btts_no",
}


def predict_fixtures(model, path, min_ev=0.03, out_path="predictions.csv"):
    """EV per unit stake = p * odds - 1. Positive only if your odds beat the model's fair price."""
    fx = pd.read_csv(path)
    fx.columns = [c.strip() for c in fx.columns]
    summary, bets = [], []
    for _, r in fx.iterrows():
        h, a = str(r["Home"]).strip(), str(r["Away"]).strip()
        bad = [t for t in (h, a) if t not in model.idx]
        if bad:
            print(f"skipping {h} vs {a}: unknown team {bad} (use football-data spelling)")
            continue
        P = model.score_matrix(h, a)
        m = markets(P, ah_lines=())
        probs = {"home": m["1X2"]["home"], "draw": m["1X2"]["draw"], "away": m["1X2"]["away"],
                 "over2.5": m["OU_2.5"]["over"], "under2.5": m["OU_2.5"]["under"],
                 "btts_yes": m["BTTS"]["yes"], "btts_no": m["BTTS"]["no"]}
        summary.append({"match": f"{h} v {a}", **{k: round(v, 3) for k, v in probs.items()},
                        "score": "%d-%d" % m["most_likely_score"]})
        for col, sel in ODDS_TO_SELECTION.items():
            o = pd.to_numeric(r.get(col), errors="coerce")
            if pd.notna(o) and o > 1:
                bets.append({"match": f"{h} v {a}", "bet": sel, "model_p": probs[sel],
                             "fair_odds": 1 / probs[sel], "offered": o, "ev": probs[sel] * o - 1})
        line, ah_o = pd.to_numeric(r.get("ah_line"), errors="coerce"), pd.to_numeric(r.get("ah_odds"), errors="coerce")
        if pd.notna(line) and pd.notna(ah_o) and ah_o > 1:
            w, _, l, fair = asian_handicap(P, line)
            bets.append({"match": f"{h} v {a}", "bet": f"AH home {line:+.2f}", "model_p": w,
                         "fair_odds": fair, "offered": ah_o, "ev": w * (ah_o - 1) - l})

    S = pd.DataFrame(summary)
    print("\nModel probabilities")
    print(S.to_string(index=False))
    S.to_csv(out_path, index=False)

    B = pd.DataFrame(bets)
    if B.empty:
        print("\nNo odds supplied, so no EV check. Add odds columns to the CSV.")
        return S, B
    B = B.sort_values("ev", ascending=False)
    value = B[B.ev >= min_ev]
    print(f"\nBets with EV >= {min_ev:.0%} (model fair odds below the price on offer)")
    if value.empty:
        print("None. Passing on everything is a valid result.")
    else:
        print(value.round(3).to_string(index=False))
    print("\nSanity check: model-vs-market gaps above ~8% usually mean a model blind spot "
          "(injury, lineup, motivation), not a gift. Check team news first.")
    return S, B


# --------------------------------------------------------------------------
# 6. CLI
# --------------------------------------------------------------------------
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["backtest", "predict", "fixtures"])
    ap.add_argument("--league", default="E0")
    ap.add_argument("--home")
    ap.add_argument("--away")
    ap.add_argument("--file", help="fixtures CSV for fixtures mode")
    ap.add_argument("--min-ev", type=float, default=0.03)
    ap.add_argument("--xi", type=float, default=XI)
    ap.add_argument("--warmup", type=int, default=760, help="matches used before testing starts")
    ap.add_argument("--step", type=int, default=50, help="refit every N matches")
    a = ap.parse_args()

    data = load_league(a.league)
    if a.mode == "backtest":
        backtest(data, warmup=a.warmup, step=a.step, xi=a.xi)
    elif a.mode == "fixtures":
        if not a.file:
            raise SystemExit("fixtures mode needs --file fixtures.csv")
        predict_fixtures(DixonColes(xi=a.xi).fit(data), a.file, min_ev=a.min_ev)
    else:
        model = DixonColes(xi=a.xi).fit(data)
        for t in (a.home, a.away):
            if t not in model.idx:
                raise SystemExit(f"Unknown team {t!r}. Valid names:\n{', '.join(model.teams)}")
        print_markets(a.home, a.away, markets(model.score_matrix(a.home, a.away)))
