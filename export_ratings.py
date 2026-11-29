"""Fit every league and write ratings.json for the website (run daily by GitHub Actions).
Remove leagues you don't want from LEAGUES. Codes are football-data.co.uk division codes."""
import datetime as dt
import json
import sys

import pandas as pd

from soccer_model import DixonColes, load_league

LEAGUES = {"E0": "Premier League", "E1": "Championship", "SP1": "La Liga", "D1": "Bundesliga",
           "I1": "Serie A", "F1": "Ligue 1", "N1": "Eredivisie", "P1": "Primeira Liga",
           "B1": "Belgian Pro League", "SC0": "Scottish Premiership", "T1": "Super Lig",
           "G1": "Greek Super League"}


def season_codes(n=6):
    t = dt.date.today()
    start = t.year if t.month >= 7 else t.year - 1
    return [f"{y % 100:02d}{(y + 1) % 100:02d}" for y in range(start - n + 1, start + 1)]


def main():
    seasons, out = season_codes(), {}
    for code, name in LEAGUES.items():
        try:
            df = load_league(code, seasons)
            m = DixonColes().fit(df)
            recent = df[df.Date >= df.Date.max() - pd.Timedelta(days=120)]
            teams = sorted((set(recent.HomeTeam) | set(recent.AwayTeam)) & set(m.idx))
            out[code] = {"name": name, "c": round(float(m.c), 4), "home": round(float(m.home), 4),
                         "rho": round(float(m.rho), 4),
                         "teams": {t: {"att": round(float(m.att[m.idx[t]]), 4),
                                       "dfn": round(float(m.dfn[m.idx[t]]), 4)} for t in teams}}
            print(f"{code}: {len(teams)} teams")
        except Exception as e:
            print(f"{code} failed: {e}")
    if not out:
        sys.exit("No league fitted; keeping the old ratings.json")

    fixtures = []  # best effort: upcoming matches from football-data's fixtures file
    try:
        fx = pd.read_csv("https://www.football-data.co.uk/fixtures.csv", encoding="latin-1")
        fx = fx.dropna(subset=["HomeTeam", "AwayTeam"])
        fx["d"] = pd.to_datetime(fx["Date"], dayfirst=True, format="mixed")
        for _, r in fx.sort_values("d").iterrows():
            L = out.get(r["Div"])
            if L and r["HomeTeam"] in L["teams"] and r["AwayTeam"] in L["teams"]:
                t = r.get("Time")
                fixtures.append({"league": r["Div"], "date": r["d"].strftime("%Y-%m-%d"),
                                 "time": t if isinstance(t, str) else "",
                                 "home": r["HomeTeam"], "away": r["AwayTeam"]})
    except Exception as e:
        print(f"fixtures skipped: {e}")

    meta = {"generated": dt.datetime.now(dt.timezone.utc).isoformat(timespec="minutes"), "demo": False}
    with open("ratings.json", "w") as f:
        json.dump({"meta": meta, "leagues": out, "fixtures": fixtures}, f, separators=(",", ":"))


if __name__ == "__main__":
    main()
