"""Odds math, expected value, Kelly staking, and turning projections into bet options."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from . import config as C


def decimal(american: float) -> float:
    return 1 + american / 100 if american > 0 else 1 + 100 / abs(american)


def implied(american: float) -> float:
    return 1 / decimal(american)


def fair_american(p: float) -> float:
    if p <= 0 or p >= 1:
        return math.nan
    return -100 * p / (1 - p) if p >= 0.5 else 100 * (1 - p) / p


def ev(probs: tuple[float, float, float], american: float) -> float:
    """Expected profit per $1 staked. probs = (win, push, lose)."""
    w, _, l = probs
    return w * (decimal(american) - 1) - l


def is_bet(market: str, e: float) -> bool:
    """Clears the bet bar: at least MIN_EV, and for props/moneylines no more than MAX_BET_EDGE (Nov 3, 2026)."""
    if e is None or e != e or e < C.MIN_EV:
        return False
    if market in getattr(C, "LEAN_ONLY_MARKETS", ()):
        return False
    return not (market in C.MAX_EDGE_MARKETS and e > C.MAX_BET_EDGE)


def kelly_stake(probs, american, bankroll=C.BANKROLL) -> float:
    w, _, l = probs
    b = decimal(american) - 1
    f = max(0.0, (b * w - l) / b)
    return bankroll * min(f * C.KELLY_FRACTION, C.MAX_STAKE_PCT)


def suggested_units(american, stat=None) -> float:
    """Suggested size in units: 1u, or less at long plus-money prices so a win pays about UNIT_LONGSHOT_WIN units.
    Anytime-TD bets are half that (config.UNIT_TD_FACTOR, Nov 24, 2026)."""
    f = getattr(C, "UNIT_TD_FACTOR", 1.0) if str(stat) == "anytime_td" else 1.0
    try:
        a = float(american)
    except (TypeError, ValueError):
        return round(1.0 * f, 2)
    if a != a or a <= C.UNIT_LONGSHOT_ODDS:
        return round(1.0 * f, 2)
    u = C.UNIT_LONGSHOT_WIN * f / (decimal(a) - 1)
    return max(0.1, round(u, 1)) if f == 1.0 else max(0.05, round(u * 20) / 20)   # TDs in 0.05u steps


def fmt_line(x: float) -> str:
    return "PK" if x == 0 else f"{x:+.1f}"


def game_options(g: pd.Series, sm) -> list[dict]:
    """All six sides for one game (spread, total, moneyline), with model probability and EV."""
    opts = []
    if pd.notna(g.spread_line):
        sp = sm.spread_probs(g.proj_margin, g.spread_line)
        opts += [
            dict(market="spread", side="home", pick=f"{g.home_team} {fmt_line(-g.spread_line)}",
                 probs=sp["home"], odds=g.home_spread_odds),
            dict(market="spread", side="away", pick=f"{g.away_team} {fmt_line(g.spread_line)}",
                 probs=sp["away"], odds=g.away_spread_odds),
        ]
    if pd.notna(g.total_line):
        tp = sm.total_probs(g.proj_total, g.total_line)
        opts += [
            dict(market="total", side="over", pick=f"Over {g.total_line}", probs=tp["over"], odds=g.over_odds),
            dict(market="total", side="under", pick=f"Under {g.total_line}", probs=tp["under"], odds=g.under_odds),
        ]
    if pd.notna(g.home_moneyline) and pd.notna(g.away_moneyline):
        mp = sm.ml_probs(g.proj_margin)
        opts += [
            dict(market="moneyline", side="home", pick=f"{g.home_team} ML {int(g.home_moneyline):+d}",
                 probs=mp["home"], odds=g.home_moneyline),
            dict(market="moneyline", side="away", pick=f"{g.away_team} ML {int(g.away_moneyline):+d}",
                 probs=mp["away"], odds=g.away_moneyline),
        ]
    for o in opts:
        o["win_prob"] = o["probs"][0]
        o["ev"] = ev(o["probs"], o["odds"])
        o["stake"] = kelly_stake(o["probs"], o["odds"])
        o["bet"] = is_bet(o["market"], o["ev"])
    return opts


def grade(opt: dict, g: pd.Series) -> float | None:
    """Profit per $1 for a settled game, None if not played."""
    if pd.isna(g.result):
        return None
    m, s = opt["market"], opt["side"]
    if m == "spread":
        diff = g.result - g.spread_line if s == "home" else g.spread_line - g.result
    elif m == "total":
        diff = g.total - g.total_line if s == "over" else g.total_line - g.total
    else:
        diff = g.result if s == "home" else -g.result
    if diff == 0:
        return 0.0
    return decimal(opt["odds"]) - 1 if diff > 0 else -1.0


def shop(g: pd.Series, opts: list[dict], sm, alt: dict, name: str = "FanDuel") -> list[dict]:
    """Re-price each game bet at a second book (FanDuel) and keep whichever book's line and price is worth more.
    DraftKings' line still drives the model; this only changes where a bet is placed."""
    key = f"{g.away_team} @ {g.home_team}"
    for o in opts:
        o.setdefault("book", "DraftKings")
        o.setdefault("dk_ev", o["ev"])          # the edge at DraftKings' own line and price
        a = alt.get((key, o["market"], o["side"]))
        if not a or pd.isna(a[1]):
            continue
        line, odds = a
        m, s = o["market"], o["side"]
        if m == "spread":
            if pd.isna(line):
                continue
            sl = -float(line) if s == "home" else float(line)          # nflverse convention: + = home favored
            probs = sm.spread_probs(g.proj_margin, sl)[s]
            pick = f"{g.home_team} {fmt_line(float(line))}" if s == "home" else f"{g.away_team} {fmt_line(float(line))}"
        elif m == "total":
            if pd.isna(line):
                continue
            sl = float(line)
            probs = sm.total_probs(g.proj_total, sl)[s]
            pick = f"{'Over' if s == 'over' else 'Under'} {sl:g}"
        else:
            sl = None
            probs = sm.ml_probs(g.proj_margin)[s]
            pick = f"{g.home_team if s == 'home' else g.away_team} ML {int(odds):+d}"
        e = ev(probs, float(odds))
        if e > o["ev"] + 1e-9:
            o.update(probs=probs, odds=float(odds), win_prob=probs[0], ev=e, stake=kelly_stake(probs, float(odds)),
                     pick=f"{pick} ({name})", book=name, line=sl, bet=is_bet(m, e))
    for o in opts:   # moneyline favorites: leans only (config.ML_FAVORITES_LEAN_ONLY, Nov 3, 2026), except the early-week
        # trial (config.ML_FAV_EARLY_TRIAL, Nov 17, 2026): 2+ days before kickoff they can be bets
        if o["market"] == "moneyline" and o.get("bet") and float(o["odds"]) < 0 and getattr(C, "ML_FAVORITES_LEAN_ONLY", False):
            if getattr(C, "ML_FAV_EARLY_TRIAL", False) and _hours_to_kickoff(g) >= C.ML_FAV_EARLY_HOURS:
                o["fav_trial"] = True
                continue
            o["bet"] = False
            o["held"] = "moneyline favorite: leans only (bets only 2+ days before kickoff)"
    for o in opts:   # longshot moneylines need the edge at DraftKings too (config.LONGSHOT_ML_ODDS, Nov 3, 2026)
        if (o["market"] == "moneyline" and o.get("bet") and float(o["odds"]) >= C.LONGSHOT_ML_ODDS
                and o.get("dk_ev", o["ev"]) < C.MIN_EV):
            o["bet"] = False
            o["held"] = "longshot ML: no edge at DraftKings' price"
    for o in opts:   # +300 moneylines: leans only (config.LONGSHOT_ML_LEAN_ONLY, Dec 2, 2026)
        if (o["market"] == "moneyline" and o.get("bet") and float(o["odds"]) >= C.LONGSHOT_ML_ODDS
                and getattr(C, "LONGSHOT_ML_LEAN_ONLY", False)):
            o["bet"] = False
            o["held"] = f"moneylines at +{C.LONGSHOT_ML_ODDS} or longer are leans only (2-22 this season)"
    for o in opts:   # price-only longshot moneylines are leans (config.LONGSHOT_ML_PRICE_ONLY_LEAN, Nov 4, 2026)
        if (o["market"] == "moneyline" and o.get("bet") and float(o["odds"]) >= C.LONGSHOT_ML_ODDS
                and getattr(C, "LONGSHOT_ML_PRICE_ONLY_LEAN", False)
                and pd.notna(getattr(g, "proj_margin", np.nan)) and pd.notna(getattr(g, "spread_line", np.nan))):
            gap = (g.proj_margin - g.spread_line) * (1 if o["side"] == "home" else -1)
            if gap < C.LONGSHOT_ML_MIN_GAP:
                o["bet"] = False
                o["held"] = "longshot ML: price only (the model agrees with the spread)"
    return opts


def pinnacle_check(g: pd.Series, opts: list[dict], dk: dict, pin: dict) -> list[dict]:
    """Spread and moneyline bets need Pinnacle (the sharpest book) not to lean the other way (Nov 3, 2026).
    Pinnacle disagrees on a spread when it gives our side more points than DraftKings; on a moneyline when its
    no-vig chance for our side is lower than DraftKings'. Such bets become leans. Same line = no opinion.
    Tested on 2025-26 closing lines (walk-forward model, DraftKings prices): moneyline bets Pinnacle agreed with
    +5.6% (30) / +76% (14) vs disagreed -50% (11) / +0.6% (8); spread bets Pinnacle disagreed with -34% (15) /
    -43% (7). Props showed no such pattern (disagreed did slightly better), so props are not filtered."""
    key = f"{g.away_team} @ {g.home_team}"

    def nv(a, b):
        ia, ib = 1 / decimal(a), 1 / decimal(b)
        return ia / (ia + ib)
    for o in opts:
        m, s = o["market"], o["side"]
        verdict = None
        if m == "spread":
            d, p = dk.get((key, "spread", s)), pin.get((key, "spread", s))
            if d and p and pd.notna(d[0]) and pd.notna(p[0]):
                verdict = "agrees" if float(p[0]) < float(d[0]) else ("disagrees" if float(p[0]) > float(d[0]) else "same")
        elif m == "moneyline":
            other = "away" if s == "home" else "home"
            dh, do, ph, po = dk.get((key, m, s)), dk.get((key, m, other)), pin.get((key, m, s)), pin.get((key, m, other))
            if dh and do and ph and po:
                verdict = "agrees" if nv(ph[1], po[1]) > nv(dh[1], do[1]) else "disagrees"
        if verdict:
            o["pinnacle"] = verdict
            if verdict == "disagrees" and not (m == "spread" and _hours_to_kickoff(g) > PIN_SPREAD_HOURS):
                o["bet"] = False
    # favorite-ML trial: no doubling up. If we already bet that team's spread, the moneyline stays a lean.
    spread_bets = {o["side"] for o in opts if o["market"] == "spread" and o.get("bet")}
    for o in opts:
        if o.get("fav_trial") and o.get("bet") and o["side"] in spread_bets:
            o["bet"] = False
            o["held"] = "moneyline favorite: already a spread bet on this team"
    return opts


# Early-week spreads: Pinnacle disagreeing is not a reason to pass (Nov 17, 2026). Model vs DraftKings' Wednesday
# 10 AM lines (historical pull, 2024 / 2025 / 2026 wk1-10), spread bets at 3-15% edge where Pinnacle's early line
# gave our side more points: +2.6u (9) / +4.4u (15) / +2.0u (2), and without QB-change games +2.6u (7) / +1.6u (12)
# / +1.0u (1), i.e. better in every season. The Nov 3 closing-line test (-34% / -43% on 15 / 7) still applies near
# kickoff, so the filter stays on within PIN_SPREAD_HOURS of the game. Moneylines keep the filter at all times:
# without QB-change games, early dog MLs Pinnacle disagreed with lost in all three seasons (-1.2u / -0.8u / -1.2u).
PIN_SPREAD_HOURS = 24


def _hours_to_kickoff(g: pd.Series) -> float:
    from datetime import datetime
    from zoneinfo import ZoneInfo
    try:
        ko = datetime.strptime(f"{g.gameday} {g.gametime}", "%Y-%m-%d %H:%M").replace(tzinfo=ZoneInfo("America/New_York"))
    except (TypeError, ValueError, AttributeError):
        return 0.0
    return (ko - datetime.now(ZoneInfo("America/New_York"))).total_seconds() / 3600
