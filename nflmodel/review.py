"""Weekly review: how last week's numbers did against real DraftKings lines and results.

  python run.py weekly-review --season 2026 --week 7

Uses the last DraftKings price before each kickoff (prop_books_history.csv), the week's player stats and the
bets log. Writes review_<season>_wk<week>.md (readable summary) and appends one row per check to reviews.csv,
so patterns can be tracked across weeks before anything is changed. It does not change the model: fixes are
tested on the multi-season backtest and kept only if they do better there.

Checks
  1. Props, by stat: how often Overs hit vs DraftKings lines, how often our pricing picked the Over,
     log loss of our blended chance vs DraftKings' no-vig chance (lower = sharper), and leans' return.
  2. Anytime TDs: log loss of the model alone, the market alone, and the live model/market blend (props.TD_MODEL_WEIGHT: 0.2 since Nov 10, 2026).
  3. Bets and leans: record, units and average CLV by market and stat.
  4. DraftKings vs Pinnacle on game lines (once Pinnacle is in game_lines_history.csv): moneyline log loss and the
     record of the side Pinnacle preferred at DraftKings' spread. Tracked weekly; used only once it's proven.
  5. Flags: a stat whose picks lean one way 70%+ of the time, or where our chance is worse than the
     market's by 0.01+ log loss on 40+ lines, is listed as something to investigate.
"""
from __future__ import annotations

from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from . import player_proj as PP
from . import props as P
from .betting import decimal, ev

CT = ZoneInfo("America/Chicago")
STAT_COL = {"pass_yds": "passing_yards", "rush_yds": "rushing_yards", "rec_yds": "receiving_yards",
            "receptions": "receptions", "pass_tds": "passing_tds"}


def _ll(p, y) -> float:
    p = np.clip(np.asarray(p, float), 0.02, 0.98)
    y = np.asarray(y, float)
    return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())


def _pregame_lines(history: str, games: pd.DataFrame, season: int, week: int, book: str | None = "draftkings") -> pd.DataFrame:
    h = pd.read_csv(history)
    h = (h[h.book == book] if book else h).copy()
    h["t"] = pd.to_datetime(h.fetched_at)
    h["ko"] = pd.to_datetime(h.kickoff, utc=True, errors="coerce").dt.tz_convert("America/Chicago").dt.tz_localize(None)
    h = h[h.t < h.ko]
    wk = games[(games.season == season) & (games.week == week)]
    keys = set(wk.away_team + " @ " + wk.home_team)
    h = h[h.game.isin(keys)]
    return h.sort_values("t").groupby(["game", "player", "stat"] + ([] if book else ["book"])).tail(1)


def _sharp(season: int, week: int, games: pd.DataFrame, path="game_lines_history.csv") -> dict | None:
    """DraftKings vs Pinnacle (sharp reference, archived since Oct 28, 2026) at the last pre-kickoff pull with both:
    moneyline log loss against results, and how the side Pinnacle preferred at DraftKings' spread did."""
    if not Path(path).exists():
        return None
    h = pd.read_csv(path)
    if "pinnacle" not in set(h.book):
        return None
    h["t"] = pd.to_datetime(h.fetched_at)
    h["ko"] = pd.to_datetime(h.kickoff, format="%a %b %d, %I:%M %p CT", errors="coerce")
    wk = games[(games.season == season) & (games.week == week) & games.result.notna()]
    res = dict(zip(wk.away_team + " @ " + wk.home_team, wk.result))
    rows = []
    for game, g in h[h.game.isin(res) & h.book.isin(["draftkings", "pinnacle"])].groupby("game"):
        both = g.groupby("t").book.nunique()
        both = both[both == 2].index
        if not len(both):
            continue
        last = g[g.t == max(both)]
        def nv(book):
            m = last[(last.book == book) & (last.market == "moneyline")].set_index("side").odds
            if {"home", "away"} - set(m.index):
                return np.nan
            ih, ia = 1 / decimal(m["home"]), 1 / decimal(m["away"])
            return ih / (ih + ia)
        sp = {b: last[(last.book == b) & (last.market == "spread") & (last.side == "home")].line for b in ("draftkings", "pinnacle")}
        r = res[game]
        rows.append(dict(game=game, y=float(r > 0) if r != 0 else np.nan, dk=nv("draftkings"), pin=nv("pinnacle"),
                         dk_sp=float(sp["draftkings"].iloc[0]) if len(sp["draftkings"]) else np.nan,
                         pin_sp=float(sp["pinnacle"].iloc[0]) if len(sp["pinnacle"]) else np.nan, result=r))
    if not rows:
        return None
    d = pd.DataFrame(rows)
    m = d.dropna(subset=["y", "dk", "pin"])
    out = dict(games=len(d), ll_dk=round(_ll(m.dk, m.y), 4) if len(m) else np.nan,
               ll_pin=round(_ll(m.pin, m.y), 4) if len(m) else np.nan)
    s = d.dropna(subset=["dk_sp", "pin_sp"])
    s = s[s.dk_sp != s.pin_sp]   # spreads stored as the home team's line (negative = home favored)
    if len(s):
        # Pinnacle gives the home team fewer points than DraftKings -> Pinnacle likes home at DraftKings' number
        home_side = s.pin_sp < s.dk_sp
        cover = np.where(home_side, s.result + s.dk_sp > 0, s.result + s.dk_sp < 0)
        push = (s.result + s.dk_sp) == 0
        out.update(spread_disagree=int(len(s)), pin_side_wins=int((cover & ~push).sum()), pushes=int(push.sum()))
    return out


def _sharp_props(lines_all: pd.DataFrame, stats_by_name: dict) -> dict | None:
    """DraftKings vs Pinnacle on props at the same line (last pre-kickoff pull): no-vig log loss against results."""
    if lines_all is None or lines_all.empty or "pinnacle" not in set(lines_all.book):
        return None
    dk = lines_all[lines_all.book == "draftkings"]
    pn = lines_all[lines_all.book == "pinnacle"]
    m = dk.merge(pn, on=["game", "player", "stat"], suffixes=("_dk", "_pn"))
    rows = []
    for r in m.itertuples():
        s = stats_by_name.get(r.player)
        if s is None:
            continue
        if r.stat == "anytime_td":
            if pd.isna(r.over_odds_dk) or pd.isna(r.over_odds_pn):
                continue
            y = int(float(np.nan_to_num(s.get("rushing_tds", 0))) + float(np.nan_to_num(s.get("receiving_tds", 0))) > 0)
            pdk = (1 / decimal(r.over_odds_dk)) * P.TD_BOOK_MARGIN
            ppn = (1 / decimal(r.over_odds_pn)) * (P.TD_BOOK_MARGIN if pd.isna(r.under_odds_pn) else 1.0)
            if pd.notna(r.under_odds_pn):
                ppn = P._no_vig_over(r.over_odds_pn, r.under_odds_pn)
        else:
            if r.stat not in STAT_COL or r.line_dk != r.line_pn or pd.isna(r.under_odds_dk) or pd.isna(r.under_odds_pn):
                continue
            act = float(np.nan_to_num(s[STAT_COL[r.stat]]))
            if act == r.line_dk:
                continue
            y = int(act > r.line_dk)
            pdk, ppn = P._no_vig_over(r.over_odds_dk, r.under_odds_dk), P._no_vig_over(r.over_odds_pn, r.under_odds_pn)
        rows.append(dict(y=y, dk=pdk, pn=ppn))
    if not rows:
        return None
    d = pd.DataFrame(rows).dropna()
    return dict(props=len(d), ll_dk=round(_ll(d.dk, d.y), 4), ll_pin=round(_ll(d.pn, d.y), 4))


def run(season: int, week: int, games: pd.DataFrame, props_csv: str, history="prop_books_history.csv",
        bets_log="bets_log.csv", out_dir=".") -> dict:
    lines = _pregame_lines(history, games, season, week)
    stats = PP._load("stats", season, True)
    stats = stats[stats.week == week]
    proj = pd.read_csv(props_csv)[["player", "stat", "model_prob"]].rename(columns={"model_prob": "model"})
    by_name = {n: g.iloc[0] for n, g in stats.groupby("player_display_name")}
    out = {"season": season, "week": week, "props": [], "td": None, "log": [], "flags": []}

    # 1. yardage / count props
    rows = []
    for r in lines[lines.stat.isin(STAT_COL)].merge(proj, on=["player", "stat"], how="inner").itertuples():
        s = by_name.get(r.player)
        if s is None or pd.isna(r.line) or pd.isna(r.over_odds) or pd.isna(r.under_odds) or pd.isna(r.model):
            continue
        act = float(np.nan_to_num(s[STAT_COL[r.stat]]))
        if act == r.line:
            continue
        nv = P._no_vig_over(r.over_odds, r.under_odds)
        mm = P._market_mean(r.stat, r.line, nv)
        w = P._trust(P.model_weight(r.stat), r.model, mm)
        d = P._dist(r.stat, w * r.model + (1 - w) * mm, r.line)
        o = P._probs(d, r.line)
        eo, eu = ev(o, r.over_odds), ev((o[2], o[1], o[0]), r.under_odds)
        side, e = ("Over", eo) if eo >= eu else ("Under", eu)
        y = int(act > r.line)
        odds = r.over_odds if side == "Over" else r.under_odds
        pnl = (decimal(odds) - 1) if (y == 1) == (side == "Over") else -1.0
        rows.append(dict(stat=r.stat, y=y, p=o[0] / max(1e-9, 1 - o[1]), nv=nv, side=side, e=e, pnl=pnl))
    d = pd.DataFrame(rows)
    for st, g in d.groupby("stat") if len(d) else []:
        lean = g[g.e > 0]
        rec = dict(stat=st, lines=len(g), over_hit=round(g.y.mean(), 3), picked_over=round((g.side == "Over").mean(), 3),
                   ll_ours=round(_ll(g.p, g.y), 4), ll_market=round(_ll(g.nv, g.y), 4),
                   leans=len(lean), lean_roi=round(float(lean.pnl.mean()), 3) if len(lean) else np.nan)
        out["props"].append(rec)
        if len(g) >= 20 and abs(rec["picked_over"] - 0.5) >= 0.2:
            out["flags"].append(f"{st}: picks went {rec['picked_over']:.0%} Over on {len(g)} lines (Overs hit {rec['over_hit']:.0%})")
        if len(g) >= 40 and rec["ll_ours"] - rec["ll_market"] >= 0.01:
            out["flags"].append(f"{st}: our chance was less accurate than DraftKings' (log loss {rec['ll_ours']} vs {rec['ll_market']})")

    # 2. anytime TDs
    p = pd.read_csv(props_csv)
    t = lines[lines.stat == "anytime_td"].merge(p[p.stat == "anytime_td"][["player", "model_prob", "adj_projection"]],
                                               on="player", how="inner")
    tr = []
    for r in t.itertuples():
        s = by_name.get(r.player)
        if s is None or pd.isna(r.over_odds):
            continue
        y = int(float(np.nan_to_num(s.get("rushing_tds", 0))) + float(np.nan_to_num(s.get("receiving_tds", 0))) > 0)
        mk = (1 / decimal(r.over_odds)) * P.TD_BOOK_MARGIN
        tr.append(dict(y=y, model=r.model_prob, market=mk, blend=r.adj_projection, odds=r.over_odds,
                       raw=1 / decimal(r.over_odds)))
    if tr:
        tt = pd.DataFrame(tr).dropna()
        out["td"] = dict(lines=len(tt), scored=round(tt.y.mean(), 3), ll_model=round(_ll(tt.model, tt.y), 4),
                         ll_market=round(_ll(tt.market, tt.y), 4), ll_blend=round(_ll(tt.blend, tt.y), 4))
        # longshot check: sportsbooks usually take a bigger cut on long odds, so the flat 0.92 margin may make
        # longshot TD "edges" look bigger than they are. Track scored vs implied by price band across weeks.
        tt["band"] = pd.cut(tt.odds, [-10000, 100, 300, 600, 1000, 100000],
                            labels=["fav to +100", "+101 to +300", "+301 to +600", "+601 to +1000", "+1001 and up"])
        # TD_MODEL_MUST_CLEAR watch (Nov 10, 2026): TDs the blend would bet (3%+ at the price) but our model alone
        # is below the break-even, so they are leans. If these keep scoring at or above the price over 60+ lines,
        # the rule is costing money: retest it.
        tt["edge"] = tt.blend / tt.raw - 1
        po = tt[(tt.edge >= 0.03) & (tt.model < tt.raw)]
        ok = tt[(tt.edge >= 0.03) & (tt.model >= tt.raw)]
        dec = lambda g: (1 / g.raw - 1)
        out["td_model_clear"] = [dict(group=nm, lines=len(g), scored=int(g.y.sum()), implied=round(g.raw.mean(), 3),
                                      units=round(float(np.where(g.y == 1, dec(g), -1.0).sum()), 2))
                                 for nm, g in (("model alone below break-even (leans)", po),
                                               ("model alone above break-even (bets)", ok)) if len(g)]
        out["td_bands"] = [dict(band=str(b), lines=len(g), scored=int(g.y.sum()), dk_implied=round(g.raw.mean(), 3),
                                market_x092=round(g.market.mean(), 3), model=round(g.model.mean(), 3),
                                blend=round(g.blend.mean(), 3)) for b, g in tt.groupby("band", observed=True)]

    # 3. bets and leans
    if Path(bets_log).exists():
        l = pd.read_csv(bets_log)
        l = l[(l.season == season) & (l.week == week) & l.result.isin(["win", "loss", "push"])]
        l = l.assign(kind=np.where(l.market == "prop", "prop: " + l.stat.astype(str), l.market))
        for (tier, kind), g in l.groupby(["tier", "kind"]):
            out["log"].append(dict(tier=tier, kind=kind, n=len(g), wins=int((g.result == "win").sum()),
                                   losses=int((g.result == "loss").sum()), units=round(float(g.pnl.astype(float).sum()), 2),
                                   clv=round(float(g.clv.mean()) * 100, 2) if g.clv.notna().any() else np.nan,
                                   clv_median=round(float(g.clv.median()) * 100, 2) if g.clv.notna().any() else np.nan,
                                   beat_close=round(float((g.clv.dropna() > 0).mean()), 2) if g.clv.notna().any() else np.nan))
        # scoreboard (Nov 24, 2026): share of bets beating the close, the honest read of the edge; go-live bar > 50%
        L_ = pd.read_csv(bets_log)
        L_ = L_[(L_.season == season) & (L_.tier.fillna("bet") == "bet") & L_.clv.notna()]
        if len(L_):
            wk_ = L_[L_.week == week]
            out["scoreboard"] = dict(week_bets=len(wk_), week_beat=round(float((wk_.clv > 0).mean()), 2) if len(wk_) else np.nan,
                                     season_bets=len(L_), season_beat=round(float((L_.clv > 0).mean()), 2),
                                     season_median=round(float(L_.clv.median()) * 100, 2),
                                     season_avg=round(float(L_.clv.mean()) * 100, 2))
        _sizing(pd.read_csv(bets_log), season, week, out)
        _recrush(pd.read_csv(bets_log), season, week, out)
        _receptions_check(pd.read_csv(bets_log), season, out)
        _longshot_ml(pd.read_csv(bets_log), season, out)
        try:
            _market_move(pd.read_csv(bets_log), season, out)
        except Exception as e:
            print(f"  market-move check skipped ({e})")
    try:
        sp = _sharp_props(_pregame_lines(history, games, season, week, book=None), by_name)
        if sp:
            out["sharp_props"] = sp
    except Exception as e:
        print(f"  Pinnacle props check skipped ({e})")
    try:
        out["sharp"] = _sharp(season, week, games)
    except Exception as e:
        print(f"  sharp-book check skipped ({e})")
    _write(out, out_dir)
    return out


def _sizing(log: pd.DataFrame, season: int, week: int, out: dict) -> None:
    """Suggested bet size (on since Oct 28, 2026): flat 1u vs suggested units on graded bets and leans, this week and
    season to date, plus results by edge size (does a bigger edge win more? if so, size could grow with the edge)."""
    from .betting import suggested_units
    l = log[(log.season == season) & (log.week <= week) & log.result.isin(["win", "loss", "push"])].copy()
    if l.empty:
        return
    l["tier"] = l.tier.fillna("bet")
    l["u"] = [suggested_units(o, st) for o, st in zip(l.odds, l.stat)]
    l["pnl"] = l.pnl.astype(float)
    l["edge"] = pd.cut(l.ev, [0, 0.03, 0.05, 0.08, 10], labels=["0-3%", "3-5%", "5-8%", "8%+"])
    out["sizing"] = []
    for span, d in (("this week", l[l.week == week]), ("season", l)):
        for tier, g in d.groupby("tier"):
            out["sizing"].append(dict(span=span, tier=tier, group="all", n=len(g), flat_u=round(g.pnl.sum(), 2),
                                      sized_risked=round(g.u.sum(), 1), sized_u=round((g.u * g.pnl).sum(), 2),
                                      roi=round(g.pnl.mean(), 3)))
    for e, g in l.groupby("edge", observed=True):
        out["sizing"].append(dict(span="season", tier="bets+leans", group=f"edge {e}", n=len(g), flat_u=round(g.pnl.sum(), 2),
                                  sized_risked=round(g.u.sum(), 1), sized_u=round((g.u * g.pnl).sum(), 2), roi=round(g.pnl.mean(), 3)))
    allr = l
    if len(allr) >= 60 and allr.pnl.sum() - (allr.u * allr.pnl).sum() > 5:
        out["flags"].append(f"sizing: flat 1u is ahead of suggested size by {allr.pnl.sum() - (allr.u * allr.pnl).sum():.1f}u "
                            f"season to date on {len(allr)} graded bets and leans (longshot wins are what sizing gives up)")
    lo, hi = l[l.edge == "3-5%"], l[l.edge == "8%+"]
    if len(lo) >= 40 and len(hi) >= 40 and hi.pnl.mean() - lo.pnl.mean() >= 0.10:
        out["flags"].append(f"sizing: 8%+ edges ROI {hi.pnl.mean():+.1%} vs 3-5% {lo.pnl.mean():+.1%} ({len(hi)} / {len(lo)}): "
                            "retest sizing up with the edge")


def _recrush(log: pd.DataFrame, season: int, week: int, out: dict) -> None:
    """Receiving/rushing-yards prop bets since the 40% model weight (Nov 3, 2026): record, units and CLV by edge band.
    Decision rule: by Week 10, if these bets' average CLV is below zero on 60+ bets, cap them at a 5% edge or go back
    to 25% (props.PROP_MODEL_WEIGHT_BY_STAT); if 5%+ edges trail 3-5% edges, cap at 5%."""
    l = log[(log.season == season) & (log.week >= 9) & (log.week <= week) & (log.market == "prop")
            & log.stat.isin(["rec_yds", "rush_yds"]) & (log.tier.fillna("bet") == "bet")].copy()
    if l.empty:
        return
    l["band"] = pd.cut(l.ev, [0, 0.05, 0.08, 10], labels=["3-5%", "5-8%", "8%+"])
    g = l[l.result.isin(["win", "loss", "push"])]
    out["recrush"] = []
    for b, x in l.groupby("band", observed=True):
        gx = g[g.band == b]
        out["recrush"].append(dict(band=str(b), bets=len(x), graded=len(gx), wins=int((gx.result == "win").sum()),
                                   units=round(float(gx.pnl.astype(float).sum()), 2),
                                   clv=round(float(x.clv.mean()) * 100, 2) if x.clv.notna().any() else np.nan))
    c = l.clv.dropna()
    if len(c) >= 60 and c.mean() < 0:
        out["flags"].append(f"rec/rush yds bets (40% model weight): average CLV {c.mean():+.2%} on {len(c)} bets: "
                            "cap at 5% edge or return to 25% weight")


def _receptions_check(log: pd.DataFrame, season: int, out: dict) -> None:
    """Receptions bets lost to the close in Weeks 7-8 (avg CLV -4.5%, beat the close 2 of 23) while closing-line
    tests were mixed (2025 -12% ROI on 50, 2026 +15% on 34). Rule (Nov 3, 2026): at 50+ receptions bets with a
    closing price this season, if average CLV is below zero, make receptions leans only (props.LEAN_ONLY_STATS)."""
    b = log[(log.season == season) & (log.stat == "receptions") & (log.tier.fillna("bet") == "bet") & log.clv.notna()]
    from . import props as P
    if len(b) >= 50 and b.clv.mean() < 0 and "receptions" not in P.LEAN_ONLY_STATS:
        out["flags"].append(f"receptions bets: average CLV {b.clv.mean():+.2%} on {len(b)} bets (beat the close "
                            f"{(b.clv > 0).mean():.0%}): make receptions leans only")


def _longshot_ml(log: pd.DataFrame, season: int, out: dict) -> None:
    """Moneylines at +300 or longer (Alex asked Nov 3 to keep reviewing them): bets and leans, season to date."""
    odds = pd.to_numeric(log.odds, errors="coerce")
    l = log[(log.season == season) & (log.market == "moneyline") & ((odds >= 300) | (odds < 0))].copy()
    l["tier"] = np.where(pd.to_numeric(l.odds) < 0, "favorite " + l.tier.fillna("bet"), "+300 " + l.tier.fillna("bet"))
    if l.empty:
        return
    out["longshot_ml"] = []

    def _luck(g):
        """Expected wins at the prices taken (break-even chance, so a fair-price reading) and the chance of winning this
        few or fewer by luck alone (exact, each bet its own chance)."""
        o = pd.to_numeric(g.odds, errors="coerce").dropna().astype(float)
        ps = [100 / (x + 100) if x > 0 else -x / (-x + 100) for x in o]
        dist = np.array([1.0])
        for q in ps:
            dist = np.convolve(dist, [1 - q, q])
        w = int((g.result == "win").sum())
        return round(float(sum(ps)), 1), round(float(dist[: w + 1].sum()), 3)

    for t, x in l.groupby("tier"):
        g = x[x.result.isin(["win", "loss", "push"])]
        ew, lp = _luck(g) if t.startswith("+300") and len(g) else (np.nan, np.nan)
        out["longshot_ml"].append(dict(tier=t, n=len(x), wins=int((g.result == "win").sum()), losses=int((g.result == "loss").sum()),
                                       units=round(float(g.pnl.astype(float).sum()), 2),
                                       clv=round(float(x.clv.mean()) * 100, 2) if x.clv.notna().any() else np.nan,
                                       avg_odds=round(float(pd.to_numeric(x.odds).median())), exp_wins=ew, luck_p=lp))
    # +300 watch (Alex, Nov 24, 2026: "keep an eye on those longshot ML games"): bets and leans together vs what the
    # prices expect. The cut rule stays 25 graded price bets losing; this only raises a flag earlier.
    ls = l[l.tier.str.startswith("+300") & l.result.isin(["win", "loss", "push"])]
    if len(ls):
        ew, lp = _luck(ls)
        w = int((ls.result == "win").sum())
        out["longshot_watch"] = dict(graded=len(ls), wins=w, exp_wins=ew, luck_p=lp,
                                     units=round(float(ls.pnl.astype(float).sum()), 1),
                                     bets_graded=int((ls.tier == "+300 bet").sum()))
        if lp < 0.05:
            out["flags"].append(f"+300 moneylines (bets + leans) {w}-{len(ls) - w}, {ew:.1f} wins expected at the prices; "
                                f"{lp:.1%} chance of this few by luck. Cut rule: 25 graded bets "
                                f"({int((ls.tier == '+300 bet').sum())} so far)")
    # early-week favorite-ML trial (config.ML_FAV_EARLY_TRIAL, Nov 17, 2026): bets logged since the trial began
    from .props import _parse_asof
    ref = pd.Timestamp(f"{season}-11-15")
    lt = l.logged_at.map(lambda a: _parse_asof(a, ref))
    t = l[(l.tier == "favorite bet") & lt.notna() & (lt >= pd.Timestamp("2026-11-17 12:00"))]
    if len(t):
        g = t[t.result.isin(["win", "loss", "push"])]
        beat = float((t.clv.dropna() > 0).mean()) if t.clv.notna().any() else np.nan
        out["fav_trial"] = dict(bets=len(t), graded=len(g), wins=int((g.result == "win").sum()),
                                units=round(float(g.pnl.astype(float).sum()), 2), beat_close=round(beat, 2) if beat == beat else np.nan)
        from . import config as C
        if getattr(C, "ML_FAV_EARLY_TRIAL", False) and len(g) >= 25 and (g.pnl.astype(float).sum() < 0 or (beat == beat and beat < 0.5)):
            out["flags"].append(f"favorite-ML trial: {len(g)} graded, {g.pnl.astype(float).sum():+.1f}u, beat the close "
                                f"{beat:.0%}: end the trial (config.ML_FAV_EARLY_TRIAL = False)")


def _market_move(log: pd.DataFrame, season: int, out: dict, history: str = "prop_books_history.csv") -> None:
    """Market-move alarm check (Nov 4, 2026; props.MOVE_ALARM / MOVE_HOLD): graded props (bets + leans) by how far
    DraftKings' chance for our side had moved from its first price this week to when we logged it. Week 8: 3+ points
    against -> -16% ROI on 62. Rule: once 3+ weeks show the 6+ point group losing with negative CLV on 100+ props,
    switch props.MOVE_HOLD on (those bets become leans)."""
    import re
    from . import props as P
    if not Path(history).exists():
        return
    L = log[(log.market == "prop") & (log.season == season) & log.result.isin(["win", "loss", "push"])].copy()
    if L.empty:
        return
    h = pd.read_csv(history, comment="#", usecols=["game", "player", "stat", "book", "line", "over_odds", "under_odds", "fetched_at"])
    h = h[h.book == "draftkings"].copy()
    h["t"], h["k"] = pd.to_datetime(h.fetched_at, errors="coerce"), h.player.map(P._key)
    grp = {k: v.sort_values("t") for k, v in h.groupby(["game", "k", "stat"])}

    def lt(x):
        m = re.match(r"\w+ (\w+ \d+), (.*) CT", str(x))
        return pd.to_datetime(f"{m.group(1)} {season} {m.group(2)}", errors="coerce") if m else pd.NaT

    def sp(stat, line, oo, uo, at, side):
        if stat == "anytime_td":
            if pd.isna(oo):
                return np.nan
            d = (1 + oo / 100) if oo > 0 else (1 + 100 / abs(oo))
            q = min(0.97, P.TD_BOOK_MARGIN / d)
            return q if side == "Over" else 1 - q
        if pd.isna(oo) or pd.isna(uo):
            return np.nan
        pr = P._probs(P._dist(stat, P._market_mean(stat, float(line), P._no_vig_over(oo, uo)), line), at)
        return pr[0] if side == "Over" else pr[2]

    rows = []
    for r in L.itertuples():
        g = grp.get((r.game, P._key(r.player), r.stat))
        t = lt(r.logged_at)
        if g is None or pd.isna(t):
            continue
        g = g[g.t <= t]
        if len(g) < 2 or (g.t.iloc[-1] - g.t.iloc[0]).total_seconds() < 6 * 3600:
            continue
        a, b = g.iloc[0], g.iloc[-1]
        p0, p1 = sp(r.stat, a.line, a.over_odds, a.under_odds, r.line, r.side), sp(r.stat, b.line, b.over_odds, b.under_odds, r.line, r.side)
        if pd.notna(p0) and pd.notna(p1):
            rows.append(dict(week=r.week, d=p1 - p0, pnl=float(r.pnl), clv=r.clv))
    if not rows:
        return
    b = pd.DataFrame(rows)
    b["move"] = np.select([b.d <= -0.06, b.d <= -0.03], ["6+ pts against", "3-6 pts against"], "other")
    out["market_move"] = [dict(move=m, n=len(x), weeks=int(x.week.nunique()), units=round(x.pnl.sum(), 1),
                               roi=round(x.pnl.mean(), 3), clv=round(float(x.clv.mean()) * 100, 2))
                          for m, x in b.groupby("move")]
    big = b[b.d <= -0.06]
    if not P.MOVE_HOLD and big.week.nunique() >= 3 and len(big) >= 100 and big.pnl.mean() < 0 and big.clv.mean() < 0:
        out["flags"].append(f"market-move alarm: props logged after DraftKings moved 6+ points against us went "
                            f"{big.pnl.mean():+.0%} ROI, CLV {big.clv.mean():+.2%} on {len(big)} over {big.week.nunique()} weeks: "
                            "switch props.MOVE_HOLD on")


def _write(out: dict, out_dir: str) -> None:
    now = datetime.now(CT).strftime("%a %b %-d, %-I:%M %p CT")
    md = [f"# Weekly review: {out['season']} week {out['week']} (run {now})", "", "## Props vs DraftKings lines"]
    if out["props"]:
        md.append(pd.DataFrame(out["props"]).to_markdown(index=False))
    if out["td"]:
        md += ["", "## Anytime TDs", pd.DataFrame([out["td"]]).to_markdown(index=False)]
    if out.get("td_model_clear"):
        md += ["", "## TD rule check: does our model alone clear the price? (TD_MODEL_MUST_CLEAR, Nov 10)",
               pd.DataFrame(out["td_model_clear"]).to_markdown(index=False),
               "Retest the rule if the 'below' group is up on 60+ lines across weeks (reviews.csv check=td_clear)."]
    if out.get("td_bands"):
        md += ["", "## Anytime TDs by DraftKings price (longshot check)", pd.DataFrame(out["td_bands"]).to_markdown(index=False)]
    if out.get("scoreboard"):
        sb = out["scoreboard"]
        md += ["", "## Scoreboard: bets beating the closing line (go-live bar: more than 50%)",
               f"This week {sb['week_beat']:.0%} of {sb['week_bets']} bets; season {sb['season_beat']:.0%} of {sb['season_bets']} "
               f"(median CLV {sb['season_median']:+.2f}%, average {sb['season_avg']:+.2f}%). The average is pulled up by big "
               "touchdown and moneyline moves; the share is the honest read. Props are bets only 2+ days out since Nov 24."]
    if out["log"]:
        md += ["", "## Bets and leans", pd.DataFrame(out["log"]).to_markdown(index=False)]
    if out.get("longshot_ml"):
        md += ["", "## Moneylines: favorites and +300 or longer (season; favorites are leans only since Nov 3)", pd.DataFrame(out["longshot_ml"]).to_markdown(index=False)]
        if out.get("longshot_watch"):
            w_ = out["longshot_watch"]
            md += [f"+300 watch: {w_['wins']}-{w_['graded'] - w_['wins']} (bets + leans), {w_['units']:+.1f}u; "
                   f"{w_['exp_wins']:.1f} wins expected at the prices taken; {w_['luck_p']:.1%} chance of this few by luck. "
                   f"Cut rule at 25 graded bets ({w_['bets_graded']} so far)."]
    if out.get("fav_trial"):
        md += ["", "## Favorite-ML trial (bets 2+ days before kickoff, since Nov 17; ends if losing after 25 or beating the close <50%)",
               pd.DataFrame([out["fav_trial"]]).to_markdown(index=False)]
    try:   # First TD model (Nov 19, 2026): leans only until the 2025 price backtest; season record by group
        from . import first_td as FT
        ftr = FT.record(FT.grade(out["season"]), out["season"])
        if ftr:
            md += ["", "## First TD model (leans only; season, at the first price shown)", pd.DataFrame(ftr).to_markdown(index=False),
                   "Hit rate vs Expected shows calibration; Beat close = first price longer than the last pre-game price."]
    except Exception as e:
        md += ["", f"## First TD model: skipped ({e})"]
    if out.get("market_move"):
        md += ["", "## Market-move alarm: props by DraftKings' move against our side before logging (season)", pd.DataFrame(out["market_move"]).to_markdown(index=False)]
    if out.get("recrush"):
        md += ["", "## Receiving/rushing yards bets since Week 9 (40% model weight)", pd.DataFrame(out["recrush"]).to_markdown(index=False)]
    if out.get("sizing"):
        md += ["", "## Bet size: flat 1u vs suggested size", pd.DataFrame(out["sizing"]).to_markdown(index=False)]
    if out.get("sharp"):
        md += ["", "## DraftKings vs Pinnacle (sharp-book check)", pd.DataFrame([out["sharp"]]).to_markdown(index=False)]
    if out.get("sharp_props"):
        md += ["", "## DraftKings vs Pinnacle on props (same line)", pd.DataFrame([out["sharp_props"]]).to_markdown(index=False)]
    md += ["", "## Flags to investigate"] + ([f"- {f}" for f in out["flags"]] or ["- none"])
    Path(out_dir, f"review_{out['season']}_wk{out['week']}.md").write_text("\n".join(md) + "\n")
    rows = [dict(season=out["season"], week=out["week"], check="prop", **r) for r in out["props"]]
    if out["td"]:
        rows.append(dict(season=out["season"], week=out["week"], check="td", **out["td"]))
    for r in out.get("td_model_clear", []):
        rows.append(dict(season=out["season"], week=out["week"], check="td_clear", **r))
    for b in out.get("td_bands", []):
        rows.append(dict(season=out["season"], week=out["week"], check="td_band", **b))
    if out.get("sharp"):
        rows.append(dict(season=out["season"], week=out["week"], check="sharp", **out["sharp"]))
    if out.get("sharp_props"):
        rows.append(dict(season=out["season"], week=out["week"], check="sharp_props", **out["sharp_props"]))
    for r in out.get("recrush", []):
        rows.append(dict(season=out["season"], week=out["week"], check="recrush", **r))
    for r in out.get("sizing", []):
        rows.append(dict(season=out["season"], week=out["week"], check="sizing", **r))
    f = Path(out_dir, "reviews.csv")
    old = pd.read_csv(f) if f.exists() else pd.DataFrame()
    if len(old):
        old = old[~((old.season == out["season"]) & (old.week == out["week"]))]
    pd.concat([old, pd.DataFrame(rows)], ignore_index=True).to_csv(f, index=False)
