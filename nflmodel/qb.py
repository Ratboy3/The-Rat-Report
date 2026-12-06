"""Quarterback quality: replaces the yes/no backup-QB flag with a rating for each quarterback.

Rating = EPA per dropback (passes, sacks and scrambles), recent games weighted most, last season's
games at half weight, shrunk toward a below-average prior so a QB with little film is assumed to be a
typical backup until he shows otherwise.

When a team starts someone other than its usual QB (most common starter of its last 6 games), including
a regular starter returning from injury, the spread gets
  points = (new QB rating - usual QB rating) x dropbacks per game x QB_PTS_SCALE
in place of the old yes/no flag. Tested on 112 QB-change games in 2025-26: average miss on the final margin
11.89 -> 11.62 points with the ratings. The total kept the yes/no flag, which tested better there (10.94 vs 11.17).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
QB_FILE = ROOT / "data" / "pbp_qb_games.csv"

PRIOR_EPA = -0.08        # what an unknown QB is assumed to be (league average is about +0.05)
PRIOR_DROPBACKS = 150    # how much film it takes to move halfway off the prior
RECENCY = 0.9            # each older game counts 10% less
PRIOR_SEASON_W = 0.5
DROPBACKS_PER_GAME = 36
QB_PTS_SCALE = 1.0       # set from the QB-change backtest (see qb_backtest in run.py)
MAX_PTS = 12.0


def _load() -> pd.DataFrame | None:
    return pd.read_csv(QB_FILE) if QB_FILE.exists() else None


def rating(qbg: pd.DataFrame, qb_id: str, season: int, week: int) -> tuple[float, float]:
    """(EPA per dropback, dropbacks of evidence) using only games before (season, week)."""
    g = qbg[(qbg.qb_id == qb_id) & ((qbg.season < season) | ((qbg.season == season) & (qbg.week < week)))]
    g = g[g.season >= season - 1].sort_values(["season", "week"], ascending=False)
    if g.empty:
        return PRIOR_EPA, 0.0
    w = RECENCY ** np.arange(len(g)) * np.where(g.season < season, PRIOR_SEASON_W, 1.0)
    db = (w * g.dropbacks).sum()
    epa = (w * g.epa).sum()
    return float((epa + PRIOR_EPA * PRIOR_DROPBACKS) / (db + PRIOR_DROPBACKS)), float(db)


def _ids_by_name(season: int) -> dict:
    """QB full name -> gsis id, from rosters (current season first) and the schedule."""
    from .player_proj import _load            # downloads the roster if this run hasn't yet
    out = {}
    for yr in (season, season - 1):
        r = _load("roster", yr, False)
        if r is not None:
            r = r[r.position == "QB"].dropna(subset=["gsis_id", "full_name"])
            for n, i in zip(r.full_name, r.gsis_id):
                out.setdefault(n, i)
    return out


def attach(df: pd.DataFrame, games: pd.DataFrame, season: int, week: int) -> tuple[pd.DataFrame, dict]:
    """Add QB point adjustments (folded into home/away_inj_off) for a week's games."""
    qbg = _load()
    info = {}
    if qbg is None or df.empty:
        return df.assign(home_qb_pts=np.nan, away_qb_pts=np.nan), info
    ids = _ids_by_name(season)
    df = df.copy()
    for side in ("home", "away"):
        df[f"{side}_qb_pts"] = np.nan
    for i, g in df.iterrows():
        for side in ("home", "away"):
            team = g[f"{side}_team"]
            # usual starter: the QB with the most dropbacks in each of the team's previous 6 games (play-by-play,
            # which is reliable; the schedule's QB names are sometimes wrong)
            tg = qbg[(qbg.posteam == team) & ((qbg.season < season) | ((qbg.season == season) & (qbg.week < week)))]
            if tg.empty:
                continue
            starters = (tg.sort_values("dropbacks").groupby(["season", "week"]).tail(1)
                        .sort_values(["season", "week"]).tail(6))
            counts = starters.qb_id.value_counts()
            top = counts[counts == counts.max()].index
            usual_id = starters[starters.qb_id.isin(top)].qb_id.iloc[-1]      # ties: most recent
            usual_name = starters[starters.qb_id == usual_id].qb_name.iloc[-1]
            new_name = g[f"{side}_qb_name"]
            new_id = ids.get(new_name)
            if new_id is None:   # try schedule history (e.g. traded QB)
                m = pd.concat([games[["home_qb_name", "home_qb_id"]].set_axis(["n", "i"], axis=1),
                               games[["away_qb_name", "away_qb_id"]].set_axis(["n", "i"], axis=1)]).dropna()
                m = m[m.n == new_name]
                new_id = m.i.iloc[-1] if len(m) else None
            if (new_id is not None and new_id == usual_id) or (new_id is None and new_name == usual_name):
                continue                                   # the usual starter plays: nothing to adjust
            r_new, db_new = rating(qbg, new_id, season, week) if new_id else (PRIOR_EPA, 0.0)
            r_old, db_old = rating(qbg, usual_id, season, week)
            pts = float(np.clip((r_new - r_old) * DROPBACKS_PER_GAME * QB_PTS_SCALE, -MAX_PTS, MAX_PTS))
            df.at[i, f"{side}_qb_pts"] = pts      # used for the spread; the total keeps the yes/no flag (tested better)
            info[team] = dict(new=new_name, new_rating=r_new, new_db=db_new, usual=usual_name, usual_rating=r_old, pts=pts)
    return df, info


OUT_STATUSES = {"Out", "Doubtful"}
ROSTER_OUT = {"RES", "INA", "PUP", "NON", "SUS", "CUT", "RET"}   # IR / reserve / inactive / not with the team


def status(df: pd.DataFrame, season: int, week: int) -> dict:
    """team -> who is starting at QB and why, checked against the injury report and roster (Oct 28, 2026).

    usual = most starts in the team's last 6 games (play-by-play dropbacks); opener = this season's Week 1 starter.
    kind: 'starter'   the usual starter plays
          'returning' the opening-day starter is back after someone else's run (not a backup)
          'backup'    someone else starts and the usual starter is out / on IR / gone (injury report, roster)
          'unclear'   someone else is listed but the report and roster don't show the usual starter out: confirm"""
    qbg = _load()
    out = {}
    if qbg is None or df.empty:
        return out
    from .player_proj import _load as load_nfl
    ids = _ids_by_name(season)
    inj = load_nfl("injuries", season, False)
    ros = load_nfl("roster", season, False)
    inj_w = inj[(inj.season == season) & (inj.week == week)] if inj is not None and len(inj) else None
    ros_w = None
    if ros is not None and len(ros) and "week" in ros:
        from .player_proj import current_roster
        ros_w = current_roster(ros, week)   # each team's latest week; last week's game-day "INA" isn't this week's status
    for g in df.itertuples():
        for side in ("home", "away"):
            team, name = getattr(g, f"{side}_team"), getattr(g, f"{side}_qb_name")
            tg = qbg[(qbg.posteam == team) & ((qbg.season < season) | ((qbg.season == season) & (qbg.week < week)))]
            if tg.empty:
                continue
            st = tg.sort_values("dropbacks").groupby(["season", "week"]).tail(1).sort_values(["season", "week"])
            last6 = st.tail(6)
            c6 = last6.qb_id.value_counts()
            usual_id = last6[last6.qb_id.isin(c6[c6 == c6.max()].index)].qb_id.iloc[-1]
            usual_name = last6[last6.qb_id == usual_id].qb_name.iloc[-1]
            if not isinstance(name, str):
                # no starter listed yet (early week): still check whether the usual starter is in doubt (Dec 2, 2026)
                d = _doubt(inj_w, usual_id, usual_name, team, season, week) or _left_early(tg, st, usual_id, usual_name, inj_w, team, season, week)
                if d:
                    out[team] = dict(kind="unlisted", qb=None, other=usual_name, doubt=d, text=f"starter not listed yet; {d}")
                continue
            this = st[st.season == season]
            opener_id = this.qb_id.iloc[0] if len(this) else None
            new_id = ids.get(name)
            is_ = lambda qid, nm: (new_id == qid) if new_id else (name.split()[-1] == str(nm).split()[-1])
            if is_(usual_id, usual_name):
                out[team] = dict(kind="starter", qb=name, text=f"{name} (usual starter)")
                d = _doubt(inj_w, usual_id, usual_name, team, season, week) or _left_early(tg, st, usual_id, usual_name, inj_w, team, season, week)
                if d:
                    out[team]["doubt"] = d
                continue
            if opener_id is not None and is_(opener_id, this.qb_name.iloc[0]):
                n_bk = int((last6.qb_id != opener_id).sum())
                out[team] = dict(kind="returning", qb=name, other=usual_name, games=n_bk,
                                 text=f"{name} returns as the starter ({usual_name} started {n_bk} of the last 6)")
                continue
            why = None                                   # someone else is listed: is the usual starter out?
            if inj_w is not None:
                r = inj_w[inj_w.gsis_id == usual_id]
                if len(r) and str(r.report_status.iloc[0]) in OUT_STATUSES:
                    inj_txt = r.report_primary_injury.iloc[0]
                    why = str(r.report_status.iloc[0]) + (f", {inj_txt}" if isinstance(inj_txt, str) else "")
            if why is None and ros_w is not None:
                r = ros_w[ros_w.gsis_id == usual_id]
                if len(r) and str(r.status.iloc[0]) in ROSTER_OUT:
                    why = {"RES": "injured reserve", "INA": "inactive", "PUP": "PUP list", "SUS": "suspended",
                           "CUT": "released", "RET": "retired", "NON": "non-football injury list"}.get(str(r.status.iloc[0]), str(r.status.iloc[0]))
                elif len(r) == 0 or r.team.iloc[0] != team:
                    why = "no longer on the roster"
            if why is None:
                # ruled out, inactive or traded per inactives.csv (Nov 10, 2026: Kirk Cousins traded LV -> MIN on
                # deadline day, before the roster file caught up)
                try:
                    from pathlib import Path as _P
                    ip = _P(__file__).resolve().parent.parent / "inactives.csv"
                    if ip.exists():
                        ia = pd.read_csv(ip, comment="#")
                        hit = ia[(ia.season == season) & (ia.week == week) & (ia.team == team)
                                 & (ia.player.astype(str).str.split().str[-1] == str(usual_name).replace(".", " ").split()[-1])]
                        if len(hit):
                            why = str(hit.reason.iloc[0])
                except Exception:
                    pass
            if why:
                out[team] = dict(kind="backup", qb=name, other=usual_name, text=f"{name} starts for {usual_name} ({why})")
            else:
                out[team] = dict(kind="unclear", qb=name, other=usual_name,
                                 text=f"{name} is listed, but {usual_name} isn't shown out on the injury report or roster: confirm")
    return out


REST = ("rest", "not injury", "personal", "illness")   # DNP for these isn't a doubt about playing


def _doubt(inj_w, qid, qname, team, season, week) -> str | None:
    """Is the expected starter's availability in doubt? (Dec 2, 2026.) Questionable/Doubtful, a concussion on this
    week's report, or a Did Not Participate practice with no game status yet (not for rest); also a role_holds.csv
    row for him (the research run adds one for a QB in the concussion protocol before the report posts).
    Backtest 2012-26 at closing lines: spread/ML bets in games where either team's starter was Questionable/Doubtful
    or listed with a concussion -7.5u on 129 (-5.8%) vs +34.1u on 1,684 (+2.0%) otherwise; such starters missed the
    game 49% of the time (13% otherwise). Live Week 12: LAC -1.5 (Herbert), ARI +7.5 / ARI ML (Beck) lost."""
    if inj_w is not None and len(inj_w):
        r = inj_w[inj_w.gsis_id == qid]
        if len(r):
            r = r.iloc[-1]
            st, inj, pr = str(r.get("report_status") or ""), str(r.get("report_primary_injury") or ""), str(r.get("practice_status") or "")
            if st in ("Questionable", "Doubtful"):
                return f"{qname} {st.lower()}" + (f" ({inj})" if inj and inj != "nan" else "")
            if "concuss" in (inj + " " + str(r.get("practice_primary_injury") or "")).lower() and st != "Out":
                return f"{qname} in the concussion protocol"
            pinj = str(r.get("practice_primary_injury") or "").lower()
            if (st in ("", "nan") and "Did Not" in pr and not any(x in pinj for x in REST)):
                return f"{qname} did not practice" + (f" ({pinj})" if pinj and pinj != "nan" else "")
    try:
        from pathlib import Path as _P
        rp = _P(__file__).resolve().parent.parent / "role_holds.csv"
        if rp.exists():
            rh = pd.read_csv(rp, comment="#")
            hit = rh[(rh.season == season) & (rh.week == week) & (rh.team == team)
                     & (rh.player.astype(str).str.split().str[-1] == str(qname).replace(".", " ").split()[-1])]
            if len(hit):
                return f"{qname}: {hit.reason.iloc[0]}"
    except Exception:
        pass
    return None


def _confirmed(team, season, week, qname) -> bool:
    """The research run confirmed this QB starts: overrides.csv names him for the team this week with qb_change 0
    (Dec 6, 2026: Herbert cleared the concussion protocol Saturday, but LAC's injury report never reached the data feed,
    so the left-early fallback kept holding LAC bets on game day)."""
    try:
        o = pd.read_csv(ROOT / "overrides.csv", comment="#", dtype=str)
        o = o[o.game_id.str.startswith(f"{season}_{week:02d}_")]
        last = str(qname).replace(".", " ").split()[-1]
        for side in ("home", "away"):
            for r in o.itertuples():
                parts = r.game_id.split("_")
                t = parts[3] if side == "home" else parts[2]
                nm, ch = getattr(r, f"{side}_qb_name"), getattr(r, f"{side}_qb_change")
                if t == team and isinstance(nm, str) and nm.split()[-1] == last and str(ch).strip() in ("0", "0.0"):
                    return True
    except Exception:
        pass
    return False


def _left_early(tg, st, usual_id, usual_name, inj_w, team, season=None, week=None) -> str | None:
    """No injury report for this team yet (Mon-Wed): a usual starter who played under 40% of his usual dropbacks in the
    team's last game (left hurt, or didn't play) is in doubt until the report shows him. 2023-26: 27 such cases, the
    starter missed the next game in 67% (Week 12, 2026: Herbert, concussion, LAC bet logged Tuesday)."""
    if inj_w is not None and len(inj_w) and (inj_w.team == team).any():
        return None
    if season is not None and _confirmed(team, season, week, usual_name):
        return None
    mine = tg[tg.qb_id == usual_id].sort_values(["season", "week"])
    if not len(st) or len(mine) < 3:
        return None
    lastg = st.iloc[-1]
    prior = mine[(mine.season < lastg.season) | ((mine.season == lastg.season) & (mine.week < lastg.week))]
    typ = prior.dropbacks.tail(8).median() if len(prior) else 0
    got = mine[(mine.season == lastg.season) & (mine.week == lastg.week)].dropbacks.sum()
    if typ > 0 and got < 0.4 * typ:
        return (f"{usual_name} " + ("didn't play" if got == 0 else f"left early ({int(got)} dropbacks vs his usual {int(typ)})")
                + " last game; no injury report yet")
    return None


def hold_doubt(g, opts: list, st: dict) -> list:
    """Spread and moneyline bets in a game whose expected starting QB (either team) is in doubt are leans until he's
    cleared (Dec 2, 2026). Totals are leans anyway."""
    why = [st[t]["doubt"] for t in (g.away_team, g.home_team) if st.get(t, {}).get("doubt")]
    # a backup is listed but nothing official shows the usual starter out ("QB to confirm"): also in doubt
    why += [st[t]["text"] for t in (g.away_team, g.home_team) if st.get(t, {}).get("kind") == "unclear"]
    if not why:
        return opts
    for o in opts:
        if o["market"] in ("spread", "moneyline") and o.get("bet"):
            o["bet"] = False
            o["held"] = "starting QB in doubt: " + "; ".join(why)
    return opts


def apply_status(df: pd.DataFrame, st: dict) -> pd.DataFrame:
    """Set the QB-change flags from the injury-report check: a backup is a change, the established or returning
    starter is not (for the total and props). 'unclear' keeps the schedule-based flags and is shown as a warning."""
    df = df.copy()
    for i, g in df.iterrows():
        for side in ("home", "away"):
            s = st.get(g[f"{side}_team"])
            if not s:
                continue
            if s["kind"] == "backup":
                df.at[i, f"{side}_qb_change"] = 1
                df.at[i, f"{side}_qb_change_t"] = 1
            elif s["kind"] in ("starter", "returning"):
                df.at[i, f"{side}_qb_change_t"] = 0
                if s["kind"] == "starter":
                    df.at[i, f"{side}_qb_change"] = 0
    return df
