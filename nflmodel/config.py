"""Every tunable number in the model lives here."""

# --- data ---
DATA_URL = "https://github.com/nflverse/nfldata/raw/master/data/games.csv"
FIRST_SEASON = 2003            # earliest season loaded (ratings need a little history)
TEAM_RENAMES = {"OAK": "LV", "SD": "LAC", "STL": "LA"}

# --- stage 1: team ratings (weighted ridge regression on points) ---
HALF_LIFE_DAYS = 150           # a game ~5 months old counts half as much as last week's (tuned 2012-2026)
OFFSEASON_DECAY = 0.80         # extra weight multiplier for each season boundary crossed
LOOKBACK_SEASONS = 2           # seasons of history used besides the current one
RIDGE_LAMBDA = 4.0             # shrinkage of team ratings toward league average

# --- stage 2: situational adjustments (fit walk-forward from history) ---
STAGE2_MIN_SEASON = 2008       # first season whose games train stage 2 / the market blend
QB_LOOKBACK_GAMES = 6          # "usual starter" = most common QB over this many prior games
QB_RETURN_LOOKBACK_GAMES = 17  # totals/props: not a change if he was the most common starter over this many (returning starter)

# --- probability model ---
KEY_NUMBER_SMOOTHING = 2.5     # kernel width used to find key numbers (3, 7, 10...)

# --- betting ---
DEFAULT_ODDS = -110
MIN_EV = 0.03                  # flag bets with at least +3% expected value
# Record shown first on the site: bets from this (season, week) on, when today's rules began (48-hour prop rule from
# Nov 24, 2026, then the TD/moneyline/FanDuel rules). The full log is kept and shown below it, labeled (Alex, Dec 15, 2026).
# Game-bet volume test (Dec 15, 2026, OFF): walk-forward at closing lines, spread ROI for 2-2.5% / 2.5-3% edges 2012-18
# -0.9% / -8.0%, 2019-24 -17.8% / -9.5%, 2025 -22.8% / +22.2% (5 / 8), 2026 -12.8% / +18.5% (8 / 5); moneylines mixed.
# Live 2026 game picks at 2-3% beat the close ~55% (CLV ~+0.5%). Lowering the bar adds losing bets: MIN_EV stays 3%.
RECORD_SINCE = (2026, 12)
# Same-game caps (Dec 15, 2026, OFF): live 2026 props, same game + same side pair correlation +0.06 (ev 3%+: +0.07);
# capping at 2 per game-side improved live ROI (3rd+ picks 181, -26.3u, CLV +4.5%) but at DK closing lines 3rd+ picks did
# as well as the 1st (excess win rate vs DK fair, gap 3%+: 2025 +5.6 pts, 2026 wk1-7 +3.1, live wk8-13 +6.8). Live was luck.
# WR-only in-season receiving scale (Dec 15, 2026, OFF): 2026 WR rec yds actual/projection 1.083 (2025 0.998), but a
# walk-forward scale (N0 300-3000) at DK closing lines changed log loss by -1 to +2 x1e-4, inside noise; DK prices it.
# Edges above this are leans, not bets, for player props and moneylines (Nov 3, 2026): a huge edge usually means
# the model is missing news (a role change, a returning teammate), not that the market is that wrong. Real closing
# lines (DraftKings + FanDuel, current model): prop bets 2025 -7.2% ROI (155) / 2026 +38.2% (139) -> capped
# +1.3% (142) / +38.8% (133); 2025 TD bets over 15% went 0-13. Moneylines walk-forward: over 15% lost in both
# 2012-19 (-6%, 21) and 2020-26 (-43%, 18). Spreads/totals mixed, no cap. Live Weeks 7-8: 8%+ edges -45% ROI (28).
MAX_BET_EDGE = 0.15
MAX_EDGE_MARKETS = {"moneyline", "prop"}
# Game totals: leans only (Nov 3, 2026). Walk-forward 2012-26 at closing lines, total bets at 3%+ edge lost in
# 11 of 15 seasons: 2012-16 -1.3% (775), 2017-21 -5.2% (533), 2022-26 -7.1% (215). A higher bar didn't fix it
# (8%+: 2012-16 +2.4%, 2017-21 -5.7%, 2022-26 -56% on 31). Shown and tracked as leans; revisit if the total model changes.
LEAN_ONLY_MARKETS = {"total"}
# Longshot moneylines (+300 or longer) must also clear the bar at DraftKings' own price; an edge that exists only at
# FanDuel's longer price is a lean (Alex's call, Nov 3, 2026, after Week 9's NYJ +420 at FD / +380 at DK). Evidence was
# thin either way: 2012-26 big-dog MLs where the model agrees with the spread paid (+44% on 60, +20% on 44), live
# +300 MLs 0-2 (leans 0-3), FanDuel-only ML edges 2025-26 too few to read. Reviewed every Tuesday.
LONGSHOT_ML_ODDS = 300
# Price-only longshot moneylines are leans (Alex's call, Nov 4, 2026: "a lazy bet that a sharp book wouldn't have";
# Week 9 NYJ +440, model KC by 9.7 vs spread 10). At +300 or longer, a moneyline is a bet only when the model's margin
# is at least LONGSHOT_ML_MIN_GAP points better for that team than the spread, i.e. a real view on the game, not just
# the moneyline paying more than the spread implies. History argued the other way on thin samples (price-only big dogs
# 2012-19 +44% on ~60, 2020-26 +20% on ~44; live +300 MLs 0-2), so the weekly review keeps tracking them as leans.
# Turned OFF the same day after testing: in the 2012-26 replay price-only dogs did BETTER than ones where the model
# beat the spread (+12.5% / +13.3% vs +5.2% / +10.4%), and price-only +300s were the best group (+110% on 28, +10%
# on 29) while real-view +300s lost (-21% / -19%). Alex agreed to follow the evidence: such bets stay bets, small size,
# labelled "Price bet" on the page, tracked in the weekly review; cut on evidence if they keep losing over 25+ bets.
LONGSHOT_ML_PRICE_ONLY_LEAN = False
# +300 moneylines are leans only (Dec 2, 2026, Alex): bets + leans 2-22 (-14.7u) through Week 12 vs 4.7 wins expected;
# bets 1-8. Live, underdogs won 23.6% since Week 8 vs ~31.5% priced by DraftKings and our model alike, so there's no
# edge to lean on this season even though 2012-26 history says big dogs paid. Tracked as leans (weekly review "+300
# watch"); bring back if the leans start beating their prices.
LONGSHOT_ML_LEAN_ONLY = True
LONGSHOT_ML_MIN_GAP = 0.5
# Moneyline favorites are leans only (Nov 3, 2026, after Week 9's DEN -142, which only matched the 2.5-pt spread).
# Walk-forward 2012-26, favorite ML bets at 3%+: 2012-19 -0.6% (239), 2020-26 -3.9% (131); -150 to -200 -10.6% (57).
# A favorite's moneyline is mostly the spread at a worse price; take the spread when the model likes the side.
ML_FAVORITES_LEAN_ONLY = True
# Early-week favorite-ML trial (Nov 17, 2026, Alex's call): a favorite moneyline at 3%+ edge is a bet when it's 2+ days
# before kickoff and we don't already bet that team's spread. Model vs DraftKings' Wednesday 10 AM lines: 3%+
# favorites +5.9% (47) / +14.8% (23) / +8.2% (12) in 2024 / 2025 / 2026; without QB-change games +3.4u (21) / +3.6u
# (11) / -0.4u (5). Live favorite leans 19-9 (+2.3u) through Week 10. At closing lines (2012-26) favorites lose, so
# later in the week they stay leans. The weekly review ends the trial (set False) if trial bets are losing after 25,
# or beat the close less than half the time.
ML_FAV_EARLY_TRIAL = True
ML_FAV_EARLY_HOURS = 48
KELLY_FRACTION = 0.25
MAX_STAKE_PCT = 0.03
BANKROLL = 1000.0
# Suggested bet size (Oct 28, 2026): 1 unit on every Best bet; at plus money longer than +150 the size shrinks so a
# win pays about 1.5 units. Bigger edges did not win more often in testing, so size does not scale with edge.
UNIT_LONGSHOT_ODDS = 150
UNIT_LONGSHOT_WIN = 1.5
# Anytime-TD bets at half size (Nov 24, 2026, Alex): season TD bets 113, expected +3.5u from CLV with a +/-26u standard
# deviation, actual -23.3u; they add little expected profit and most of the swings. Half size keeps the small edge and
# halves the swings: 0.5u at +150 or shorter, otherwise sized so a win pays ~0.75u.
UNIT_TD_FACTOR = 0.5
# Edge-scaled sizing retested Dec 15, 2026 (review flag: 8%+ edges +10.5% ROI vs 3-5% -11.1%, bets + leans). Split by
# type and half-season, ROI 3-5% / 5-8% / 8%+: other props wk7-10 0.0% / +8.1% / +3.9%, wk11-14 -4.3% / -13.5% / -32.1%;
# game bets wk11-14 -21% / -56% / +84% (9); TDs wk11-14 -32% / -11% / +103% (37, longshot leans). The 8%+ lead is all TD
# longshot leans hitting in Weeks 11-14; for other props bigger edges did worse. Flat stays.
# Underdog moneyline cut rule (25+ graded) reached Dec 15, 2026: dog ML bets 6-25 (-11.5u) but at DK's closing no-vig
# they were expected to win 9.0 (+1.7u), a 16% chance of 6 or fewer by luck; average CLV +9.5%, beat the close 77%.
# Leans-only for +100 to +299 dogs, walk-forward at closing lines (3-15% edge): 2025 +3.7u (15), 2026 wk1-7 +4.4u (5),
# live wk8-14 -1.5u (4) would be given up. Not cut; watched.

# --- props ---
PROP_CV = {"pass_yds": 0.33, "rush_yds": 0.78, "rec_yds": 0.79}   # sd / mean of projection misses, measured by props-backtest 2025-26
# Rushing and receiving yards are right-skewed (57% of games land below the player's average), so a normal curve
# centred on the average overrates Overs against DraftKings lines, which sit near the median. Gamma shape k fit on
# 2025 player-games: rushing k=2.5 also wins on 2026 (log loss 0.6556 vs 0.6667 normal); receiving k=2.0 wins on 2025
# (0.661 vs 0.673), ties on 2026, and wins on Week 7's real DraftKings lines (0.689 vs 0.694). Passing yards stay normal.
PROP_GAMMA_SHAPE = {"rush_yds": 2.5, "rec_yds": 2.0}
# Low lines get a wider, more right-skewed curve (Dec 1, 2026, Week 12 review). Shape = base x sqrt(line / 60) below a
# 60-yard line, floor 0.8 (receiving 2.0 -> 1.0 at a 15.5 line; rushing 2.5 -> 1.25). Low-volume players are often held
# to 0-5 yards, which the flat shape underrated, so we picked the Over on 70-79% of sub-20 receiving lines while they hit
# 49-54%. Live log, receiving Overs at lines of 30 or less: bets 40-42 (-6.5u), leans 117-121 (-17.2u). Real DraftKings
# closing lines with replayed projections (last pre-kickoff line), log loss before -> after:
#   receiving 2025 (2,216) 0.6913 -> 0.6906, 2026 wk1-7 (894) 0.6934 -> 0.6928, live wk8-12 (663) 0.6932 -> 0.6915
#   rushing   2025 (1,086) 0.6922 -> 0.6920, 2026 wk1-7 (436) 0.6904 -> 0.6894, live wk8-12 (309) 0.6947 -> 0.6921
# Every variant tried (steps at 25/30/40, smooth at 30/45/60) beat the flat shape in all three periods; the form fit
# best on 2025 (smooth, 60) also beats it on both 2026 periods, and the best 2026 fit also beats it on 2025.
# Alt-line ladder retest (Dec 2, 2026): with this low-line curve, pricing FanDuel's off-DraftKings lines from DK's main
# line is as good as DK's own alternate-line ladder (live wk9-11, same-pull lines, 457 FD lines: log loss curve 0.6925
# vs ladder 0.6930 vs half-and-half 0.6928; rec 0.6962 / 0.6968, rush 0.6834 / 0.6834, pass yds 0.6918 / 0.6919,
# receptions 0.6982 / 0.7008). Round 22's ladder edge (0.7047 -> 0.6975) came from the old flat curve. No ladder pricing,
# and no extra ladder pulls.
PROP_GAMMA_LOWLINE = 60.0
PROP_GAMMA_FLOOR = 0.8
PROP_NB_SIZE = {"receptions": 7.5}  # receptions vary more than a Poisson count: negative binomial with this size
PROP_COUNT = {"receptions", "pass_tds", "anytime_td"}
PROP_SCRIPT_WEIGHT = 0.5       # how much a team's projected points move its players' projections (default)
# Per stat (Oct 28, 2026), tested on real DraftKings closing lines, 2025 wk1-6 (2,151 lines) and 2026 wk1-7
# (2,628), log loss of the live 25/75 blend. Factor = 1 + w x (team's market-implied points / its season ppg - 1).
#   pass TDs   w 0.5 -> 1.0: 0.6731 -> 0.6721 (2025), 0.6508 -> 0.6500 (2026)  better in both
#   receptions w 0.5 -> 0  : 0.6875 -> 0.6877 (2025), 0.6871 -> 0.6844 (2026)  better overall
#   passing/receiving/rushing yds: mixed between seasons for every w and baseline tried (season ppg, ppg shrunk
#   toward last season, league average), so they stay at 0.5.
PROP_SCRIPT_WEIGHT_BY_STAT = {"pass_tds": 1.0, "receptions": 0.0}
# Tested and OFF (Oct 28): pulling receivers' receiving yds and the QB's passing yds toward each other when they
# disagree (QB proj / sum of receivers' proj vs its median 1.25). Receiving yds +0.0003 both seasons (noise-sized),
# passing yds and receptions better in one season, worse in the other.

# --- time zones (hours behind Eastern) for travel effects ---
TEAM_TZ = {
    "ARI": 3, "ATL": 0, "BAL": 0, "BUF": 0, "CAR": 0, "CHI": 1, "CIN": 0, "CLE": 0,
    "DAL": 1, "DEN": 2, "DET": 0, "GB": 1, "HOU": 1, "IND": 0, "JAX": 0, "KC": 1,
    "LA": 3, "LAC": 3, "LV": 3, "MIA": 0, "MIN": 1, "NE": 0, "NO": 1, "NYG": 0,
    "NYJ": 0, "PHI": 0, "PIT": 0, "SEA": 3, "SF": 3, "TB": 0, "TEN": 1, "WAS": 0,
}

# --- play-by-play efficiency (EPA) ---
EPA_WP_MIN = 0.05              # plays outside this win-probability window are garbage time
EPA_WP_MAX = 0.95
EPA_RIDGE_LAMBDA = 4.0         # shrinkage of EPA ratings toward average
USE_AGG = False                # coach 4th-down aggressiveness in spread/total: tested Oct 22, no gain vs the market (off)
USE_EPA = True                 # include EPA/play and success rate in the model
