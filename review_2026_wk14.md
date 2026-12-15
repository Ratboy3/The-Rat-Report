# Weekly review: 2026 week 14 (run Tue Dec 15, 10:18 AM CT)

## Props vs DraftKings lines
| stat       |   lines |   over_hit |   picked_over |   ll_ours |   ll_market |   leans |   lean_roi |
|:-----------|--------:|-----------:|--------------:|----------:|------------:|--------:|-----------:|
| pass_tds   |      26 |      0.538 |         0.192 |    0.6971 |      0.6858 |       1 |     -1     |
| pass_yds   |      28 |      0.607 |         0.393 |    0.6914 |      0.6929 |      13 |      0.165 |
| rec_yds    |     143 |      0.566 |         0.224 |    0.7004 |      0.6925 |      37 |     -0.285 |
| receptions |     143 |      0.566 |         0.392 |    0.6857 |      0.6838 |       8 |      0.543 |
| rush_yds   |      61 |      0.492 |         0.295 |    0.6997 |      0.6929 |      30 |     -0.054 |

## Anytime TDs
|   lines |   scored |   ll_model |   ll_market |   ll_blend |
|--------:|---------:|-----------:|------------:|-----------:|
|     192 |    0.281 |     0.5467 |      0.5402 |     0.5391 |

## TD rule check: does our model alone clear the price? (TD_MODEL_MUST_CLEAR, Nov 10)
| group                               |   lines |   scored |   implied |   units |
|:------------------------------------|--------:|---------:|----------:|--------:|
| model alone above break-even (bets) |       1 |        1 |     0.154 |     5.5 |
Retest the rule if the 'below' group is up on 60+ lines across weeks (reviews.csv check=td_clear).

## Anytime TDs by DraftKings price (longshot check)
| band          |   lines |   scored |   dk_implied |   market_x092 |   model |   blend |
|:--------------|--------:|---------:|-------------:|--------------:|--------:|--------:|
| fav to +100   |      24 |       14 |        0.589 |         0.542 |   0.485 |   0.537 |
| +101 to +300  |      55 |       22 |        0.346 |         0.319 |   0.3   |   0.317 |
| +301 to +600  |      76 |       14 |        0.193 |         0.177 |   0.187 |   0.179 |
| +601 to +1000 |      28 |        4 |        0.116 |         0.107 |   0.131 |   0.109 |
| +1001 and up  |       9 |        0 |        0.069 |         0.063 |   0.106 |   0.065 |

## Scoreboard: bets beating the closing line (go-live bar: more than 50%)
This week 52% of 21 bets; season 44% of 587 (median CLV +0.00%, average +3.52%). The average is pulled up by big touchdown and moneyline moves; the share is the honest read. Props are bets only 2+ days out since Nov 24.

## Bets and leans
| tier   | kind             |   n |   wins |   losses |   units |   clv |   clv_median |   beat_close |
|:-------|:-----------------|----:|-------:|---------:|--------:|------:|-------------:|-------------:|
| bet    | moneyline        |   5 |      2 |        3 |   -1.64 |  2.95 |         2.65 |         0.6  |
| bet    | prop: anytime_td |   9 |      1 |        8 |   -3    | -7.18 |         0    |         0.33 |
| bet    | prop: rec_yds    |   2 |      1 |        1 |   -0.12 |  2.64 |         2.64 |         1    |
| bet    | prop: rush_yds   |   2 |      1 |        1 |   -0.12 |  8.08 |         8.08 |         0.5  |
| bet    | spread           |   3 |      2 |        1 |    0.93 |  4.49 |         4.66 |         0.67 |
| lean   | moneyline        |  14 |      3 |       11 |   -8.25 |  4.69 |         4.32 |         0.71 |
| lean   | prop: anytime_td |  70 |     15 |       55 |   27.45 |  0.4  |         0    |         0.43 |
| lean   | prop: pass_tds   |  14 |      3 |       11 |   -7.08 | -1.3  |        -0.78 |         0.21 |
| lean   | prop: pass_yds   |  20 |     13 |        7 |    4.5  |  4.07 |         2.33 |         0.75 |
| lean   | prop: rec_yds    | 114 |     51 |       63 |  -17.89 |  2.44 |         0    |         0.4  |
| lean   | prop: receptions |  83 |     40 |       43 |   -4.8  |  3.12 |         0    |         0.49 |
| lean   | prop: rush_yds   |  55 |     27 |       28 |   -3.99 |  2.56 |         0    |         0.44 |
| lean   | spread           |  10 |      3 |        7 |   -4.27 |  3.22 |         3.1  |         0.7  |
| lean   | total            |  17 |      8 |        9 |   -1.52 |  0.74 |         0    |         0.47 |

## Moneylines: favorites and +300 or longer (season; favorites are leans only since Nov 3)
| tier          |   n |   wins |   losses |   units |   clv |   avg_odds |   exp_wins |   luck_p |
|:--------------|----:|-------:|---------:|--------:|------:|-----------:|-----------:|---------:|
| +300 bet      |  11 |      1 |       10 |   -6.3  |  9.06 |        410 |        2.1 |    0.345 |
| +300 lean     |  24 |      3 |       18 |   -7    |  5.15 |        415 |        4   |    0.408 |
| favorite bet  |  14 |      7 |        7 |   -1.84 |  4.38 |       -142 |      nan   |  nan     |
| favorite lean |  51 |     28 |       20 |   -2.64 |  1.08 |       -142 |      nan   |  nan     |
+300 watch: 4-28 (bets + leans), -13.3u; 6.1 wins expected at the prices taken; 23.7% chance of this few by luck. Cut rule at 25 graded bets (11 so far).

## Favorite-ML trial (bets 2+ days before kickoff, since Nov 17; ends if losing after 25 or beating the close <50%)
|   bets |   graded |   wins |   units |   beat_close |
|-------:|---------:|-------:|--------:|-------------:|
|      7 |        7 |      3 |   -1.75 |         0.71 |

## First TD model (leans only; season, at the first price shown)
| group                                              |   n |   wins |   units |   sized |   hit |   exp |   beat_close |
|:---------------------------------------------------|----:|-------:|--------:|--------:|------:|------:|-------------:|
| ★ Model's top pick per team (the lean since Dec 2) | 109 |     16 |   -10   |    -1   | 0.147 | 0.138 |        0.33  |
| ✓ Values at +1500 or shorter                       |  60 |      3 |   -31.5 |    -6.2 | 0.05  | 0.13  |        0.333 |
| Values longer than +1500 (no longer marked)        |  78 |      3 |     8   |     0.8 | 0.038 | 0.044 |        0.282 |
| Top 4 per game by gap over the book                | 234 |     18 |   -19.7 |    -0.3 | 0.077 | 0.085 |        0.209 |
| Every player logged                                | 757 |     48 |    28.5 |    -1.7 | 0.063 | 0.061 |        0.242 |
Hit rate vs Expected shows calibration; Beat close = first price longer than the last pre-game price.

## Market-move alarm: props by DraftKings' move against our side before logging (season)
| move            |    n |   weeks |   units |    roi |   clv |
|:----------------|-----:|--------:|--------:|-------:|------:|
| 3-6 pts against |  167 |       7 |   -21.8 | -0.131 |  1.55 |
| 6+ pts against  |  161 |       7 |    -7.9 | -0.049 |  0.69 |
| other           | 1162 |       7 |   -37.7 | -0.032 |  2.2  |

## Receiving/rushing yards bets since Week 9 (40% model weight)
| band   |   bets |   graded |   wins |   units |   clv |
|:-------|-------:|---------:|-------:|--------:|------:|
| 3-5%   |    120 |       96 |     53 |    3.87 |  6.16 |
| 5-8%   |     49 |       40 |     24 |    5.19 |  7.2  |
| 8%+    |     17 |       16 |      7 |   -2.85 |  8.98 |

## Bet size: flat 1u vs suggested size
| span      | tier       | group     |    n |   flat_u |   sized_risked |   sized_u |    roi |
|:----------|:-----------|:----------|-----:|---------:|---------------:|----------:|-------:|
| this week | bet        | all       |   21 |    -3.95 |           13   |     -1.1  | -0.188 |
| this week | lean       | all       |  397 |   -15.83 |          334.2 |    -36.87 | -0.04  |
| season    | bet        | all       |  528 |   -58.14 |          405.1 |    -32.71 | -0.11  |
| season    | lean       | all       | 2709 |   -74.36 |         2335.1 |    -58.98 | -0.027 |
| season    | bets+leans | edge 0-3% | 2125 |   -69.05 |         1863.5 |    -46.45 | -0.032 |
| season    | bets+leans | edge 3-5% |  601 |   -66.71 |          503.9 |    -23.18 | -0.111 |
| season    | bets+leans | edge 5-8% |  305 |   -17.13 |          247.9 |    -16.45 | -0.056 |
| season    | bets+leans | edge 8%+  |  203 |    21.4  |          121.9 |     -4.59 |  0.105 |

## DraftKings vs Pinnacle (sharp-book check)
|   games |   ll_dk |   ll_pin |   spread_disagree |   pin_side_wins |   pushes |
|--------:|--------:|---------:|------------------:|----------------:|---------:|
|      15 |  0.5257 |    0.526 |                 6 |               4 |        0 |

## DraftKings vs Pinnacle on props (same line)
|   props |   ll_dk |   ll_pin |
|--------:|--------:|---------:|
|     387 |  0.6407 |   0.6418 |

## Flags to investigate
- pass_tds: picks went 19% Over on 26 lines (Overs hit 54%)
- rec_yds: picks went 22% Over on 143 lines (Overs hit 57%)
- rush_yds: picks went 30% Over on 61 lines (Overs hit 49%)
- sizing: 8%+ edges ROI +10.5% vs 3-5% -11.1% (203 / 601): retest sizing up with the edge
