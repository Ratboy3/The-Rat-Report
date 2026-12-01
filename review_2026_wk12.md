# Weekly review: 2026 week 12 (run Tue Dec 1, 10:18 AM CT)

## Props vs DraftKings lines
| stat       |   lines |   over_hit |   picked_over |   ll_ours |   ll_market |   leans |   lean_roi |
|:-----------|--------:|-----------:|--------------:|----------:|------------:|--------:|-----------:|
| pass_tds   |      26 |      0.192 |         0.346 |    0.5774 |      0.5769 |       0 |    nan     |
| pass_yds   |      26 |      0.538 |         0.615 |    0.7026 |      0.694  |       8 |     -0.052 |
| rec_yds    |     144 |      0.472 |         0.438 |    0.6948 |      0.6927 |      86 |     -0.008 |
| receptions |     146 |      0.459 |         0.336 |    0.6874 |      0.6848 |       6 |     -0.295 |
| rush_yds   |      65 |      0.508 |         0.369 |    0.6901 |      0.693  |      43 |      0.058 |

## Anytime TDs
|   lines |   scored |   ll_model |   ll_market |   ll_blend |
|--------:|---------:|-----------:|------------:|-----------:|
|     202 |    0.243 |     0.5109 |      0.5048 |     0.5054 |

## TD rule check: does our model alone clear the price? (TD_MODEL_MUST_CLEAR, Nov 10)
| group                               |   lines |   scored |   implied |   units |
|:------------------------------------|--------:|---------:|----------:|--------:|
| model alone above break-even (bets) |       1 |        1 |     0.435 |     1.3 |
Retest the rule if the 'below' group is up on 60+ lines across weeks (reviews.csv check=td_clear).

## Anytime TDs by DraftKings price (longshot check)
| band          |   lines |   scored |   dk_implied |   market_x092 |   model |   blend |
|:--------------|--------:|---------:|-------------:|--------------:|--------:|--------:|
| fav to +100   |      22 |       11 |        0.577 |         0.531 |   0.492 |   0.519 |
| +101 to +300  |      66 |       21 |        0.353 |         0.325 |   0.305 |   0.323 |
| +301 to +600  |      87 |       15 |        0.186 |         0.171 |   0.174 |   0.172 |
| +601 to +1000 |      19 |        1 |        0.111 |         0.102 |   0.125 |   0.104 |
| +1001 and up  |       8 |        1 |        0.065 |         0.06  |   0.128 |   0.062 |

## Scoreboard: bets beating the closing line (go-live bar: more than 50%)
This week 64% of 45 bets; season 43% of 540 (median CLV +0.00%, average +3.73%). The average is pulled up by big touchdown and moneyline moves; the share is the honest read. Props are bets only 2+ days out since Nov 24.

## Bets and leans
| tier   | kind             |   n |   wins |   losses |   units |   clv |   clv_median |   beat_close |
|:-------|:-----------------|----:|-------:|---------:|--------:|------:|-------------:|-------------:|
| bet    | moneyline        |   8 |      2 |        6 |   -1.41 | 17.22 |        19.73 |         1    |
| bet    | prop: anytime_td |   6 |      1 |        5 |   -0.2  | -2.68 |        -2.38 |         0.33 |
| bet    | prop: pass_tds   |   5 |      1 |        4 |   -3.23 |  5.79 |         4.28 |         0.8  |
| bet    | prop: rec_yds    |  16 |      7 |        9 |   -2.79 |  7.34 |         3.6  |         0.56 |
| bet    | prop: rush_yds   |   2 |      0 |        2 |   -2    |  3.65 |         3.65 |         1    |
| bet    | spread           |   5 |      2 |        3 |   -1.22 |  1.05 |         2.08 |         0.6  |
| lean   | moneyline        |  17 |      7 |       10 |    0.43 |  6.23 |         6.34 |         0.76 |
| lean   | prop: anytime_td |  49 |      5 |       44 |  -25    |  8    |         0    |         0.41 |
| lean   | prop: pass_tds   |  11 |      4 |        7 |   -1.36 |  2.17 |         1.04 |         0.55 |
| lean   | prop: pass_yds   |  18 |      8 |       10 |   -2.94 |  2.38 |         1.27 |         0.5  |
| lean   | prop: rec_yds    | 146 |     79 |       67 |    2.73 |  4.76 |         0.88 |         0.54 |
| lean   | prop: receptions |  97 |     44 |       53 |   -7.01 |  6.19 |         2.67 |         0.57 |
| lean   | prop: rush_yds   |  60 |     31 |       29 |   -1.59 |  2.03 |         0    |         0.48 |
| lean   | spread           |  15 |      6 |        7 |   -1.29 |  4.24 |         2.08 |         0.8  |
| lean   | total            |  15 |      6 |        9 |   -3.55 | -1.81 |        -0.67 |         0.4  |

## Moneylines: favorites and +300 or longer (season; favorites are leans only since Nov 3)
| tier          |   n |   wins |   losses |   units |   clv |   avg_odds |   exp_wins |   luck_p |
|:--------------|----:|-------:|---------:|--------:|------:|-----------:|-----------:|---------:|
| +300 bet      |  10 |      1 |        8 |   -4.3  | 10.12 |        430 |        1.8 |    0.445 |
| +300 lean     |  17 |      1 |       14 |  -10.4  |  5.12 |        400 |        3   |    0.172 |
| favorite bet  |  10 |      5 |        5 |   -1.19 |  5.47 |       -138 |      nan   |  nan     |
| favorite lean |  41 |     24 |       14 |    0.85 |  1.58 |       -148 |      nan   |  nan     |
+300 watch: 2-22 (bets + leans), -14.7u; 4.7 wins expected at the prices taken; 12.0% chance of this few by luck. Cut rule at 25 graded bets (9 so far).

## Favorite-ML trial (bets 2+ days before kickoff, since Nov 17; ends if losing after 25 or beating the close <50%)
|   bets |   graded |   wins |   units |   beat_close |
|-------:|---------:|-------:|--------:|-------------:|
|      3 |        3 |      1 |   -1.11 |            1 |

## First TD model (leans only; season, at the first price shown)
| group                               |   n |   wins |   units |   sized |   hit |   exp |   beat_close |
|:------------------------------------|----:|-------:|--------:|--------:|------:|------:|-------------:|
| Values (price beats our fair odds)  |  77 |      3 |   -36.5 |    -3.4 | 0.039 | 0.064 |        0.286 |
| Top 4 per game by gap over the book | 117 |     13 |    -4.9 |     6.2 | 0.111 | 0.082 |        0.205 |
| Model's top pick per team           |  56 |     13 |    29.1 |     8.7 | 0.232 | 0.124 |        0.411 |
| Every player logged                 | 375 |     24 |   -70.3 |    -4   | 0.064 | 0.059 |        0.232 |
Hit rate vs Expected shows calibration; Beat close = first price longer than the last pre-game price.

## Market-move alarm: props by DraftKings' move against our side before logging (season)
| move            |   n |   weeks |   units |    roi |   clv |
|:----------------|----:|--------:|--------:|-------:|------:|
| 3-6 pts against | 118 |       5 |    -9.9 | -0.084 |  1.07 |
| 6+ pts against  | 129 |       5 |   -13.2 | -0.102 |  0.35 |
| other           | 802 |       5 |   -53.5 | -0.067 |  2.39 |

## Receiving/rushing yards bets since Week 9 (40% model weight)
| band   |   bets |   graded |   wins |   units |   clv |
|:-------|-------:|---------:|-------:|--------:|------:|
| 3-5%   |    112 |       88 |     49 |    4.37 |  6.23 |
| 5-8%   |     45 |       36 |     22 |    5.43 |  7.29 |
| 8%+    |     17 |       16 |      7 |   -2.85 |  8.98 |

## Bet size: flat 1u vs suggested size
| span      | tier       | group     |    n |   flat_u |   sized_risked |   sized_u |    roi |
|:----------|:-----------|:----------|-----:|---------:|---------------:|----------:|-------:|
| this week | bet        | all       |   42 |   -10.85 |           33.8 |    -10.35 | -0.258 |
| this week | lean       | all       |  428 |   -39.58 |          381.7 |    -17.45 | -0.092 |
| season    | bet        | all       |  480 |   -51.98 |          373.5 |    -28.22 | -0.108 |
| season    | lean       | all       | 1912 |   -64.75 |         1662.8 |    -12.25 | -0.034 |
| season    | bets+leans | edge 0-3% | 1524 |   -43.02 |         1335.2 |    -12.15 | -0.028 |
| season    | bets+leans | edge 3-5% |  466 |   -51.31 |          400.7 |    -14.29 | -0.11  |
| season    | bets+leans | edge 5-8% |  233 |    -3.58 |          188.3 |     -8.28 | -0.015 |
| season    | bets+leans | edge 8%+  |  166 |   -17.8  |          109.2 |     -4.73 | -0.107 |

## DraftKings vs Pinnacle (sharp-book check)
|   games |   ll_dk |   ll_pin |   spread_disagree |   pin_side_wins |   pushes |
|--------:|--------:|---------:|------------------:|----------------:|---------:|
|      16 |  0.6188 |   0.6274 |                 8 |               6 |        0 |

## DraftKings vs Pinnacle on props (same line)
|   props |   ll_dk |   ll_pin |
|--------:|--------:|---------:|
|     458 |  0.6344 |   0.6348 |

## Flags to investigate
- none
