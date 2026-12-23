# Model plan: the S&P 500 model and its pretend account

Fixed on 2026-12-19 by the lead session, before any return was computed for this work. The owner handed the lead these decisions that day (`docs/status.md`, "Decisions"). Its SHA-256 is recorded in `docs/status.md`. Later changes go in "Changes" at the end, dated, never as a quiet edit above.

It covers the wider aim (`docs/wider_aim.md`). The Trump study keeps its own plan, `docs/analysis_plan.md`.

## Why this is fixed first

The owner asked to "keep iterating till you find something". Trying many models on the same data always finds something, by luck. So the trying happens on one part of the data, and the evidence comes only from parts the trying never touched. Every attempt is counted, and the count is reported with every result.

## The question

1. Does what was published about an S&P 500 company before a trading day predict how its stock does against the other stocks over the next 5 trading days?
2. Would a fixed rule that buys the model's top picks have beaten holding the index, after trading costs?

"Nothing found" is a result. It is reported with the sizes it rules out.

## Stocks, prices, timing

- **Stocks.** On each day, the companies in the S&P 500 that day (the membership table, task Q1). A company that later left the index stays in the past.
- **Prices.** Alpaca daily bars with splits and dividends adjusted, open and close. The index fund is SPY.
- **When a decision is made.** After the close of trading day t, using only items published at or before 16:00 New York on day t. An item with a date but no time counts as published at the end of that calendar day, so it is first usable the next trading day. A collected item also needs a first-seen time at or before the decision.
- **When the trade happens.** At the open of day t+1. The return of a stock bought on that decision runs from the open of t+1 to the open of t+1+h. Nothing between the decision and the next open is used.
- **Horizons.** h = 5 trading days is the main one. 1, 21 and 63 are shown beside it and carry no claim.
- **What is predicted.** The stock's return over the horizon less the average return of all members that day.

## The three periods

| Period | Days | Use |
|---|---|---|
| Development | 2016-01-04 to 2022-12-30 | fit models, try anything |
| Validation | 2023-01-03 to 2025-01-17 | compare attempts, choose one |
| Holdout | 2025-01-21 to 2026-12-18 | evidence only. Locked. |
| Forward | from 2026-12-21 | items collected live; the model is frozen before each day |

No model, word list, setting or threshold may be chosen with holdout or forward data. Fitting uses only days before the day being predicted. Rows are never shuffled across time.

A text source that does not reach a period cannot be judged there. The assignment's headlines end in 2020, so they can only teach a reader that is then applied to later text from another source.

## Inputs a model may use

Each is computed from what was known at the decision time.

- Items about the stock in the 1, 5 and 21 days before: how many, from which kind of source, and their text read by one of the readers below.
- Company events: 8-K filings and their item codes.
- Attention: counts of items; page views once approved.
- Market context: the stock's own past returns and volume, its sector fund, the index, volatility and rates.
- What people did: Congress trades and fund holdings, by the day they became public, once those sources are in.

Trump's posts are not an input until the Trump study's label file has its SHA-256 recorded. No price is ever joined to a Trump post by this work.

## Readers of text, simplest first

1. Counts only.
2. Words as inputs to a linear model, the words chosen on development data.
3. A small ready-made language model run on this computer.
4. A large language model.

A ready-made model may have read about the future of an old item. Readers 3 and 4 are judged only on items dated after the model's own training data ends; if that date is not published, only on the forward period.

## Baselines every model must beat

- Holding SPY.
- Holding every member in equal amounts.
- Picking the same number of stocks at random, 1,000 times: the band of luck.
- Rules with no text: the last 5 days' return reversed; the last 12 months' return without the latest month.
- The same model with its text inputs removed. Text counts only for what it adds over this.

## The trading rule of the pretend account

Fixed here so it cannot be tuned to the result.

- $500 at the start. Buying only, no borrowing, no selling short. Fractions of a share are allowed.
- Each trading day, one fifth of the account's value goes into the 10 stocks the model ranks highest that day, in equal amounts, bought at the next open and sold at the open 5 trading days later.
- Cost: 0.05% of the value of every purchase and every sale. Results are also shown at 0% and 0.10%.
- Compared with $500 in SPY and $500 spread equally over all members, with the same costs for the second.
- The run over the past covers validation (for choosing) and the holdout (for evidence). The forward run adds one line per trading day to a tracked ledger and never rewrites a past line.

## What counts as evidence

Measured on the holdout, for the one model chosen on validation:

1. **Ranking.** Each day, the rank correlation between the model's scores and the 5-day returns that followed. Its average must be above zero, with a 95% interval from resampling blocks of 10 trading days that leaves zero out.
2. **The account.** After costs it ends above both SPY and the equal-weight holding, and above 95% of the random pickers.
3. **Text.** The model beats its own no-text version on measure 1.

All three, or the result is "not shown". Each look at the holdout divides the 5% by the number of looks so far: the second look needs 2.5%, the third 1.7%. At most five looks under this plan; each is logged before it is run with the model it tests.

Then the forward run has to agree: the account above both holdings after at least 60 trading days, which is still weak evidence and is said so.

**What the holdout can show.** It has about 480 trading days. A rule whose yearly gain is 1.5 times its yearly swing would show; one half as good would look the same as luck. A weaker real effect will be reported as "cannot tell".

## The record

- **Run log.** `stockwatch/model_runs.csv`, tracked: one line per attempt with its date, inputs, reader, model, settings, the period it was scored on and its scores. A run that is not logged did not happen.
- **Holdout log.** `stockwatch/holdout_reads.csv`, tracked: who, when, which model, why. Code that reads holdout returns refuses unless the read is in the log.
- **Standups.** `docs/standups/YYYY-MM-DD.md`, short, with charts: what was tried, the count of attempts, the best on validation against every baseline, what is ruled out, the looks at the holdout so far, the account's curve.

## Storage

Everything under `data/` stays below 20 GB (owner, 2026-12-19). Budget: prices 0.5 GB, filings and their text 6 GB, news 4 GB, the rest spare. Every download checks the total first.

## Known limits, accepted now

- The membership table is kept by hand by a third party. It is checked against a second list, not proven.
- Free news text for the past is thin (`docs/wider_aim.md`, section 3). The first models rest on companies' own filings and on prices.
- Buying at the open at the bar's open price is an assumption; a real order would get a nearby price. The cost figure stands in for that.
- The people who build the models have seen general market history up to today. Only the forward run is free of that.

## Changes

2026-12-19, the same day, before any return was computed and before any price reached the code. Details the plan left open, fixed while writing and reviewing `stockwatch/account.py` and `stockwatch/holdout.py`. A fresh reviewer found items 4, 6, 7, 8 and 10. This file's SHA-256 before the entry was `21ce7afe336adf482d3ed39a54f22c26a4429c644efe5fe75815ec8e4a62ec8c`.

1. **Sleeves.** The account is five sleeves of $100. Each trading day one sleeve, in turn, sells what it holds at the open and buys that day's ten at the same open with its own money. "One fifth of the account" is exact at the start and drifts after.
2. **What can be bought.** A stock that is a member on the decision day, has a score, and has an open on the buying day. An order for a stock that does not open would not fill, so the pick passes to the next name. With fewer than ten such stocks the sleeve buys those there are in equal amounts, and stays in cash with none.
3. **The end of the data.** A purchase whose selling day is past the last day is valued on the last day, with no selling cost. The same for every holding it is compared with.
4. **A stock that stops trading.** With no open on a day it is valued at its last open. Once it has stopped for good it is valued at what a holder ended up with per share: the last close by default, or the value in a tracked table when the last close misstates it, as for a failed company. Every run reports how many of its sales used a carried price. Without this a failed company would keep its last price for ever, and rules that buy falling stocks would be flattered.
5. **The index fund pays no cost; the equal-weight holding is reset monthly.** It is bought once and brought back to equal amounts over the members at the first open of each month, paying the cost on what is traded. Resetting it every 5 days would load it with costs and make any model look better against it.
6. **The random pickers draw from every member that could be bought,** whether or not the model scored it, and follow items 1 to 4 with the same costs. Seed 2016.
7. **Equal scores.** Ties among the top scores are settled by a draw that depends only on the seed and the day, so a model with nothing to say holds a random basket, not the first names in the alphabet.
8. **The ranking measure counts silence as zero.** It uses the scored stocks that could be bought, and the return from the buying open to the selling open. A day with fewer than ten such stocks, or with every score equal, counts as 0. Otherwise a model would be judged only on the days it chose to speak.
9. **Text against no text** (measure 3): the daily difference between the two models' rank correlations, with the same block interval; text counts when the interval leaves zero out.
10. **Looks.** A look at the holdout is for one named run: its three measures, however often they are worked out. The level of each interval and of the pickers' bar follows the number of looks (95%, 97.5%, 98.3%, 98.75%, 99%). The lock takes prices only; a table of returns is never stored and then cut, because its last rows hold later prices. For the same reason a model fitted up to a day uses only purchases whose selling day is on or before it.
11. **The forward run** has to read every price to compute its inputs. It is one frozen command that only adds lines to the ledger. It is logged once as a look of kind "forward" and is not one of the five.
12. **A limit of the interval.** With a score that barely changes from day to day, an interval that should wrongly leave zero out 2.5% of the time on one side did so 3.9% of the time in the reviewer's simulation. Longer blocks did not help. A result that only just clears the bar is therefore reported as borderline.

2026-12-19, later the same day. Details settled while the model table and the run command were written and reviewed, before any model was fitted. The first four runs of the two no-text rules had been made by then and are in the run log; they were repeated after the fixes. This file's SHA-256 before the entry was `a7556543dd88cd6b085ef7627a81e3c343dd3ed8477beba8aa979ec5f430ff11`.

13. **Development is scored from 2017-01-03.** The 12-month input needs 252 trading days of history, so no rule can act in 2016; scoring from 2016 would leave a rule in cash while the holdings it is compared with were invested. Fitting may use 2016.
14. **Spin-offs.** The adjusted bars show some spin-offs as losses to the holder. For every spin-off and split in the tracked table of corporate actions, by rule and whatever its size, the move from the last close into that day's open is taken out of the prices. The volume input is left missing while its window crosses such a day, because the bars rescale volume at some of them. This also removes the true overnight move on those days, a real gain or loss on about 130 company-days.
15. **A series negative on every bar** (an adjustment gone wrong) has its sign turned; its ratios are unchanged. A series negative on some bars only stops the build.
16. **A failure's value** from the tracked table applies only when the company's last bar is the day the table names, judged on the very days the account is run on. A company that only pauses at the end of a period keeps its last close.
17. **A new share series** under an old company key (after a bankruptcy, or a reused ticker) may not start within 30 trading days after the company was a member; the build stops if one does. None does today.
18. **Scores of non-members are dropped before a model is scored,** so a model can never buy what the random pickers cannot.
19. **The forward look is logged once,** and the code refuses a second.

2026-12-19, the evening. Settled after Rounds 1 and 2a (18 runs in the log, none on the holdout), before any text model was run. This file's SHA-256 before the entry was `64e1dcb80a1a3230b3d9396ac33e03e9dbde7fa5aa86ccf0994539ebc6203ad1`.

20. **A screen inside development.** Three ideas in a row gained on the days they were fitted on and not on validation. From here a new idea is first fitted on 2017-01-03 to 2020-12-31 and scored on 2021-01-04 to 2022-12-30, both inside development, and goes to validation only if it is worth a run there. A screen run is logged as a development run whose note says it is a screen. The five models tried so far were put through it afterwards: it would not have called validation (counts of filings added +0.005 to the daily rank correlation on the screen and -0.002 on validation), so a screen result is a reason to try or not, never evidence.
21. **How text is read.** A release is scored only by a reader fitted on releases whose 5-day outcome was known at the reader's cut day. The cuts are the last trading day of each year from 2016 and the last day of development; the reader of development's last day reads all of validation. Its words and its penalty are chosen with nothing after the last cut used. A release with no saved text and no recorded reason stops the run.
22. **What goes to the holdout.** The one model chosen on validation is a recipe: its inputs, its reader and every setting, as logged. For its look at the holdout the recipe is fitted once more on every day up to 2025-01-17, with one more reader cut on that day, and nothing in it is changed. The no-text version it is compared with is refitted the same way.
23. **Industry.** The industry of a company is the SEC's code for it today, used for every past day: a label from the future, the same in every period, that says nothing about what a price did.

2026-12-19, later that evening, before any forward day and before any look at the holdout. This file's SHA-256 before the entry was `c256f837871d7263a7e9f2e173bcb7e3d35064d1f81f52a219fed519936d56a2`.

24. **More than one forward ledger.** Items 11 and 19 allowed one forward run. A model frozen before its first forward day cannot have been fitted to that day, so several frozen models, five at most, may each keep a ledger, and none of them spoils another: each is frozen once (its recipe and its weights, fitted on days up to 2025-01-17, in a tracked file), logged once as a look of kind "forward" before its first day, and from then on only adds lines. A ledger may start before its model has had a look at the holdout; it shows the owner a pretend account from day one and is evidence only as far as "What counts as evidence" says. How many ledgers are running is reported with any of their results. A ledger's look opens every price to the ledger's own command and to nothing else: the code refuses to score the holdout through it.
25. **A forward line** is written after a trading day's close from that day's price file: the twenty names the frozen model ranks highest (the first ten that open the next day are bought, so an order that cannot fill passes to the next name), and what $500 is worth at that day's open in the account, the index fund and the equal-weight holding, all three started at the ledger's first day. A held stock with no bar is worth its last open, on the day and ever after, because whether it has stopped for good cannot be known on the day. A day missed is caught up in order from a later price file cut off at that day; the line names the file it came from, since the membership and corporate-action tables may have changed by then. A line is never rewritten; if an old line is more than 1% from what the current prices give, the step stops.

2026-12-19, at night, before any forward day and before any look at the holdout. This file's SHA-256 before the entry was `42c889133090806c2e87625badb5b693b9dcc7931cb64d5f4828785afcc5bbf2`.

26. **A series negative only up to a spin-off.** Item 15 turned the sign of a series negative on every bar and stopped at any other. International Paper's bars are negative on every day before its spin-off of 2026-12-07 and positive from it on, which stopped the table as soon as those days were in it. Now a series negative on every bar before a spin-off or split listed in the corporate-actions table, and on none from that day on, has its negative bars turned; the move into that day is taken out by item 14 like any other. Cut before the action the series is negative throughout, so the backtest's table is the same as before. Turning the sign is right only if the fault is a negative factor; were it a constant taken off, the turned series would fall when the stock rose. So a turned series whose daily moves before the holdout go against the index fund's (correlation below -0.2 over 60 days or more) stops the build. International Paper's go with it (+0.65 on development). Found by reading signs and dates of the locked period, not prices.
