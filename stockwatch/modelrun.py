"""Score one set of model scores on one period and write it into the run log (docs/model_plan.md).

``evaluate`` gives every number the plan asks for on a period: the daily rank correlation with
its interval, and the account's last value beside the index fund's, the equal-weight holding's
and the random pickers'. ``record`` adds the attempt to stockwatch/model_runs.csv. A run that
is not recorded did not happen.
"""
import numpy as np
import pandas as pd

from stockwatch import account, holdout, modeltable

# the days a model is scored on. Development is scored from the first day every price input
# exists (252 trading days of history), so no rule sits in cash while the benchmarks are invested.
PERIODS = {"development": ("2017-01-03", "2022-12-30"),
           "validation": ("2023-01-03", "2025-01-17"),
           "holdout": ("2025-01-21", "2026-12-18")}
# A screen inside development (plan, "Changes" 20): a model fitted to SCREEN_FIT_END is scored on the rest of
# development before it may spend a run on validation. Logged as a development run.
SCREEN = "screen"
SCREEN_FIT_END = "2020-12-31"
PERIODS[SCREEN] = ("2021-01-04", PERIODS["development"][1])
# the level of the interval and of the pickers' bar at each look at the holdout (plan, "Changes" 10)
LOOK_LEVELS = {0: 0.95, 1: 0.95, 2: 0.975, 3: 0.983, 4: 0.9875, 5: 0.99}


def window(table: dict, period: str) -> dict:
    """The table's frames cut to the days of ``period``. Inputs are worked out before the cut,
    so the first days of a period still see their history."""
    start, end = PERIODS[period]
    cut = {name: table[name].loc[start:end] for name in ("opens", "closes", "volume", "market", "members")}
    if cut["opens"].empty or cut["opens"].index[-1] < pd.Timestamp(end):
        raise ValueError(f"the table does not reach the end of the {period} period: was it released for it?")
    # judged on the slice itself: a company's bars may end inside it, or only pause at its end
    cut["terminal"] = modeltable.terminal_values(cut["closes"], table["terminal_table"])
    return cut


def evaluate(table: dict, scores: pd.DataFrame, period: str, n: int = account.PICKERS,
             looks_path=holdout.LOOKS_PATH) -> dict:
    """Every measure of the plan for ``scores`` on ``period``.

    ``scores`` has the table's days and companies; it is cut to the period here. On the
    holdout the table must have been released for a look of the holdout kind; which look it is
    in the log (the first, the second...) sets the level.
    """
    looks = holdout.holdout_number(table.get("look"), looks_path) if period == "holdout" else 0
    frames = window(table, period)
    opens, members, terminal = frames["opens"], frames["members"], frames["terminal"]
    scores = scores.loc[opens.index[0]:opens.index[-1]].where(members)      # only members are ever bought
    level = LOOK_LEVELS[looks]
    picks = account.top_picks(scores, opens)
    curve = account.run(picks, opens, terminal=terminal)
    spy = account.hold_one(frames["market"], frames["market"].columns[0])
    equal = account.equal_weight(members, opens, terminal=terminal)
    luck = account.pickers(account.tradable(members, opens), opens, n=n, terminal=terminal)
    daily = account.rank_correlation(scores, opens, terminal=terminal)
    mean, low, high = account.block_interval(daily, level=level)
    bought, carried = account.carried_sales(picks, opens)
    return {"period": period, "days": len(opens), "level": level,
            "rank_correlation": mean, "rank_low": low, "rank_high": high,
            "account": float(curve.iloc[-1]), "spy": float(spy.iloc[-1]), "equal_weight": float(equal.iloc[-1]),
            "pickers_bar": float(np.percentile(luck, level * 100)), "pickers_median": float(np.median(luck)),
            "beats_pickers": float((curve.iloc[-1] > luck).mean()),
            "bought": bought, "carried": carried,
            "curves": pd.DataFrame({"account": curve, "spy": spy, "equal_weight": equal}),
            "pickers": luck, "daily": daily}


def record(run: str, result: dict, inputs: str, reader: str, model: str, settings: str = "", note: str = "",
           look: str = "", path=holdout.RUNS_PATH, looks_path=holdout.LOOKS_PATH) -> None:
    """Add the attempt to the run log, numbers rounded as they are shown."""
    carried = f"{result['carried']} of {result['bought']} sales at a carried price"
    period = result["period"]
    if period == SCREEN:
        period = "development"
        note = "; ".join(part for part in (f"screen: fitted to {SCREEN_FIT_END}, scored {' to '.join(PERIODS[SCREEN])}", note) if part)
    holdout.log_run({"run": run, "period": period, "look": look, "inputs": inputs, "reader": reader,
                     "model": model, "settings": settings, "days": str(result["days"]),
                     "rank_correlation": f"{result['rank_correlation']:.5f}",
                     "rank_low": f"{result['rank_low']:.5f}", "rank_high": f"{result['rank_high']:.5f}",
                     "account": f"{result['account']:.2f}", "spy": f"{result['spy']:.2f}",
                     "equal_weight": f"{result['equal_weight']:.2f}", "pickers_95": f"{result['pickers_bar']:.2f}",
                     "note": "; ".join(part for part in (note, carried, f"level {result['level']}") if part)},
                    path=path, looks_path=looks_path)


D = "2026-12-18"        # the last day of the price file in use


def load_table(look: str | None = None, run: str | None = None, day: str = D) -> dict:
    """The model table from the real files of ``day``, cut before the holdout unless a look is logged for ``run``."""
    from stockwatch import corporate_actions, model_prices, sp500

    path = sp500.MODEL_DIR / f"prices_daily_{day}.csv"
    # the daily collector writes the file compressed; pandas reads either the same way
    prices = modeltable.load_prices(path if path.exists() else path.with_name(path.name + ".gz"))
    if pd.Timestamp(day) > pd.Timestamp(D):
        from stockwatch import collect      # a later day: the tracked company table carried to it by the collector

        companies = collect.companies(day)
    else:
        companies = model_prices.load_companies()
    calendar = pd.DatetimeIndex(sorted(prices.loc[prices["company"] == modeltable.MARKET, "date"]))
    days = model_prices.company_days(companies, sp500.membership(day), calendar)
    return modeltable.build(prices, days, corporate_actions.load_actions(companies), modeltable.load_terminal(), look, run)


def _rounds(table: dict, rules: dict, logged: dict, prefix: str, folder, against: str | None = None,
            runs_path=None, periods: tuple = ("development", "validation")) -> list:
    """Score ``rules`` (name -> scores) on each of ``periods``, draw both charts for each
    period as ``<prefix>_<period>_*.png`` and log the rules named in ``logged``
    (name -> the run's name before the period, and ``record``'s other words).

    ``against`` names the rule each logged rule is set beside, day by day (plan, "Changes" 9):
    the mean difference of their daily rank correlations with its interval goes into the note.
    """
    from pathlib import Path

    from stockwatch import charts

    names = {f"{words['run']}-{period}" for words in logged.values() for period in periods}
    repeated = names & set(pd.read_csv(runs_path or holdout.RUNS_PATH, dtype=str)["run"])
    if repeated:        # said before any chart is drawn over
        raise ValueError(f"already in the run log: {sorted(repeated)}. A rerun is a new attempt and takes a new name")
    lines = []
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for period in periods:
        results = {name: evaluate(table, scores, period) for name, scores in rules.items()}
        first = next(iter(results.values()))
        series = {"S&P 500 fund": first["curves"]["spy"], "Equal weight": first["curves"]["equal_weight"]}
        series.update({name: result["curves"]["account"] for name, result in results.items()})
        span = f"{PERIODS[period][0]} to {PERIODS[period][1]}"
        charts.curves(series, folder / f"{prefix}_{period}_curves.png", f"$500 over the {period} period",
                      f"{span}. Each rule buys its top 10 members a day and holds 5 days, 0.05% cost a trade.")
        # the holdings and what this round adds: a rule shown only for comparison stays off, as two can end level
        marks = {name: float(values.iloc[-1]) for name, values in series.items() if name not in rules or name in logged}
        charts.luck(first["pickers"], marks, first["level"],
                    folder / f"{prefix}_{period}_luck.png", f"Where each ended among {len(first['pickers']):,} random pickers",
                    f"{span}. A random picker buys 10 members at random each day, same rule and costs.")
        for name, result in results.items():
            beside = ""
            if against and name in logged and name != against:
                mean, low, high = account.block_interval(result["daily"] - results[against]["daily"], level=result["level"])
                beside = f"less {against}, daily rank correlation: {mean:+.5f} [{low:+.5f}, {high:+.5f}]"
            if name in logged:
                words = dict(logged[name])
                notes = words.pop("notes", {})
                record(f"{words.pop('run')}-{period}", result,
                       note="; ".join(part for part in (notes.get(period, ""), beside) if part), **words)
            lines.append(f"{period} {name}: rank {result['rank_correlation']:+.4f} [{result['rank_low']:+.4f}, "
                         f"{result['rank_high']:+.4f}]; account {result['account']:.2f}; spy {result['spy']:.2f}; "
                         f"equal {result['equal_weight']:.2f}; pickers median {result['pickers_median']:.2f}, "
                         f"bar {result['pickers_bar']:.2f}; beats {result['beats_pickers']:.1%} of pickers; "
                         f"{result['carried']} of {result['bought']} sales carried" + (f"; {beside}" if beside else ""))
    return lines


def round0(folder) -> list:
    """Round 0 (docs/runbooks/stage6_model_table.md): no model, only what there is to beat."""
    table = load_table()
    rules = {"Reversal": modeltable.reversal(table), "Momentum": modeltable.momentum(table)}
    note = {period: "after the model table's review" for period in PERIODS}
    logged = {name: {"run": f"round0b-{name.lower()}", "inputs": "prices", "reader": "none",
                     "model": f"rule: {name.lower()}", "notes": note} for name in rules}
    return [f"overnight moves taken out: {table['overnight_zeroed']}; companies: {table['opens'].shape[1]}; "
            f"sign turned: {table['sign_turned']}"] + _rounds(table, rules, logged, "round0", folder)


def round1(folder) -> list:
    """Round 1, first half: least squares on the six price inputs, fitted on development.

    The development score is of the very days the weights were fitted on, so it flatters the
    model; only the validation score is a prediction.
    """
    from stockwatch import linear

    table = load_table()
    start, end = PERIODS["development"]
    weights = linear.fit(table, table["inputs"], start, end)
    rules = {"Price model": linear.predict(table["inputs"], table["members"], weights),
             "Reversal": modeltable.reversal(table), "Momentum": modeltable.momentum(table)}
    settings = " ".join(f"{name}={weight:+.4f}" for name, weight in weights.items())
    logged = {"Price model": {"run": "round1-prices", "inputs": "prices", "reader": "none",
                              "model": "least squares on ranked inputs, fitted on development", "settings": settings,
                              "notes": {"development": "scored on the days it was fitted on: not a prediction"}}}
    return [f"weights: {settings}"] + _rounds(table, rules, logged, "round1", folder)


EARNINGS = "2.02"               # the 8-K item "Results of Operations": an earnings release


def filing_inputs(table: dict, filings: pd.DataFrame, coverage: pd.DataFrame) -> tuple:
    """Inputs from every company's 8-Ks: counts of all filings and of earnings releases over 1,
    5 and 21 days, and (second dict) the stock's move on its earnings days over 5, 21 and 63.

    ``filings`` has ``company``, ``accession``, ``items`` (the codes, comma separated) and
    ``accepted_utc``; ``coverage`` has ``company``, ``from`` and ``to``, the days the company's
    filings are complete for. Outside them an input is missing, not zero.
    """
    from stockwatch import iteminputs

    like = table["opens"]
    covered = iteminputs.covered_days(like, coverage)
    items = pd.DataFrame({"published_utc": filings["accepted_utc"], "item_id": filings["accession"],
                          "first_seen_utc": pd.Series(pd.NaT, index=filings.index, dtype="datetime64[us, UTC]")})
    earnings = _codes(filings["items"]).map(lambda found: EARNINGS in found)
    counts = {**iteminputs.item_counts(items, filings["company"], like, "8k", covered),
              **iteminputs.item_counts(items[earnings], filings.loc[earnings, "company"], like, "earn", covered)}
    return counts, iteminputs.reactions(counts["n_earn_1"], table["inputs"]["ret_1"], table["members"], "earn")


def _codes(items: pd.Series) -> pd.Series:
    """Each filing's item codes as a list."""
    return items.map(lambda codes: [code.strip() for code in codes.split(",") if code.strip()])


def filing_codes(filings: pd.DataFrame, end: str, least: int = 500) -> list:
    """The 8-K item codes on at least ``least`` filings accepted before the close (16:00 New
    York) of day ``end``, most frequent first and equals in order of code: this text's words,
    chosen on the fitting period alone."""
    before = filings["accepted_utc"] < (pd.Timestamp(end) + pd.Timedelta(hours=16)).tz_localize("America/New_York")
    seen = _codes(filings.loc[before, "items"]).explode().value_counts().sort_index()
    return list(seen[seen >= least].sort_values(ascending=False, kind="stable").index)


def code_inputs(table: dict, filings: pd.DataFrame, coverage: pd.DataFrame, codes: list) -> dict:
    """``n_item<code>_<w>`` for each code: the company's 8-Ks carrying that item over 5 and 21 days."""
    from stockwatch import iteminputs

    like = table["opens"]
    covered = iteminputs.covered_days(like, coverage)
    items = pd.DataFrame({"published_utc": filings["accepted_utc"], "item_id": filings["accession"],
                          "first_seen_utc": pd.Series(pd.NaT, index=filings.index, dtype="datetime64[us, UTC]")})
    held = _codes(filings["items"])
    made = {}
    for code in codes:
        has = held.map(lambda found: code in found)
        made.update(iteminputs.item_counts(items[has], filings.loc[has, "company"], like, f"item{code}", covered, (5, 21)))
    return made


def load_filings() -> tuple:
    """Every company's 8-Ks and the days they are complete for (stockwatch/sp500_filings.py)."""
    from stockwatch import sp500_filings

    return sp500_filings.model_filings(D)


def round1b(folder) -> list:
    """Round 1, second half: the price model with counts of 8-K filings added, then with the
    stock's move on its earnings days as well. Fitted on development; the development scores
    are of the days fitted on and are not predictions."""
    from stockwatch import linear

    table = load_table()
    counts, moves = filing_inputs(table, *load_filings())
    start, end = PERIODS["development"]
    sets = {"Price model": table["inputs"], "Filing counts model": {**table["inputs"], **counts},
            "Earnings move model": {**table["inputs"], **counts, **moves}}
    rules, logged, lines = {}, {}, []
    for name, inputs in sets.items():
        weights = linear.fit(table, inputs, start, end)
        rules[name] = linear.predict(inputs, table["members"], weights)
        settings = " ".join(f"{key}={weight:+.4f}" for key, weight in weights.items())
        lines.append(f"{name} weights: {settings}")
        if name != "Price model":           # logged in round1
            logged[name] = {"run": "round1b-" + name.lower().replace(" model", "").replace(" ", "-"),
                            "inputs": "prices, 8-K filings", "reader": "counts",
                            "model": "least squares on ranked inputs, fitted on development", "settings": settings,
                            "notes": {"development": "scored on the days it was fitted on: not a prediction"}}
    return lines + _rounds(table, rules, logged, "round1b", folder, against="Price model")


FITTED = "scored on the days it was fitted on: not a prediction"


def _fit_round(table: dict, models: dict, prefix: str, folder, screen: bool = False) -> list:
    """Fit each of ``models`` on development by ``linear.fit``, score all on development and
    validation, and log those that name a ``run``, each set beside the first model.

    With ``screen`` the models are fitted to ``SCREEN_FIT_END`` and scored on the rest of
    development only: validation is not touched.

    A model is a dict: ``inputs``; optionally ``plain``, ``groups`` and ``level`` for ``linear``; optionally
    ``kind`` "trees" for boosted trees on the same rows; and, to be logged, ``run`` with
    ``said`` (its inputs in words), ``reader`` and ``model``.
    """
    from stockwatch import linear, trees

    start, end = PERIODS["development"]
    periods = ("development", "validation")
    if screen:
        first, last = (pd.Timestamp(day) for day in PERIODS[SCREEN])
        if not (pd.Timestamp(start) < pd.Timestamp(SCREEN_FIT_END) < first <= last <= pd.Timestamp(end)):
            raise ValueError("the screen is fitted and then scored inside development, in that order")
        end, periods, prefix = SCREEN_FIT_END, (SCREEN,), f"{prefix}_screen"
    rules, logged, lines = {}, {}, []
    for name, model in models.items():
        extra = {key: model[key] for key in ("plain", "groups", "level") if key in model}
        if model.get("kind") == "trees":
            fitted = trees.fit(table, model["inputs"], start, end, **extra)
            rules[name] = trees.predict(model["inputs"], table["members"], fitted, **extra)
            settings = " ".join(f"{key}={value}" for key, value in trees.SETTINGS.items())
        else:
            weights = linear.fit(table, model["inputs"], start, end, **extra)
            rules[name] = linear.predict(model["inputs"], table["members"], weights, **extra)
            settings = " ".join(f"{key}={weight:+.4f}" for key, weight in weights.items())
        lines.append(f"{name} weights: {settings}")
        if "run" in model:
            logged[name] = {"run": model["run"], "inputs": model["said"], "reader": model["reader"], "model": model["model"],
                            "settings": "; ".join(part for part in (model.get("settings", ""), settings) if part),
                            "notes": {"development": FITTED}}
    return lines + _rounds(table, rules, logged, prefix, folder, against=next(iter(models)), periods=periods)


def load_groups() -> pd.Series:
    """Each company's industry group (stockwatch/sp500_industries.csv)."""
    from stockwatch import sp500_industries

    return sp500_industries.load_industries().set_index("company")["group"]


def round1c(folder) -> list:
    """Round 1, third part: the price model with each input ranked among the stock's own
    industry, so "it fell" means "it fell more than its like"."""
    table = load_table()
    models = {"Price model": {"inputs": table["inputs"]},
              "Industry price model": {"inputs": table["inputs"], "groups": load_groups(), "run": "round1c-industry-prices",
                                       "said": "prices, SIC industry groups", "reader": "none",
                                       "model": "least squares on inputs ranked within industry, fitted on development"}}
    return _fit_round(table, models, "round1c", folder)


def round1d(folder, screen: bool = False) -> list:
    """Round 1, fourth part: boosted trees on the six price inputs, which may find what one
    weight per input cannot. Settings fixed in ``trees.SETTINGS``, not tuned."""
    table = load_table()
    end = SCREEN_FIT_END if screen else "development"
    models = {"Price model": {"inputs": table["inputs"]},
              "Tree price model": {"inputs": table["inputs"], "kind": "trees", "run": "round1d-tree-prices", "said": "prices",
                                   "reader": "none", "model": f"boosted trees on ranked inputs, fitted {'to' if screen else 'on'} {end}"}}
    return _fit_round(table, models, "round1d", folder, screen=screen)


def round1r(folder, screen: bool = False) -> list:
    """The price model again after the price table was revised (ten spin-off days added to the
    corporate-actions table on 2026-12-19, commit 9e25d6e), so the log shows how far its
    figures moved. The same recipe as round1; not a new idea."""
    table = load_table()
    end = "to " + SCREEN_FIT_END if screen else "on development"
    models = {"Price model": {"inputs": table["inputs"], "run": "round1r-prices", "said": "prices", "reader": "none",
                              "model": f"least squares on ranked inputs, fitted {end}",
                              "settings": f"revision of round1-prices: {table['overnight_zeroed']} overnight moves taken out, not 133"}}
    return _fit_round(table, models, "round1r", folder, screen=screen)


def load_stress(table: dict) -> pd.DataFrame:
    """How high the VIX stood going into each day of the table, the same for every company
    (``modeltable.stress``), from the newest saved VIX file. Only days of the table are read."""
    from stockwatch import context

    paths = sorted((context.RAW_DIR / "cboe").glob("VIX_History_*.csv"))
    if not paths:
        raise FileNotFoundError("no saved VIX file: run python -m stockwatch.context")
    level = modeltable.stress(table["opens"].index, context.load_vix(paths[-1]))
    if level.loc[PERIODS["development"][0]:].isna().any():
        raise ValueError("the VIX's standing is missing on a day a model is fitted or scored on")
    return pd.DataFrame({company: level for company in table["opens"].columns})


def round1e(folder, screen: bool = False) -> list:
    """Round 1, fifth part: three more ideas from prices, each beside the price model. The
    night's and the day's moves apart; how far the close is from its one-year high; and boosted
    trees that are also told how high the market's fear gauge stood."""
    table = load_table()
    more = table["more_inputs"]
    fitted = f"fitted {'to ' + SCREEN_FIT_END if screen else 'on development'}"
    nights = {name: more[name] for name in ("night_1", "day_1", "night_21", "day_21")}
    models = {
        "Price model": {"inputs": table["inputs"]},
        "Night and day model": {"inputs": {**table["inputs"], **nights}, "run": "round1e-night-day", "said": "prices (opens and closes)",
                                "reader": "none", "model": "least squares on ranked inputs, " + fitted},
        "Year-high model": {"inputs": {**table["inputs"], "high_252": more["high_252"]}, "run": "round1e-year-high",
                            "said": "prices", "reader": "none", "model": "least squares on ranked inputs, " + fitted},
        "Stress tree model": {"inputs": {**table["inputs"], "stress": load_stress(table)}, "level": ("stress",), "kind": "trees",
                              "run": "round1e-stress-trees", "said": "prices, VIX", "reader": "none",
                              "model": "boosted trees on ranked inputs and the VIX's standing, " + fitted},
    }
    return _fit_round(table, models, "round1e", folder, screen=screen)


def round2a(folder) -> list:
    """Round 2, first part: the item codes of 8-Ks as words. The codes are those on at least
    500 filings up to the end of development; each gives a count over 5 and 21 days."""
    table = load_table()
    filings, coverage = load_filings()
    codes = filing_codes(filings, PERIODS["development"][1])
    models = {"Price model": {"inputs": table["inputs"]},
              "Filing items model": {"inputs": {**table["inputs"], **code_inputs(table, filings, coverage, codes)},
                                     "run": "round2a-filing-items", "said": "prices, 8-K item codes",
                                     "reader": "words: 8-K item codes on 500 or more filings by the end of development",
                                     "model": "least squares on ranked inputs, fitted on development",
                                     "settings": "codes " + ",".join(codes)}}
    return [f"codes: {codes}"] + _fit_round(table, models, "round2a", folder)


def screen(folder) -> list:
    """The models of Rounds 1 and 2a through the screen: fitted to ``SCREEN_FIT_END``, scored on
    the rest of development. Shows whether the screen would have told what validation told."""
    table = load_table()
    filings, coverage = load_filings()
    counts, moves = filing_inputs(table, filings, coverage)
    codes = filing_codes(filings, SCREEN_FIT_END)
    fitted = "least squares on ranked inputs, fitted to " + SCREEN_FIT_END
    models = {
        "Price model": {"inputs": table["inputs"], "run": "round1-prices", "said": "prices", "reader": "none", "model": fitted},
        "Filing counts model": {"inputs": {**table["inputs"], **counts}, "run": "round1b-filing-counts",
                                "said": "prices, 8-K filings", "reader": "counts", "model": fitted},
        "Earnings move model": {"inputs": {**table["inputs"], **counts, **moves}, "run": "round1b-earnings-move",
                                "said": "prices, 8-K filings", "reader": "counts", "model": fitted},
        "Industry price model": {"inputs": table["inputs"], "groups": load_groups(), "run": "round1c-industry-prices",
                                 "said": "prices, SIC industry groups", "reader": "none",
                                 "model": "least squares on inputs ranked within industry, fitted to " + SCREEN_FIT_END},
        "Filing items model": {"inputs": {**table["inputs"], **code_inputs(table, filings, coverage, codes)},
                               "run": "round2a-filing-items", "said": "prices, 8-K item codes",
                               "reader": "words: 8-K item codes on 500 or more filings by " + SCREEN_FIT_END,
                               "model": fitted, "settings": "codes " + ",".join(codes)},
    }
    return [f"codes: {codes}"] + _fit_round(table, models, "round1", folder, screen=True)


# a reader is refitted after each of these days; the last is the end of development, so one reader reads validation
CUTS = ("2016-12-30", "2017-12-29", "2018-12-31", "2019-12-31", "2020-12-31", "2021-12-31", PERIODS["development"][1])
PENALTIES = (0.0003, 0.001, 0.003, 0.01, 0.03, 0.1)
VOCABULARY = {"least": 0.02, "most": 0.9, "top": 3000}


def load_releases(until) -> tuple:
    """Every earnings release accepted up to the end of day ``until`` with its saved text
    (company, accession, accepted_utc, text), and the filings' coverage.

    A release whose filing has no usable exhibit (no exhibit, not text, gone from the SEC) is
    left out, like one never made. Any other release without text stops the load: a download
    that has not reached ``until`` would otherwise read as years in which nobody reported.
    """
    from stockwatch import sp500

    filings, coverage = load_filings()
    text = pd.read_parquet(sp500.MODEL_DIR / f"earnings_text_{D}.parquet", columns=["accession", "text"])
    state = pd.read_csv(sp500.MODEL_DIR / f"q4_status_{D}.csv", dtype=str, keep_default_na=False)
    explained = set(text["accession"]) | set(state.loc[state["status"].isin(["no_exhibit", "not_text"]), "accession"])
    done = sp500.MODEL_DIR / f"q4_downloads_{D}.csv"       # written when a download run ends: it alone knows a page is gone
    if done.exists():
        gone = pd.read_csv(done, dtype=str, keep_default_na=False)
        explained |= set(gone.loc[gone["status"] == "missing", "accession"])
    last = (pd.Timestamp(until) + pd.Timedelta(days=1)).tz_localize("America/New_York")
    earnings = filings[(filings["form"] == "8-K") & _codes(filings["items"]).map(lambda found: EARNINGS in found)
                       & (filings["accepted_utc"] < last)]
    unread = set(earnings["accession"]) - explained
    if unread:
        raise ValueError(f"{len(unread)} earnings releases up to {pd.Timestamp(until):%Y-%m-%d} have neither text nor a "
                         f"recorded reason: let `sec_exhibits download {D}` get that far, then rerun `sec_exhibits text {D}`")
    return earnings.merge(text, on="accession")[["company", "accession", "accepted_utc", "text"]], coverage


def choose_penalty(table: dict, decided: pd.DataFrame, cuts: tuple, penalties: tuple, **choice) -> tuple:
    """(penalty, lines): the penalty whose scores best rank the releases decided up to the last
    cut, each scored by a reader fitted at an earlier cut. Uses nothing after the last cut."""
    from stockwatch import releases

    outcome = releases.outcomes(table, decided, cuts[-1])
    found, lines = {}, []
    for penalty in penalties:
        scores, _ = releases.read(table, decided, cuts[:-1], penalty, **choice)
        both = scores.notna() & outcome.notna()
        if both.sum() < 2:
            raise ValueError("no release has both a score and an outcome before the last cut")
        found[penalty] = float(scores[both].rank().corr(outcome[both].rank()))
        if np.isnan(found[penalty]):
            raise ValueError(f"penalty {penalty} gives every release the same score")
        lines.append(f"penalty {penalty}: rank correlation of score and outcome {found[penalty]:+.4f} on {int(both.sum())} releases")
    return max(found, key=found.get), lines


def round2b(folder, screen: bool = False) -> list:
    """Round 2, second part: the words of earnings releases. Each release is scored by a ridge
    reader fitted on earlier releases whose outcome was known; the latest score, carried 5, 21
    and 63 days, joins the price inputs. The penalty is chosen on development alone.

    With ``screen`` everything stops at ``SCREEN_FIT_END``: the cuts, the penalty's choice and
    the fit; the rest of development is scored and validation is not touched.
    """
    from stockwatch import iteminputs, releases

    end = SCREEN_FIT_END if screen else PERIODS["development"][1]
    cuts = tuple(cut for cut in CUTS if pd.Timestamp(cut) <= pd.Timestamp(end))
    if not cuts or pd.Timestamp(cuts[-1]) != pd.Timestamp(end):
        raise ValueError(f"the last cut must be {end}, the end of the fit: the penalty is chosen on outcomes up to it")
    table = load_table()
    # the screen reads nothing after development; the full round nothing after the table's last day
    frame, coverage = load_releases(PERIODS["development"][1] if screen else table["opens"].index[-1])
    decided = releases.decided(table, frame)
    penalty, lines = choose_penalty(table, decided, cuts, PENALTIES, **VOCABULARY)
    scores, started = releases.read(table, decided, cuts, penalty, **VOCABULARY)
    text = releases.inputs(table, decided, scores, iteminputs.covered_days(table["opens"], coverage), started)
    models = {"Price model": {"inputs": table["inputs"]},
              "Release words model": {"inputs": {**table["inputs"], **text}, "plain": tuple(text),
                                      "run": "round2b-release-words", "said": "prices, earnings releases",
                                      "reader": "words: ridge on earnings releases, refitted each year on earlier releases",
                                      "model": "least squares on ranked price inputs and plain text scores, fitted "
                                               + (f"to {end}" if screen else "on development"),
                                      "settings": f"penalty {penalty}; vocabulary {VOCABULARY}"}}
    lines.append(f"releases {len(decided)}, scored {int(scores.notna().sum())}, scoring starts after {started:%Y-%m-%d}, penalty {penalty}")
    return lines + _fit_round(table, models, "round2b", folder, screen=screen)


ROUNDS = {"round0": round0, "round1": round1, "round1b": round1b, "round1c": round1c, "round1d": round1d,
          "round1e": round1e, "round1r": round1r, "round2a": round2a, "round2b": round2b, "screen": screen}
SCREENED = {"round1d": round1d, "round1e": round1e, "round1r": round1r, "round2b": round2b}     # rounds that can be run through the screen first: `<round> screen`

def main(words: list) -> list:
    """The lines a round prints: ``<round>``, or ``<round> screen`` for a round that has a screen."""
    if len(words) == 1 and words[0] in ROUNDS:
        return ROUNDS[words[0]]("docs/standups/img")
    if len(words) == 2 and words[0] in SCREENED and words[1] == SCREEN:
        return SCREENED[words[0]]("docs/standups/img", screen=True)
    raise SystemExit(f"usage: python -m stockwatch.modelrun {'|'.join(ROUNDS)}, or {'|'.join(SCREENED)} screen")


if __name__ == "__main__":
    import sys

    print("\n".join(main(sys.argv[1:])))
