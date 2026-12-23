# config.py — the scenario switch: network, population, market, price year.
# Results: <RESULTS>/<structure_name()>/results/<date>/.
#   structures_v2  current campaign (new weather + prices, same days in all networks)
#   structures     first campaign, Nov/Dec 2026: read only, do not write new runs into it

# ── Physical network ─────────────────────────────────────────────────────────
#   'ieee33' — IEEE 33-bus (pandapower case33bw), original reference
#   'lv3'    — SimBench LV rural3
#   'lv5'    — SimBench LV semi-urban5
#   'lv6'    — SimBench LV urban6

NETWORK_TOPOLOGY = 'ieee33'

SIMBENCH_CODES = {
    'lv1': '1-LV-rural1--0-no_sw',
    'lv2': '1-LV-rural2--0-no_sw',
    'lv3': '1-LV-rural3--0-no_sw',
    'lv4': '1-LV-semiurb4--0-no_sw',
    'lv5': '1-LV-semiurb5--0-no_sw',
    'lv6': '1-LV-urban6--0-no_sw',
}

# Networks with a prosumer population (populations/<module>.py).
NETWORKS = ('ieee33', 'lv3', 'lv5', 'lv6')

# ── Prosumer population ──────────────────────────────────────────────────────
#   4, 8, 16 or 32 in every network (nested: 4 ⊂ 8 ⊂ 16; same prosumers as IEEE33)

PROSUMER_SCENARIO = 4

POPULATION_SIZES = (4, 8, 16, 32)

# ── Trading graph ────────────────────────────────────────────────────────────
#   'pool'          — baseline: one net position per prosumer, sum over all = 0
#   'cyclic'        — ring over prosumer index order
#   'knn'           — k nearest neighbours by feeder distance (K_NEIGHBOURS)
#   'sparse_hetero' — sparse random graph with heterogeneous degrees
#                     (preferential attachment, mean degree SPARSE_MEAN_DEGREE)

TRADING_TOPOLOGY = 'pool'
K_NEIGHBOURS = 3
SPARSE_MEAN_DEGREE = 2.5
TRADING_SEED = 42

# ── Price profile ────────────────────────────────────────────────────────────
#   Year of the day-ahead prices (Fraunhofer ISE energy-charts.info, EPEX SPOT)
#   and of the year-specific retail markup / EEG feed-in tariff (pricing.py).
#   Load/PV profiles stay 2016 (SimBench); each 2016 analysis day is mapped to
#   a day of PRICE_YEAR (see PRICE_DAY_ALIGNMENT).
#     2016 — original reference (DE-AT-LU zone)
#     2020 — DE-LU zone, low prices (COVID year)
#     2024 — DE-LU zone, post-crisis, EEG levy abolished

PRICE_YEAR = 2016
PRICE_YEARS = (2016, 2020, 2024)

#   'weekday'  — nearest day of PRICE_YEAR with the same weekday (±3 days),
#                so weekday/weekend price shapes match the 2016 load profiles
#   'calendar' — same month and day (all three years are leap years)
PRICE_DAY_ALIGNMENT = 'weekday'

# ── Analysis days ────────────────────────────────────────────────────────────
#   Base days: 7th, 14th, 21st of every month of 2016 (36 days). structures_v2 uses the
#   same days in every network (paired comparison); the first campaign shifted them.

BASE_DAYS_OF_MONTH = (7, 14, 21)
import os as _os
RESULTS = _os.environ.get('P2P_RESULTS', 'structures_v2')
DATE_OFFSET_DAYS = ({'ieee33': 0, 'lv3': 1, 'lv5': 2, 'lv6': 3} if RESULTS == 'structures'
                    else {'ieee33': 0, 'lv3': 0, 'lv5': 0, 'lv6': 0})

# ── GNE analysis day (strategic_GNE_selection notebooks) ─────────────────────
#   GNE_DATE_INDEX picks one of the network's 36 analysis days:
#   3*(month-1) + k, k = 0/1/2 for the 1st/2nd/3rd base day of that month,
#   e.g. 16 = June, 2nd base day (ieee33 2016-06-14, lv3 2016-06-15).
#   GNE_DATE, if set, overrides the index with an explicit date; it must be
#   one of the network's analysis days (see gne_date()).

GNE_DATE_INDEX = 16
GNE_DATE = None

# ── Environment overrides (used by batch_sweep.py) ───────────────────────────
#   P2P_NETWORK, P2P_N, P2P_TRADING, P2P_K, P2P_PRICE_YEAR replace the values
#   above for one process, so a sweep can run many scenarios without editing
#   this file. Unset → the values above apply.

NETWORK_TOPOLOGY  = _os.environ.get('P2P_NETWORK', NETWORK_TOPOLOGY)
PROSUMER_SCENARIO = int(_os.environ.get('P2P_N', PROSUMER_SCENARIO))
TRADING_TOPOLOGY  = _os.environ.get('P2P_TRADING', TRADING_TOPOLOGY)
K_NEIGHBOURS      = int(_os.environ.get('P2P_K', K_NEIGHBOURS))
PRICE_YEAR        = int(_os.environ.get('P2P_PRICE_YEAR', PRICE_YEAR))
GNE_DATE_INDEX    = int(_os.environ.get('P2P_GNE_DATE_INDEX', GNE_DATE_INDEX))
GNE_DATE          = _os.environ.get('P2P_GNE_DATE', GNE_DATE)

# ── Lookahead ────────────────────────────────────────────────────────────────

LOOKAHEAD_H = 24
EVALUATION_H = 24


def trading_label(topology=None):
    """Short tag for the trading graph used in folder names."""
    topology = TRADING_TOPOLOGY if topology is None else topology
    if topology in ('pool', 'cyclic'):
        return topology
    if topology == 'knn':
        return f'knn{K_NEIGHBOURS}'
    if topology == 'sparse_hetero':
        return f'sparsehet{SPARSE_MEAN_DEGREE:g}s{TRADING_SEED}'
    raise ValueError(f"Unknown trading topology: {topology!r}")


def price_label(year=None):
    """Folder-name suffix of the price year: '' for 2016 (keeps existing folders)."""
    year = PRICE_YEAR if year is None else int(year)
    if year not in PRICE_YEARS:
        raise ValueError(f"Unknown price year: {year!r}. Options: {PRICE_YEARS}")
    if year == 2016:
        return ''
    suffix = f'_p{year}'
    if PRICE_DAY_ALIGNMENT != 'weekday':
        suffix += f'{PRICE_DAY_ALIGNMENT[:3]}'
    return suffix


def structure_name(network=None, n_prosumers=None, trading=None, price_year=None):
    """Folder name under structures/, e.g. 'ieee33_4_cyclic', 'lv5_16_knn3_p2024'."""
    network = NETWORK_TOPOLOGY if network is None else network
    n_prosumers = PROSUMER_SCENARIO if n_prosumers is None else n_prosumers
    return f'{network}_{n_prosumers}_{trading_label(trading)}{price_label(price_year)}'


def analysis_dates(network=None):
    """The 36 analysis days of a network, e.g. lv3 → 2016-01-08, 2016-01-15, ..."""
    network = NETWORK_TOPOLOGY if network is None else network
    shift = DATE_OFFSET_DAYS[network]
    return [f'2016-{m:02d}-{d + shift:02d}'
            for m in range(1, 13) for d in BASE_DAYS_OF_MONTH]


def gne_date(date=None, network=None):
    """Day analysed by the GNE notebooks: `date` > GNE_DATE > analysis_dates()[GNE_DATE_INDEX].

    Raises if the result is not one of the network's analysis days, so the GNE
    run always sits next to an existing batch_main.py result.
    """
    network = NETWORK_TOPOLOGY if network is None else network
    dates = analysis_dates(network)
    date = date or GNE_DATE or dates[GNE_DATE_INDEX]
    if date not in dates:
        raise ValueError(f"{date!r} is not an analysis day of {network!r} "
                         f"(offset +{DATE_OFFSET_DAYS[network]}): {dates[:3]} ...")
    return date
