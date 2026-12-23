# p2p: scenario data → game matrices

| function in `setup.py` | does |
|---|---|
| `build_game` | matrices; market = pool or bilateral; `grid=None` leaves the feeder out |
| `load_grid` | feeder of a network (4 available) |
| `cost_components`, `evaluated_costs` | J_i split in 7 parts, sum |
| `injections`, `feeder_results` | P, Q injections; feeder check of a schedule |
| `aggregate_to_hour` | 30 min → 1 h |

- Active + reactive power (`data['reactive'] = False`: active only); device and line polygons with 8 sides, inner radius S_max · cos(π/8) = 0.924 · S_max
- Balance and clearing = 2 opposite inequalities, turned into equalities in `conic.py`
- EV floor 30 % winter / 20 % otherwise; BESS start = end
- Base load of the feeder is kept, prosumer demand comes on top (possible double count)
