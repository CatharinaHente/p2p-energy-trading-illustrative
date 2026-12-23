# populations

| file | content |
|---|---|
| `ieee33.py` | prosumers for N = 4, 8, 16, 32 (devices + bus) |
| `simbench_lv3/lv5/lv6.py` | bus mapping, 32 locations → SimBench load buses; drawn once 2026-11-26, fixed |
| `_simbench.py` | builds the LV populations from `ieee33.py` |

- Same prosumers in all 4 networks, only the bus differs
- 4 ⊂ 8 ⊂ 16; 32 is a separate set (no large office with workplace EV)

| N | PV owners / kWp | BESS / kWh | HP | EV |
|---|---|---|---|---|
| 4 | 3 / 50 | 3 / 45 | 2 | 2 |
| 8 | 6 / 83 | 6 / 77 | 3 | 4 |
| 16 | 11 / 136 | 11 / 153 | 6 | 7 |
| 32 | 19 / 198 | 20 / 254 | 11 | 12 |

N = 32 types: 7 Residential ++ (PV+BESS+HP+EV), 5 Residential -- (EV; 1 with BESS), 6 PV+BESS, 4 HP only, 4 no devices, 6 commercial (PV+BESS).

| network | buses | lines | length, km | base load, kW | line limit, MVA | kV |
|---|---|---|---|---|---|---|
| ieee33 | 33 | 32 | 32.0 | 3715 | 5.0 (set by hand) | 12.66 |
| lv3 rural | 128 | 127 | 2.35 | 331 | 0.187 | 0.4 |
| lv5 semi-urban | 110 | 109 | 1.79 | 409 | 0.247 | 0.4 |
| lv6 urban | 58 | 57 | 1.08 | 441 | 0.247 | 0.4 |

- LV line limit = smallest cable rating in the feeder, used for all lines
- LV transformer not modelled
- HP profile per prosumer: random draw, seed 42 (`scenarios.py`)
