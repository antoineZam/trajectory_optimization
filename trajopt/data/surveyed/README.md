# Surveyed circuits

Centerlines and track widths of eight library circuits, copied unmodified from
the [TUM racetrack-database](https://github.com/TUMFTM/racetrack-database)
(`tracks/`, commit `e59595d1f3573b30d1ded6a08984935b957688e0`, 2021-09-18).
They are distributed under the GNU LGPL v3, whose text is in `LICENSE`.

Each file holds one row per centerline point, every 5 m, in driving order:
`x_m, y_m, w_tr_right_m, w_tr_left_m`. The centerlines come from
OpenStreetMap, smoothed; the widths were extracted from satellite images. In
the authors' words, their quality varies with the source data.

| File | Library circuit |
|---|---|
| `IMS.csv` | `indianapolis_oval` |
| `Spielberg.csv` | `red_bull_ring` |
| `Monza.csv` | `monza` |
| `Spa.csv` | `spa_francorchamps` |
| `Silverstone.csv` | `silverstone` |
| `Hockenheim.csv` | `hockenheim` |
| `Budapest.csv` | `hungaroring` |
| `SaoPaulo.csv` | `interlagos` |

Two circuits of the database are left out, as their layouts are no longer
raced: `Catalunya.csv` keeps the final chicane removed in 2023, and
`Zandvoort.csv` (4317 m) predates the 2020 rebuild (4259 m).
