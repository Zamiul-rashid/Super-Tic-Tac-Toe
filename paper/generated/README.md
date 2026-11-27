# Generated Fragments

Every other file in this folder is machine written. Each one loads through a guard in the paper, and a
missing file renders as a red TBD. Never edit a fragment by hand, because the next run overwrites it.

## How to Regenerate

From the repository root, in this order.

```bash
python3 paper/analysis/make_generated.py      # numbers, tables, data.json, ../macro_fallbacks.tex
python3 paper/figs/make_plots_fig.py          # fig_training, fig_elo
python3 paper/figs/make_overview_fig.py       # fig_overview
```

Then build the paper as described in `../00_PAPER_NOTES.md`.

The generator reads the evidence from git at two pinned commits, `828d52b` on `frontend` and `b2653ec`
on `main`. It needs numpy and starts no game. It stops with an assertion when a saved interval is not
reproduced or when the three depth 10 match sets do not share their openings.

## Files and Who Writes Them

| File | Writer | Status |
|---|---|---|
| `macros.tex` | `analysis/make_generated.py` | written, loaded by `preamble.tex` |
| `config_macros.tex` | `analysis/make_generated.py` | written, loaded by `preamble.tex` |
| `table_net.tex` | `analysis/make_generated.py` | written, loaded (`tab:net`) |
| `table_population.tex` | `analysis/make_generated.py` | written, loaded (`tab:population`) |
| `table_setup.tex` | `analysis/make_generated.py` | written, loaded (`tab:setup`) |
| `table_championship.tex` | `analysis/make_generated.py` | written, loaded (`tab:champ`) |
| `table_sweep.tex` | `analysis/make_generated.py` | written, loaded (`tab:sweep`) |
| `table_cross.tex` | `analysis/make_generated.py` | written, loaded (`tab:cross`) |
| `data.json` | `analysis/make_generated.py` | written, read by the figure scripts |
| `../macro_fallbacks.tex` | `analysis/make_generated.py` | written, loaded by `preamble.tex` after the two macro files |

## Stale Fragments

- A guard never points at a stale file. A superseded fragment is renamed with the suffix `.old`.
- A row of the table above is never deleted. A fragment that the paper stops loading is marked not
  loaded with the date.
- After every regeneration, rebuild the paper and read the TBD count of the build summary.
