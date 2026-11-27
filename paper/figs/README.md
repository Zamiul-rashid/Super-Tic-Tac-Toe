# Figures

Every figure is drawn by a script from `../generated/data.json`. Each script writes a PDF for LaTeX and a
PNG preview. The plots also write a CSV of the plotted values, and the diagram writes its SVG source.
`paperfig.py` is a copy of the figure helper of the nekopaper skill and holds the style and the checks.

| Stem | Paper location | Content | Script |
|---|---|---|---|
| `fig_overview` | Fig. 1, `fig:overview`, full width | Network stages and training loop, with a legal example position | `make_overview_fig.py` |
| `fig_training` | Fig. 2, `fig:training`, one column | Policy loss, value errors and learning rate over 6,000 iterations | `make_plots_fig.py` |
| `fig_elo` | Fig. 3, `fig:elo`, one column | Elo rating of six snapshots and two reference entrants | `make_plots_fig.py` |

Run a script with `--outdir paper/preview` to look at a change before it replaces the built figure.

## Fixed Color and Marker per Entrant

The slots are stored in `models.json` and never change between figures.

| Entrant | Color | Hex | Marker |
|---|---|---|---|
| SuperZero | Blue | `#0072B2` | Circle |
| uttt.ai agent | Sky blue | `#56B4E9` | Square |
| Legacy checkpoint | Vermilion | `#D55E00` | Triangle |

## Hue Roles in the Diagram

| Hue | Hex | Role |
|---|---|---|
| Plum | `#7B3F8C` | Features at the scale of the 81 cells |
| Teal | `#127A73` | Features at the scale of the nine local boards |
| Slate | `#3D4F5C` | The network as a whole, its outputs and its weights |
| Ochre | `#9C6F0E` | Game generation and search |
| Wine | `#9B2C4B` | Evaluation |
