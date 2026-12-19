import pandas as pd

from Plotting.fitting import *
from Plotting.plotting import *

MIN_ENTRIES = 10  # skip slices with fewer than this many entries

def write_summary_table(res_hists,stats,selection=None,min_entries=MIN_ENTRIES):
    """One row per selection, variable and layer.
    stats: any object with get_stats(hist) -> {name: (value, error)}, e.g. GaussFit, LangausFit, MeanStd, MedianIQR."""
    rows = []
    for identifier in res_hists.keys():
        histograms = res_hists[identifier]
        for var in histograms.keys():
            out = slices(histograms[var], min_entries=min_entries)
            for layer in out.keys():
                edges, counts, errors = h1(out[layer])
                if not identifier: continue
                if selection is None or selection in var:      # None: every variable
                    parameters = stats.get_stats(out[layer])
                    row = {}
                    for sel in identifier:
                        for key,val in sel:
                            row[key] = val
                    row.update({"layer": layer, "hist_var": var, "hist_entries": int(counts.sum())})
                    for par, (value, error) in parameters.items():   # every value that stats returns
                        row[f"hist_{par.lower()}"] = value
                        row[f"hist_{par.lower()}_err"] = error
                    rows.append(row)
    df = pd.DataFrame(rows)
    return df


LAYERS = range(1, 48)
DESCRIPTIVE = ("_lo", "_hi", "_label")   # describe a bin; never group by them
AXIS_UNITS = {
    "energy":"[MIP]",
    "resX":"[cm]",
    "resY":"[cm]",
    "sigmaX":"[cm]",
    "sigmaY":"[cm]",
}

FITTERS = {
    "pullX": GaussFit(),
    "pullY": GaussFit(),
    "energy": LangausFit(),
}

def slice_title(row, rest):
    """Readable title from one row of a group, e.g. '3 <= pt < 5, Si300, layer 39'."""
    parts = []
    for a in rest:
        axis = a.removesuffix("_bin")
        if f"{axis}_lo" in row:
            parts.append(f"{row[f'{axis}_lo']} <= {axis} < {row[f'{axis}_hi']}")
        elif f"{a}_label" in row:
            parts.append(str(row[f"{a}_label"]))
        else:
            parts.append(f"{a} {row[a]}")
    return ", ".join(parts)

def plot_slices(plotter, results, output_dir, min_entries=MIN_ENTRIES):
    """One 1D plot per selection, variable and layer. Variables without an entry in FITTERS are drawn without a fit."""
    for identifier, hists in results.items():
        coords = dict(pair for axis in identifier for pair in axis)   # identifier: one tuple of (name, value) pairs per axis
        label = "_".join(f"{k}_{v}" for k, v in coords.items())
        legend = slice_title(coords, [k for k in coords if not k.endswith(DESCRIPTIVE)])   # e.g. "2.5 <= eta < 2.7, 20 <= pt < 50, Si300"
        for hname, h2 in hists.items():
            var = hname.removeprefix("hist_")
            xlabel = f"{var} {AXIS_UNITS.get(var, '')}".strip()
            for layer, h in slices(h2, min_entries).items():
                plotter.hist1d(h, output_dir, f"{var}_layer{layer}_{label}", FITTERS.get(var),
                               xlabel=xlabel, label=f"layer {layer}\n{legend}")

def table_view(plotter, df, xaxes, output_dir, name):
    """One points plot per hist_ column, per variable, vs each x axis, for every combination of the other axes."""
    if df.empty:   # e.g. no slice passed the minimum entries
        print(f"WARNING: summary table for {name} is empty, no plots")
        return
    axes = [key for key in df.keys() if "hist" not in key]
    yaxes = [key.removeprefix("hist_") for key in df.keys() if "hist" in key and "var" not in key and "_err" not in key and "entries" not in key]

    for xaxis in xaxes:
        variables = df["hist_var"].unique()
        
        # every column of an axis is named {axis} or starts with {axis}_, so this drops eta_bin, eta_lo, eta_hi;
        # DESCRIPTIVE leaves one column per remaining axis, e.g. ["pt_bin", "dtype", "layer"]
        rest = [a for a in axes
                if a != xaxis and not a.startswith(f"{xaxis}_") and not a.endswith(DESCRIPTIVE)]

        for key,sub in df.groupby(rest):
            title = slice_title(sub.iloc[0], rest)
            for variable in variables:
                tmp = sub[sub["hist_var"]==variable]
                if tmp.empty:
                    continue
                if f"{xaxis}_lo" in tmp:      # range axis: bin centre +- half width
                    tmp = tmp.sort_values(f"{xaxis}_lo")
                    xval = (tmp[f"{xaxis}_lo"] + tmp[f"{xaxis}_hi"]) / 2
                    xerr = (tmp[f"{xaxis}_hi"] - tmp[f"{xaxis}_lo"]) / 2
                else:                          # value axis or layer: the column itself
                    tmp = tmp.sort_values(xaxis)
                    xval, xerr = tmp[xaxis], None
                for yaxis in yaxes:
                    plotter.points(xval, tmp[f"hist_{yaxis}"], tmp[f"hist_{yaxis}_err"],xerr,
                                   output_dir, f"{name}_{variable}_{yaxis}_vs_{xaxis}_{title}",
                                   xlabel=xaxis, ylabel=f"{variable} {yaxis}")

def create2DMaps(plotter, df, yaxes, xaxes, output_dir, name):
    """One heatmap per hist_ column, per variable, for each y axis vs x axis, for every combination of the other axes.
    Cells without a value are drawn empty: all 47 layers, and every bin of the other axes that occurs somewhere in df."""
    if df.empty:   # e.g. no slice passed the minimum entries
        print(f"WARNING: summary table for {name} is empty, no maps")
        return
    axes = [key for key in df.keys() if "hist" not in key]
    values = [key.removeprefix("hist_") for key in df.keys() if "hist" in key and "var" not in key and "_err" not in key and "entries" not in key]
    variables = df["hist_var"].unique()

    for xaxis in xaxes:
        for yaxis in yaxes:
            missing = [a for a in (xaxis, yaxis) if a not in axes and f"{a}_bin" not in axes]
            if missing:
                print(f"WARNING: {name} has no axis {missing}, no {yaxis} vs {xaxis} map")
                continue
            # same rule as in table_view, for both axes
            rest = [a for a in axes
                    if a not in (xaxis, yaxis) and not a.startswith((f"{xaxis}_", f"{yaxis}_")) and not a.endswith(DESCRIPTIVE)]

            table = df.copy()
            ticks = {}                           # all positions on each axis, also those missing in a single map
            for axis in (xaxis, yaxis):
                if f"{axis}_lo" in table:        # range axis: bin centre; value axis or layer: the column itself
                    table[axis] = ((table[f"{axis}_lo"] + table[f"{axis}_hi"]) / 2).round(3)
                ticks[axis] = LAYERS if axis == "layer" else sorted(table[axis].unique())

            for key, sub in (table.groupby(rest) if rest else [((), table)]):
                title = slice_title(sub.iloc[0], rest)
                for variable in variables:
                    tmp = sub[sub["hist_var"]==variable]
                    if tmp.empty:
                        continue
                    for value in values:
                        pivot = tmp.pivot(index=yaxis, columns=xaxis, values=f"hist_{value}")
                        pivot = pivot.reindex(index=ticks[yaxis], columns=ticks[xaxis])
                        plotter.plot_heatmap(pivot, f"{variable} {value}", output_dir,
                                             f"{name}_{variable}_{value}_{yaxis}_vs_{xaxis}_{title}")
