import numpy as np
import pandas as pd

from Plotting.fitting import *
from Plotting.plotting import *

MIN_ENTRIES = 10  # skip slices with fewer than this many entries

def write_summary_table(res_hists,stats=None,selection=None,min_entries=MIN_ENTRIES):
    """One row per selection, variable and layer.
    stats: {variable: statistic}, default STATS; a variable without an entry gets DEFAULT_STAT.
           A statistic is any object with get_stats(hist) -> {name: (value, error)}, e.g. GaussFit, LangausFit, MeanStd, MedianIQR.
    Variables with different statistics share the table; each row fills only its own hist_ columns (the others are NaN)."""
    stats = STATS if stats is None else stats
    rows = []
    for identifier in res_hists.keys():
        histograms = res_hists[identifier]
        for var in histograms.keys():
            out = slices(histograms[var], min_entries=min_entries)
            for layer in out.keys():
                _, counts, _ = h1(out[layer])
                if selection is None or selection in var:      # None: every variable
                    parameters = stats.get(var.removeprefix("hist_"), DEFAULT_STAT).get_stats(out[layer])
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

def write_efficiency_table(results, ratios, x="layer"):
    """One row per selection, ratio and bin of x with total > 0, for efficiency modules (book returns {column: TH1}).
    ratios: {variable: (pass column, total column)}, e.g. {"hitEfficiency": ("pass", "total")};
            a ratio whose columns a result does not have is skipped (e.g. no-double-counting only in sim2reco).
    Columns: identifier, x, hist_var, hist_entries (total), hist_efficiency with asymmetric
    Clopper-Pearson errors hist_efficiency_err_lo / _err_hi."""
    rows = []
    for identifier, histos in results.items():
        coords = dict(pair for axis in identifier for pair in axis)
        for variable, (num, den) in ratios.items():
            if num not in histos or den not in histos:
                continue
            points = efficiency_points(histos[num], histos[den])
            if points is None:      # inconsistent histograms, warning already printed
                continue
            centres, effs, los, his = points
            _, total, _ = h1(histos[den].GetPtr() if hasattr(histos[den], "GetPtr") else histos[den])
            total = total[total > 0]    # same bins efficiency_points keeps
            for centre, n, eff, lo, hi in zip(centres, total, effs, los, his):
                row = dict(coords)
                row.update({x: int(centre) if float(centre).is_integer() else centre,
                            "hist_var": variable, "hist_entries": int(n),
                            "hist_efficiency": eff, "hist_efficiency_err_lo": lo, "hist_efficiency_err_hi": hi})
                rows.append(row)
    return pd.DataFrame(rows)


LAYERS = range(1, 48)
DESCRIPTIVE = ("_lo", "_hi", "_label")   # describe a bin; never group by them
AXIS_UNITS = {
    "energy":"[MIP]",
    "resX":"[cm]",
    "resY":"[cm]",
    "sigmaX":"[cm]",
    "sigmaY":"[cm]",
    "ellipseMajor":"[cm]",
    "ellipseMinor":"[cm]",
    "ellipseArea":"[cm$^2$]",
}

# Confidence ellipses: reference = the same ellipse for a uniformly hit hexagonal cell of area A
# (cov_hex in the thesis ConfidenceEllipses/confidence_ellipse.py). Silicon only; dtype -> cell area [cm^2].
CELL_AREA = {0: 0.51, 1: 1.18, 2: 1.18}     # Si120 high density, Si200/Si300 low density

def uniform_cell_variance(area):
    """Variance per coordinate of a uniform distribution over a regular hexagon of the given area."""
    a = np.sqrt(2 * area / (3 * np.sqrt(3)))  # side length
    return a**4 * 5 * np.sqrt(3) / (16 * area)

def ellipse_reference(variable, row, confidence=5.991):
    """[(value, label)] for the summary plot of one ellipse variable; empty without a silicon dtype in row."""
    area = CELL_AREA.get(row.get("dtype"))
    if area is None:
        return []
    var = uniform_cell_variance(area)
    value = np.pi * confidence * var if variable == "ellipseArea" else 2 * np.sqrt(confidence * var)
    return [(value, f"uniform cell, {area} cm$^2$")]

# {(variable, summary column): function(row) -> [(value, label)]}: the cell reference is a central value, not a width
REFERENCES = {(v, "median"): (lambda row, v=v: ellipse_reference(v, row)) for v in ("ellipseMajor", "ellipseMinor", "ellipseArea")}
LOGY = {"ellipseMajor", "ellipseMinor", "ellipseArea"}

# y label of a summary plot, where "{variable} {column}" would be redundant or too long
YLABELS = {
    ("hitEfficiency", "efficiency"):         "Hit efficiency",
    ("hitEfficiencyNoDouble", "efficiency"): "Hit efficiency\n(no double counting)",
    ("hitFakeRate", "efficiency"):           "Hit fake rate",
}

# Statistic per variable, for the summary tables and the slice plots (fits are drawn there).
# Default: median and the half width of the central 68% (robust against tails). As in the thesis, except
# the thesis width is the full q84 - q16 (2x) and the ellipses used the mean (override: "ellipseArea": MeanStd()).
DEFAULT_STAT = MedianIQR()
STATS = {
    "resX": MedianIQR(),
    "resY": MedianIQR(),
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

def identifier_label(identifier):
    """File-name label from an identifier (one tuple of (name, value) pairs per axis), e.g. 'assoc_Truth2HGCTrack_eta_bin_2_eta_lo_1.9_...'."""
    return "_".join(f"{k}_{v}" for axis in identifier for k, v in axis)

def plot_slices(plotter, results, output_dir, min_entries=MIN_ENTRIES):
    """One 1D plot per selection, variable and layer. Variables whose statistic in STATS is a fit are drawn with it."""
    for identifier, hists in results.items():
        coords = dict(pair for axis in identifier for pair in axis)   # identifier: one tuple of (name, value) pairs per axis
        label = identifier_label(identifier)
        legend = slice_title(coords, [k for k in coords if not k.endswith(DESCRIPTIVE)])   # e.g. "2.5 <= eta < 2.7, 20 <= pt < 50, Si300"
        for hname, h2 in hists.items():
            var = hname.removeprefix("hist_")
            xlabel = f"{var} {AXIS_UNITS.get(var, '')}".strip()
            for layer, h in slices(h2, min_entries).items():
                plotter.hist1d(h, output_dir, f"{var}_layer{layer}_{label}", fitter if isinstance(fitter := STATS.get(var), FitHistogram) else None,
                               xlabel=xlabel, label=f"layer {layer}\n{legend}")

def table_view(plotter, df, xaxes, output_dir, name, references=None, logy=()):
    """One points plot per hist_ column, per variable, vs each x axis, for every combination of the other axes.
    references: {(variable, column): function(row) -> [(value, label)]}, horizontal lines, e.g. {("ellipseArea", "median"): ...}
    logy: variables drawn with a log y axis"""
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
                var = variable.removeprefix("hist_")     # hist_var holds the book key, e.g. hist_ellipseArea
                for yaxis in yaxes:
                    if tmp[f"hist_{yaxis}"].isna().all():   # a column of another statistic, e.g. median for a pull
                        continue
                    reference = (references or {}).get((var, yaxis))
                    hlines = reference(tmp.iloc[0]) if reference else []
                    if f"hist_{yaxis}_err" in tmp:      # symmetric error, or asymmetric _err_lo/_err_hi (efficiencies)
                        yerr = tmp[f"hist_{yaxis}_err"]
                    else:
                        yerr = [tmp[f"hist_{yaxis}_err_lo"], tmp[f"hist_{yaxis}_err_hi"]]
                    plotter.points(xval, tmp[f"hist_{yaxis}"], yerr,xerr,
                                   output_dir, f"{name}_{variable}_{yaxis}_vs_{xaxis}_{title}",
                                   xlabel=xaxis, ylabel=YLABELS.get((var, yaxis), f"{var} {yaxis} {AXIS_UNITS.get(var, '')}".strip()),
                                   hlines=hlines, logy=var in logy)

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
                        if tmp[f"hist_{value}"].isna().all():   # a column of another statistic
                            continue
                        pivot = tmp.pivot(index=yaxis, columns=xaxis, values=f"hist_{value}")
                        pivot = pivot.reindex(index=ticks[yaxis], columns=ticks[xaxis])
                        plotter.plot_heatmap(pivot, f"{variable} {value}", output_dir,
                                             f"{name}_{variable}_{value}_{yaxis}_vs_{xaxis}_{title}")
