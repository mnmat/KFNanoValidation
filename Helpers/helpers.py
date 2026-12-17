import pandas as pd

from Plotting.plotting import h1
from Modules.modules import Residuals

MIN_ENTRIES = 10  # skip slices with fewer than this many entries

def write_summary_table(res_hists,fitter,selection=None):
    rows = []
    for identifier in res_hists.keys():
        histograms = res_hists[identifier]
        for var in histograms.keys():
            out = Residuals.slices(histograms[var], min_entries=MIN_ENTRIES)
            for layer in out.keys():
                edges, counts, errors = h1(out[layer])
                if not identifier: continue
                if selection is None or selection in var:      # None: every variable
                    fit = fitter.get_fit(out[layer])
                    parameters = fitter.get_pars(fit)
                    row = {}
                    for sel in identifier:
                        for key,val in sel:
                            row[key] = val
                    row.update({"layer": layer, "hist_var": var, "hist_entries": int(counts.sum())})
                    for par, (value, error) in parameters.items():   # all fit parameters, whatever the fitter
                        row[f"hist_{par.lower()}"] = value
                        row[f"hist_{par.lower()}_err"] = error
                    rows.append(row)
    df = pd.DataFrame(rows)
    return df


DESCRIPTIVE = ("_lo", "_hi", "_label")   # describe a bin; never group by them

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
