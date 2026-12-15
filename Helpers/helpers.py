import pandas as pd

from Plotting.plotting import h1
from Modules.modules import Residuals

def write_summary_table(res_hists,fitter,dtypes,selection=None):
    rows = []
    for key in res_hists.keys():
        eta_idx, pt_idx, dtype_idx = key
        histograms = res_hists[key]
        for var in histograms.keys():
            out = Residuals.slices(histograms[var])
            for layer in out.keys():
                edges, counts, errors = h1(out[layer])
                if not key: continue
                if selection in var:
                    fit = fitter.get_fit(out[layer])
                    parameters = fitter.get_pars(fit)
                    rows.append({"eta_bin": eta_idx, "pt_bin": pt_idx, "dtype": dtypes[dtype_idx],
                         "layer": layer, "hist_var": var, "hist_entries": int(counts.sum()), "hist_mean": parameters["Mean"][0], "hist_mean_err": parameters["Mean"][1]})
    df = pd.DataFrame(rows)
    return df


def table_view(plotter, df, xaxes, output_dir, name):
    """One points plot per hist_ column, per variable, vs each x axis, for every combination of the other axes."""
    if df.empty:   # e.g. no slice passed the minimum entries
        print(f"WARNING: summary table for {name} is empty, no plots")
        return
    axes = [key for key in df.keys() if "hist" not in key]
    yaxes = [key.removeprefix("hist_") for key in df.keys() if "hist" in key and "var" not in key and "_err" not in key and "entries" not in key]

    for xaxis in xaxes:
        variables = df["hist_var"].unique()
        rest = [a for a in axes if a != xaxis]

        for key,sub in df.groupby(rest):
            coords = "_".join(f"{a}_{v}" for a, v in zip(rest, key))
            for variable in variables:
                tmp = sub[sub["hist_var"]==variable].sort_values(xaxis)
                if tmp.empty:
                    continue
                for yaxis in yaxes:
                    plotter.points(tmp[xaxis], tmp[f"hist_{yaxis}"], tmp[f"hist_{yaxis}_err"],
                                   output_dir, f"{name}_{variable}_{yaxis}_vs_{xaxis}_{coords}",
                                   xlabel=xaxis, ylabel=f"{variable} {yaxis}")
