import matplotlib.pyplot as plt  # noqa: E402
import mplhep as hep  # noqa: E402
import numpy as np  # noqa: E402
import ROOT  # noqa: E402
import os
import seaborn as sns
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap

# ROOT's kBird colours (9 control points)
_red   = [0.2082, 0.0592, 0.0780, 0.0232, 0.1802, 0.5301, 0.8186, 0.9956, 0.9764]
_green = [0.1664, 0.3599, 0.5041, 0.6419, 0.7178, 0.7492, 0.7328, 0.7862, 0.9832]
_blue  = [0.5293, 0.8684, 0.8385, 0.7914, 0.6425, 0.4662, 0.3499, 0.1968, 0.0539]
kbird_cmap = LinearSegmentedColormap.from_list("kBird", list(zip(_red, _green, _blue)), N=255)

def create_dirs(path,add_php=False):
    if not os.path.exists(path):
        os.makedirs(path)
    if add_php and not os.path.exists(os.path.join(path, "index.php")):
        cmd = "cp /eos/home-m/mmatthew/www/index/index.php %s"%path
        os.system(cmd)

def h1(h):
    n = h.GetNbinsX()
    edges = np.array([h.GetBinLowEdge(i) for i in range(1, n + 2)])
    vals = np.array([h.GetBinContent(i) for i in range(1, n + 1)])
    errs = np.array([h.GetBinError(i) for i in range(1, n + 1)])
    return edges, vals, errs

def add_iso_line(ax,pivot, value, color):
    v = pivot.lt(value).astype(int).diff(axis=1).fillna(False).to_numpy()
    h = pivot.lt(value).astype(int).diff(axis=0).fillna(False).to_numpy()
    
    try:
        l = np.argwhere(v.T)    
        vlines = np.array(list(zip(l, np.stack((l[:,0], l[:,1]+1)).T)))
        
        l = np.argwhere(h.T)    
        hlines = np.array(list(zip(l, np.stack((l[:,0]+1, l[:,1])).T)))
        
        lines = np.vstack((vlines, hlines))
        ax.add_collection(LineCollection(lines, lw=3, colors=color ))
    except:
        pass

def efficiency_points(h_pass, h_total, stat=ROOT.TEfficiency.kFCP):
    """Efficiency per bin with TEfficiency intervals (default Clopper-Pearson, 68.3% CL).
    Returns centres, eff, err_low, err_up for bins with total > 0, or None if the
    histograms are inconsistent (e.g. pass > total in some bin)."""
    h_pass = h_pass.GetPtr() if hasattr(h_pass, "GetPtr") else h_pass
    h_total = h_total.GetPtr() if hasattr(h_total, "GetPtr") else h_total
    if not ROOT.TEfficiency.CheckConsistency(h_pass, h_total):
        print(f"WARNING: {h_pass.GetName()} / {h_total.GetName()} inconsistent "
              f"(pass > total in some bin?), skipping")
        return None

    teff = ROOT.TEfficiency(h_pass, h_total)
    teff.SetName(f"teff_{h_pass.GetName()}")
    teff.SetStatisticOption(stat)

    edges, total, _ = h1(h_total)
    centres = 0.5 * (edges[:-1] + edges[1:])
    bins = range(1, len(centres) + 1)
    eff = np.array([teff.GetEfficiency(i) for i in bins])
    elo = np.array([teff.GetEfficiencyErrorLow(i) for i in bins])
    ehi = np.array([teff.GetEfficiencyErrorUp(i) for i in bins])

    keep = total > 0
    return centres[keep], eff[keep], elo[keep], ehi[keep]

def slices(h2, min_entries=50):
    """{layer: TH1} for every layer with enough entries. Starts the event loop."""
    h2 = h2.GetPtr() if hasattr(h2, "GetPtr") else h2
    out = {}
    for layer in range(1, h2.GetNbinsX() + 1):
        if h2.Integral(layer, layer, 1, h2.GetNbinsY()) < min_entries:    # before projecting: most layers are empty
            continue
        h = h2.ProjectionY(f"{h2.GetName()}_layer{layer}", layer, layer)
        h.SetDirectory(ROOT.nullptr)     # python owns it; thousands of histograms registered in ROOT make the exit very slow
        ROOT.SetOwnership(h, True)
        out[layer] = h
    return out

class Plotter():
    def __init__(self, formats=("png",)):
        """formats: file types written per plot; add "pdf" for final plots (about 2x slower)."""
        plt.style.use(hep.style.CMS)
        self.formats = formats

    def efficiency(self, h_pass,h_total, output_dir,name, xlabel=None, ylabel=None):
        """Axis labels default to the axis titles of h_total (set in the module's book)."""
        points = efficiency_points(h_pass, h_total)
        if points is None or len(points[0]) == 0:   # inconsistent, or no filled bins
            return
        centers, eff, elo, ehi = points
        fig, ax = plt.subplots()
        ax.errorbar(centers, eff, yerr=[elo, ehi], fmt="o", markersize=6, capsize=3)
        h = h_total.GetPtr() if hasattr(h_total, "GetPtr") else h_total
        ax.set_xlabel(xlabel if xlabel is not None else h.GetXaxis().GetTitle())
        ax.set_ylabel(ylabel if ylabel is not None else h.GetYaxis().GetTitle())
        ax.set_ylim(-0.05, 1.15)
        ax.axhline(1.0, color="gray", ls="--", lw=1, alpha=0.5)
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        self.save(fig, output_dir, name)

    def hist1d(self, h, output_dir, name, fitter=None, xlabel="", ylabel="Hits / bin", label=None):
        hist = h.GetPtr() if hasattr(h, "GetPtr") else h 
        edges, counts, errors = h1(hist)
        centres = 0.5 * (edges[:-1] + edges[1:])

        fig, ax = plt.subplots(figsize=(7, 5))
        ax.stairs(counts, edges, color="tab:blue", alpha=0.4, label=label or name)
        ax.errorbar(centres, counts, yerr=errors, fmt="o", ms=3, color="tab:blue", capsize=0)

        if fitter is not None:
            fit = fitter.get_fit(hist)
            xf = np.linspace(fit.GetXmin(), fit.GetXmax(), 500)
            yf = np.array([fit.Eval(x) for x in xf])
            ax.plot(xf, yf, color="tab:red", lw=2, label=fitter.get_label(fit))

        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.set_xlim(edges[0], edges[-1])
        ax.legend(frameon=False)
        fig.tight_layout()
        self.save(fig, output_dir, name)

    def points(self, x, y, yerr,xerr, output_dir, name, xlabel="", ylabel="", hlines=(), logy=False):
        """hlines: [(value, label)] reference lines"""
        fig, ax = plt.subplots(figsize=(7, 5))
        ax.errorbar(x, y, xerr=xerr, yerr=yerr, fmt="o", ms=3, color="tab:blue", capsize=0)
        for value, label in hlines:
            ax.axhline(value, color="grey", linestyle="--", label=label)
        if hlines:
            ax.legend()
        if logy:
            ax.set_yscale("log")
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        self.save(fig, output_dir, name)

    def plot_heatmap(self,pivot,label,output_dir,name,isoline=False,isoline_values=[1.03,0.97]):

        fig,ax = plt.subplots(figsize = (10,9))
        res = sns.heatmap(pivot,linewidths=0.0,rasterized=True,cmap=kbird_cmap,ax=ax)
        ax.invert_yaxis()      # seaborn puts the first row on top

        # Drawing the frame
        for _, spine in res.spines.items():
            spine.set_visible(True)
            spine.set_linewidth(1)

        # Access the colorbar
        colorbar = ax.collections[0].colorbar

        # Set colorbar outline (border) to black
        colorbar.outline.set_edgecolor('black')
        colorbar.outline.set_linewidth(1.5)
        colorbar.set_label(label)

        if isoline:
            for val in isoline_values:
                add_iso_line(ax,pivot,val,"red")
                
        fig.tight_layout()
        self.save(fig,output_dir,name)

    def save(self, fig, output_dir, name):
        create_dirs(output_dir,True)
        for fmt in self.formats:   # layout is done once by tight_layout in each method
            fig.savefig(f"{output_dir}/{name}.{fmt}")
        plt.close(fig)
