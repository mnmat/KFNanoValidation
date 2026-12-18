from abc import ABC, abstractmethod
import numpy as np
import ROOT
import Langaus.helpers as _langaus  # loads langaus.cpp (ROOT.langaus); private name so `import *` can't shadow the Langaus class

class FitHistogram(ABC):
    title = ""
    names = []      # parameter names, in TF1 order
    shown = {}      # parameter name -> legend symbol

    @abstractmethod
    def get_fit(self, hist):
        """Fit hist and return the TF1."""

    def get_pars(self, fit):
        return {n: (fit.GetParameter(i), fit.GetParError(i)) for i, n in enumerate(self.names)}

    def get_stats(self, hist):
        """Fit hist and return {parameter: (value, error)}."""
        return self.get_pars(self.get_fit(hist))

    def get_chi2_ndf(self, fit):
        return fit.GetChisquare(), fit.GetNDF()

    def get_label(self, fit):
        pars = self.get_pars(fit)
        chi2, ndf = self.get_chi2_ndf(fit)
        lines = [self.title]
        lines += [f"{s} = {pars[n][0]:.3f} ± {pars[n][1]:.3f}" for n, s in self.shown.items()]
        lines.append(f"χ²/ndf = {chi2:.1f}/{ndf}")
        return "\n".join(lines)


class LangausFit(FitHistogram):
    title = "Landau ⊗ Gauss"
    names = ["Width", "MP", "Area", "GSigma"]
    shown = {"MP": "MP", "Width": "Width", "GSigma": "σ"}

    def get_fit(self, hist):
        return ROOT.langaus(hist, False)


class GaussFit(FitHistogram):
    title = "Gaussian fit"
    names = ["Constant", "Mean", "Sigma"]
    shown = {"Mean": "μ", "Sigma": "σ"}

    def __init__(self, n_sigma=2):
        self.n_sigma = n_sigma

    def get_fit(self, hist):
        if hist.GetEntries() == 0:
            raise ValueError(f"{hist.GetName()} is empty, nothing to fit")

        # 1st pass: whole range, to get starting values
        hist.Fit("gaus", "Q0")
        g = hist.GetFunction("gaus")
        const, mu, sigma = (g.GetParameter(i) for i in range(3))

        # 2nd pass: core only, so the tails don't inflate the width
        fit = ROOT.TF1(f"fit_{hist.GetName()}", "gaus",
                       mu - self.n_sigma * sigma, mu + self.n_sigma * sigma)
        fit.SetParameters(const, mu, sigma)
        status = int(hist.Fit(fit, "RQ0S"))
        if status != 0:
            print(f"WARNING: fit of {hist.GetName()} failed, status {status}")
        return fit


# Statistics of the histogram itself, no fit. Under- and overflow are ignored.

class MeanStd:
    """Mean and standard deviation."""

    def get_stats(self, hist):
        return {"Mean": (hist.GetMean(), hist.GetMeanError()),
                "Std":  (hist.GetStdDev(), hist.GetStdDevError())}


class MedianIQR:
    """Median and half the width of the central 68.27% interval.

    For a Gaussian the half width equals sigma, but unlike the standard deviation it is robust against tails.
    Note: the textbook IQR is the full width of the central 50%.
    """

    TAIL = 0.158655     # fraction below -1 sigma of a Gaussian: (1 - 0.6827) / 2

    @staticmethod
    def _quantile(hist, p):
        """Quantile and its error: the binomial error on the fraction p, translated to x."""
        dp = np.sqrt(p * (1 - p) / hist.Integral())
        probs = np.clip([p, p - dp, p + dp], 0, 1)
        x = np.zeros(3)
        hist.GetQuantiles(3, x, probs)
        return x[0], (x[2] - x[1]) / 2

    def get_stats(self, hist):
        median, median_err = self._quantile(hist, 0.5)
        lo, lo_err = self._quantile(hist, self.TAIL)
        hi, hi_err = self._quantile(hist, 1 - self.TAIL)
        rho = self.TAIL / (1 - self.TAIL)       # correlation of the two quantiles, from the same entries
        err = np.sqrt(lo_err**2 + hi_err**2 - 2 * rho * lo_err * hi_err) / 2
        return {"Median": (median, median_err), "IQR": ((hi - lo) / 2, err)}
