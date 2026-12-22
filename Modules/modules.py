import numpy as np
import ROOT

BINNING = {
    "eta":    (30, -3.0, 3.0),
    "pt":     (50,  0.0, 100.0),
    "energy": (50,  0.0, 600.0),
    "layer": (47, 0.5, 47.5),   # one bin per layer, centred on the integer
}

# x-axis titles of the efficiency histograms (matplotlib mathtext); Plotter.efficiency reads them from the histogram
AXIS_LABELS = {
    "eta":    r"$\eta$",
    "pt":     r"$p_{T}$ [GeV]",
    "energy": "energy [GeV]",
    "layer":  "layer",
}

def get_axis(key):
    try:
        return BINNING[key]
    except KeyError:
        raise KeyError(f"No binning for '{key}'. Known: {sorted(BINNING)}") from None


class Efficiency:
    """sim2reco -> efficiency (numerator: matched sim objects)
       reco2sim -> fake rate  (numerator: unmatched reco objects)"""

    def __init__(self, tag = "base", selections=None, filter_suffix=None):
        # per-direction selection on the *source* collection; None = no selection
        default = {
            "sim2reco": "{obj}_isSignal == 1 && abs({obj}_pdgId) == 13 && {obj}_isDenominator == 1 && {obj}_isSignalSeed == 1 && {obj}_crossesCaloBoundary == 1 && {obj}_isLevel_caloBoundary && {obj}_nTruthCaloHits>0",
            "reco2sim": None,
        }
        self.selections = {**default, **(selections or {})}
        self.tag = tag
        self.filter_suffix = filter_suffix  # reco2sim: rejected reco objects ({reco}_{suffix} == 0) leave the denominator

    # -- helpers ----------------------------------------------------------- #
    @staticmethod
    def _source(association):
        d = association.direction
        if d == "sim2reco":
            return "eff", association.sim.head
        if d == "reco2sim":
            return "fake", association.reco.head
        raise ValueError(f"Unknown direction {d!r} for {association.head}")

    def _tag(self, association, key):
        kind, _ = self._source(association)
        return f"{kind}_{association.head}_{key}"

    # -- RDF --------------------------------------------------------------- #
    def define(self, rdf, association, key, flag_col):
        kind, obj = self._source(association)
        tag = self._tag(association, key)
        var = f"{obj}_{key}"

        # efficiency: pass = matched; fake rate: pass = NOT matched
        passing = f"{flag_col}_{self.tag} > 0" if kind == "eff" else f"{flag_col}_{self.tag} == 1"

        conditions = []
        if self.selections.get(association.direction):
            conditions.append(self.selections[association.direction].format(obj=obj))
        if self.filter_suffix and kind == "fake":
            conditions.append(f"{obj}_{self.filter_suffix}")
        if conditions:
            mask = f"{tag}_sel"
            rdf = rdf.Define(mask, " && ".join(f"({c})" for c in conditions))
            total, num = f"{var}[{mask}]", f"{var}[{mask} && ({passing})]"
        else:
            total, num = var, f"{var}[{passing}]"

        return (rdf.Define(f"{tag}_total_{self.tag}", total)
                   .Define(f"{tag}_pass_{self.tag}",  num))

    def book(self, rdf, association, key):
        bins, lo, hi = get_axis(key)
        tag = self._tag(association, key)
        kind, _ = self._source(association)
        title = f"{tag};{AXIS_LABELS.get(key, key)};{'Efficiency' if kind == 'eff' else 'Fake rate'}"
        return {f"{tag}_{self.tag}": {
            "pass":  rdf.Histo1D((f"{tag}_pass_{self.tag}",  title, bins, lo, hi), f"{tag}_pass_{self.tag}"),
            "total": rdf.Histo1D((f"{tag}_total_{self.tag}", title, bins, lo, hi), f"{tag}_total_{self.tag}"),
        }}


class HitEfficiency:
    """Hit efficiency (sim2reco) and hit fake rate (reco2sim) vs layer, one pass/total pair per track selection.

    selections : {"sim2reco": [Selection], "reco2sim": [Selection]}; the condition is evaluated per object in the
                 loop over the link's parents, index i: truth particles in sim2reco ({sim}_<col>[i]),
                 KF tracks in reco2sim ({reco}_<col>[i]). Both lists should use the same axes, so the summary
                 tables of the two directions have the same columns.
    sim2reco : total = truth hits with a rechit (hasRecHit), pass = those found in the matched KF track
    reco2sim : total = KF hits (filtered: {hits}_{filter_suffix}), pass = fakes (not found in the matched truth particle)
    Result key: ((("assoc", <association>),),) + selection identifier, so both directions fit in one dict.
    """

    def __init__(self, tag="base", selections = None, filter_suffix=None):
        self.selections = selections
        self.names = {}
        self.tag = tag
        self.filter_suffix = filter_suffix  # reco2sim: rejected reco hits ({hits}_{suffix} == 0) leave the denominator

    @staticmethod
    def _link(hit_association):
        # the one place the direction is decided
        if hit_association.assoc.direction == "sim2reco":
            return hit_association.simLink
        return hit_association.recoLink

    def mask_hits(self, rdf, link, cond_expr, column_name, key="layer"):
        hits = f"{link.children.head}_{key}"     # size comes from the hit collection itself
        loop = f"""
        const auto& offset = {link.offset};
        const auto& count  = {link.count};

        ROOT::VecOps::RVec<int> out_q({hits}.size(), 0);
        for (std::size_t i = 0; i < offset.size(); ++i) {{
            const bool pass_obj = {cond_expr};
            if (!pass_obj) continue;

            const std::size_t o = offset[i];
            const std::size_t n = count[i];
            if (o + n > out_q.size())
                throw std::runtime_error("{column_name}: object " + std::to_string(i) +
                    " hits [" + std::to_string(o) + "," + std::to_string(o + n) +
                    ") exceed collection size " + std::to_string(out_q.size()));
            for (std::size_t j = o; j < o + n; ++j) out_q[j] = 1;
        }}
        return out_q;
        """
        return rdf.Define(column_name, loop)

    def define(self, rdf, hit_association, key="layer"):
        assoc     = hit_association.assoc
        direction = assoc.direction
        link      = self._link(hit_association)
        hit_coll  = link.children.head
        hits      = f"{hit_coll}_{key}"
        pass_hit  = f"{link.head}_matched_flag_{self.tag}"
        good      = f" && {hit_coll}_{self.filter_suffix}" if self.filter_suffix else ""

        names = {}
        for sel in self.selections[direction]:
            mask_name = f"{assoc.head}{sel.label}_hit_mask"
            rdf = self.mask_hits(rdf, link, sel.condition.format(sim=assoc.sim.head, reco=assoc.reco.head), mask_name, key)
            if direction == "reco2sim":
                rdf = (rdf.Define(f"{mask_name}_total_{self.tag}", f"{hits}[{mask_name}{good}]")
                          .Define(f"{mask_name}_pass_{self.tag}",  f"{hits}[{mask_name}{good} && {pass_hit}]"))
            else:
                # only truth hits with a rechit count: a cell without a rechit cannot be found (a different statistic)
                rechit = f"{hit_coll}_hasRecHit == true"
                no_double = f"{link.head}_matched_flag_no_double_counting_{self.tag} == 1"
                rdf = (rdf.Define(f"{mask_name}_total_{self.tag}", f"{hits}[{mask_name} && {rechit}]")
                          .Define(f"{mask_name}_total_no_double_counting_{self.tag}", f"{hits}[{mask_name} && {no_double} && {rechit}]")
                          .Define(f"{mask_name}_pass_{self.tag}",  f"{hits}[{mask_name} && {rechit} && {pass_hit}]"))
            assoc_axis = (("assoc", assoc.head),)            # like an axis: a tuple of (name, value) pairs
            names[(assoc_axis,) + sel.identifier()] = mask_name
        self.names[assoc.head] = names
        return rdf

    def book(self, rdf, hit_association, key="layer"):
        bins, lo, hi = get_axis(key)
        ylabel = "Hit efficiency" if hit_association.assoc.direction == "sim2reco" else "Hit fake rate"
        columns = ["pass", "total"]
        if hit_association.assoc.direction == "sim2reco":
            columns.append("total_no_double_counting")
        d = {}
        for identifier, name in self.names[hit_association.assoc.head].items():
            d[identifier] = {c: rdf.Histo1D((f"{name}_{c}_{self.tag}", f"{name}_{c}_{self.tag};{AXIS_LABELS.get(key, key)};{ylabel}", bins, lo, hi),
                                            f"{name}_{c}_{self.tag}")
                             for c in columns}
        return d


def mask_track_hits(rdf, link, condition, column_name):
    """Flag the hits of all KF tracks that pass the track condition ({reco}_<col>[i]). Needs no truth information."""
    cond = condition.format(reco=link.parent.head)
    return rdf.Define(column_name, f"""
    ROOT::VecOps::RVec<int> out({link.children.head}_layer.size(), 0);
    for (std::size_t i = 0; i < {link.offset}.size(); ++i) {{
        if (!({cond})) continue;
        const std::size_t o = {link.offset}[i], n = {link.count}[i];
        for (std::size_t j = o; j < o + n; ++j) out[j] = 1;
    }}
    return out;
    """)


class Uncertainty:
    """KF position uncertainty (standard deviation, cm) vs layer, one 2D histogram per track selection, hit selection and variable.

    Needs only the KF track hits, no truth information.
    sigmaX, sigmaY : sqrt(covXX), sqrt(covYY)
    corrXY         : covXY / (sigmaX * sigmaY), between -1 and 1; the tilt of the confidence ellipse.
                     covXY itself can be negative, so it has no square root.
    ellipseMajor, ellipseMinor : full axis lengths of the confidence ellipse at CONFIDENCE (cm), from the eigenvalues
    ellipseArea                : its area (cm^2). No orientation: it rotates with phi, an average is meaningless.
    track_sel : list of Selections, condition per KF track: {reco}_<col>[i]
    hit_sel   : list of Selections, condition per hit:      {hits}_<col>
    """

    AXES = {                       # bins, lo, hi, axis title[, log: log-spaced bins, lo > 0]
        "sigmaX": (200, 0, 0.5, "#sigma_{x} [cm]"),
        "sigmaY": (200, 0, 0.5, "#sigma_{y} [cm]"),
        "corrXY": (100, -1, 1, "corr(x, y)"),
        # log bins: the values span 2-4 orders of magnitude, MedianIQR needs fine bins at the median and no overflow
        "ellipseMajor": (300, 0.005, 5, "major axis [cm]", True),
        "ellipseMinor": (300, 0.005, 5, "minor axis [cm]", True),
        "ellipseArea":  (300, 1e-5, 10, "area [cm^{2}]", True),
    }
    CONFIDENCE = 5.991             # chi2 quantile for 95% with 2 degrees of freedom (as in the thesis)

    def __init__(self, track_sel, hit_sel, tag="base", filter_suffix=None):
        self.track_sel = track_sel
        self.filter_suffix = filter_suffix   # e.g. "good": keep only hits with {hits}_good (Filters/filters.py)
        self.hit_sel = hit_sel
        self.names = {}
        self.tag = tag

    def make_uncertainties(self, rdf, hits):
        """One entry per KF hit, so the columns stay aligned with layer, dtype, ..."""
        xx, xy, yy = f"{hits}_covXX", f"{hits}_covXY", f"{hits}_covYY"
        t, k = self.tag, self.CONFIDENCE
        half_trace = f"(({xx} + {yy}) / 2)"
        root = f"sqrt(pow(({xx} - {yy}) / 2, 2) + pow({xy}, 2))"
        return (rdf.Define(f"{hits}_sigmaX_{t}", f"sqrt({xx})")
                   .Define(f"{hits}_sigmaY_{t}", f"sqrt({yy})")
                   .Define(f"{hits}_corrXY_{t}", f"{xy} / sqrt({xx} * {yy})")
                   # eigenvalues of the 2x2 covariance; clipped at 0 against rounding
                   .Define(f"{hits}_eigMax_{t}", f"{half_trace} + {root}")
                   .Define(f"{hits}_eigMin_{t}", f"Where({half_trace} - {root} > 0, {half_trace} - {root}, 0)")
                   .Define(f"{hits}_ellipseMajor_{t}", f"2 * sqrt({k} * {hits}_eigMax_{t})")
                   .Define(f"{hits}_ellipseMinor_{t}", f"2 * sqrt({k} * {hits}_eigMin_{t})")
                   .Define(f"{hits}_ellipseArea_{t}", f"M_PI * {k} * sqrt({hits}_eigMax_{t} * {hits}_eigMin_{t})"))

    def define(self, rdf, recHitLinks):
        hits = recHitLinks.children.head
        t = self.tag
        rdf = self.make_uncertainties(rdf, hits)

        names = {}
        for track_sel in self.track_sel:
            track_mask = f"{hits}_uncertainty_{track_sel.label}_trackMask_{t}"
            rdf = mask_track_hits(rdf, recHitLinks, track_sel.condition, track_mask)
            for hit_sel in self.hit_sel:
                sel = f"{hits}_uncertainty_{track_sel.label}_{hit_sel.label}"
                mask = f"{sel}_mask_{t}"
                good = f" && {hits}_{self.filter_suffix}" if self.filter_suffix else ""
                rdf = rdf.Define(mask, f"{track_mask} && {hits}_covXX > 0 && {hits}_covYY > 0 && ({hit_sel.condition.format(hits=hits)}){good}")
                rdf = rdf.Define(f"{sel}_layer_{t}", f"{hits}_layer[{mask}]")
                for var in self.AXES:
                    rdf = rdf.Define(f"{sel}_{var}_{t}", f"{hits}_{var}_{t}[{mask}]")
                names[track_sel.identifier() + hit_sel.identifier()] = sel
        self.names[hits] = names
        return rdf

    def book(self, rdf, recHitLinks):
        t, d = self.tag, {}
        layer = get_axis("layer")
        for identifier, sel in self.names[recHitLinks.children.head].items():
            d[identifier] = {}
            for var, (bins, lo, hi, title, *log) in self.AXES.items():
                col = f"{sel}_{var}_{t}"
                if log and log[0]:
                    edges = np.geomspace(lo, hi, bins + 1)
                    model = ROOT.RDF.TH2DModel(col, f"{col};layer;{title}", *layer, bins, edges)
                else:
                    model = (col, f"{col};layer;{title}", *layer, bins, lo, hi)
                d[identifier][f"hist_{var}"] = rdf.Histo2D(model, f"{sel}_layer_{t}", col)
        return d


class Langaus:
    """Uncalibrated hit energy vs layer, one 2D histogram per track and hit selection.

    track_sel : list of Selections, condition per KF track: {reco}_<col>[i]
    hit_sel   : list of Selections, condition per hit:      {hits}_<col>
    Slice per layer with slices() (Plotting.plotting) before fitting.
    """

    AXES = {                       # bins, lo, hi, axis title
        # keep 20 bins in 0-3: langaus.cpp sets its fit limits from fixed bin indices
        "energy": (20, 0, 3, "Energy [MIP]"),
    }

    def __init__(self, track_sel, hit_sel, tag="base", filter_suffix=None):
        self.track_sel = track_sel
        self.filter_suffix = filter_suffix   # e.g. "good": keep only hits with {hits}_good (Filters/filters.py)
        self.hit_sel = hit_sel
        self.names = {}
        self.tag = tag

    def define(self, rdf, recHitLinks):
        hits = recHitLinks.children.head
        t = self.tag
        names = {}

        for track_sel in self.track_sel:
            track_mask = f"{hits}_langaus_{track_sel.label}_trackMask_{t}"
            rdf = mask_track_hits(rdf, recHitLinks, track_sel.condition, track_mask)
            for hit_sel in self.hit_sel:
                sel = f"{hits}_langaus_{track_sel.label}_{hit_sel.label}"
                mask = f"{sel}_mask_{t}"
                good = f" && {hits}_{self.filter_suffix}" if self.filter_suffix else ""
                rdf = rdf.Define(mask, f"{track_mask} && ({hit_sel.condition.format(hits=hits)}){good}")
                rdf = rdf.Define(f"{sel}_layer_{t}", f"{hits}_layer[{mask}]")
                rdf = rdf.Define(f"{sel}_energy_{t}", f"{hits}_e_uncalib[{mask}]")
                names[track_sel.identifier() + hit_sel.identifier()] = sel
        self.names[hits] = names
        return rdf

    def book(self, rdf, recHitLinks):
        t, d = self.tag, {}
        layer = get_axis("layer")
        for identifier, sel in self.names[recHitLinks.children.head].items():
            d[identifier] = {}
            for var, (bins, lo, hi, title) in self.AXES.items():
                col = f"{sel}_{var}_{t}"
                d[identifier][f"hist_{var}"] = rdf.Histo2D(
                    (col, f"{col};layer;{title}", *layer, bins, lo, hi),
                    f"{sel}_layer_{t}", col)
        return d



class Residuals:
    """KF residuals and pulls w.r.t. the true entry point, as 2D histograms vs layer.

    truth          : applied to every plot. {sim}_<col>[m] = truth particle matched to the KF track
    conditions     : per track. {reco}_<col>[i] = KF track, {sim}_<col>[m] = its matched truth particle
    conditions_hit : per hit.   {hits}_<col>
    """

    AXES = {                       # bins, lo, hi, axis title
        "resX":  (100, -5, 5, "x_{KF} - x_{true} [cm]"),
        "resY":  (100, -5, 5, "y_{KF} - y_{true} [cm]"),
        "pullX": (100, -5, 5, "pull x"),
        "pullY": (100, -5, 5, "pull y"),
    }

    # same selection as the sim2reco one in Efficiency
    TRUTH = (
        "{sim}_isSignal[m] == 1 && abs({sim}_pdgId[m]) == 13 && "
        "{sim}_isDenominator[m] == 1 && {sim}_isSignalSeed[m] == 1 && "
        "{sim}_crossesCaloBoundary[m] == 1 && {sim}_isLevel_caloBoundary[m] && "
        "{sim}_nTruthCaloHits[m] > 0"
    )

    def __init__(self, track_sel, hit_sel, tag="base", scale=0.1, truth=TRUTH, filter_suffix=None):
        self.filter_suffix = filter_suffix   # e.g. "good": keep only hits with {hits}_good (Filters/filters.py)
        self.track_sel = track_sel
        self.hit_sel = hit_sel
        self.truth = truth
        self.tag = tag
        self.scale = scale         # PCaloHits mm -> cm; 1 if your branch already stores cm
        self.names = {}

    @staticmethod
    def _name(hit_assoc):
        return f"{hit_assoc.recoLink.children.head}2{hit_assoc.simLink.children.head}"

    def make_residuals(self, rdf, hit_assoc):
        """One entry per KF hit, so the columns stay aligned with layer, dtype, ..."""
        hits = hit_assoc.recoLink.children.head
        pcalo = hit_assoc.simLink.children.head
        name, t = self._name(hit_assoc), self.tag
        idx = f"{name}_matched_flag_{t}"       # index into PCaloHits, -1 = none

        rdf = rdf.Define(f"{name}_valid_{t}",
                         f"{idx} >= 0 && {hits}_covXX > 0 && {hits}_covYY > 0")
        for c in "XY":
            rdf = rdf.Define(f"{name}_res{c}_{t}", f"""
            ROOT::VecOps::RVec<float> out({idx}.size(), 0.f);
            for (std::size_t j = 0; j < out.size(); ++j)
                if ({idx}[j] >= 0)
                    out[j] = {hits}_tsos{c}[j] - {self.scale} * {pcalo}_{c.lower()}[{idx}[j]];
            return out;
            """)
            rdf = rdf.Define(f"{name}_pull{c}_{t}", f"""
            ROOT::VecOps::RVec<float> out({idx}.size(), 0.f);
            for (std::size_t j = 0; j < out.size(); ++j)
                if ({name}_valid_{t}[j])
                    out[j] = {name}_res{c}_{t}[j] / std::sqrt({hits}_cov{c}{c}[j]);
            return out;
            """)
        return rdf

    def mask_hits(self, rdf, hit_assoc, condition, column_name):
        """Flag the hits of all KF tracks that pass the truth and the track condition."""
        reco, sim = hit_assoc.recoLink, hit_assoc.simLink
        cond = f"({self.truth}) && ({condition})".format(reco=reco.parent.head, sim=sim.parent.head)
        best = f"{hit_assoc.assoc.match.head}_idx_{self.tag}"
        return rdf.Define(column_name, f"""
        ROOT::VecOps::RVec<int> out({reco.children.head}_layer.size(), 0);
        for (std::size_t i = 0; i < {reco.offset}.size(); ++i) {{
            const std::size_t m = {best}[i];
            if (m >= {sim.offset}.size()) continue;      // no match, so no residual either
            if (!({cond})) continue;
            const std::size_t o = {reco.offset}[i], n = {reco.count}[i];
            for (std::size_t j = o; j < o + n; ++j) out[j] = 1;
        }}
        return out;
        """)

    def define(self, rdf, hit_assoc):
        if hit_assoc.direction != "reco2sim":
            return rdf
        hits = hit_assoc.recoLink.children.head
        name, t = self._name(hit_assoc), self.tag
        rdf = self.make_residuals(rdf, hit_assoc)

        names = {}
        for track_sel in self.track_sel:
            tsellabel = track_sel.label
            tselcond = track_sel.condition
                            
            track_mask = f"{name}_{tsellabel}_trackMask_{t}"
            rdf = self.mask_hits(rdf, hit_assoc, tselcond, track_mask)
            for hit_sel in self.hit_sel:
                hsellabel = hit_sel.label
                hselcond = hit_sel.condition                
                
                sel = f"{name}_{tsellabel}_{hsellabel}"
                
                mask = f"{sel}_mask_{t}"
                good = f" && {hits}_{self.filter_suffix}" if self.filter_suffix else ""
                rdf = rdf.Define(mask, f"{track_mask} && {name}_valid_{t} && ({hselcond.format(hits=hits)}){good}")
                rdf = rdf.Define(f"{sel}_layer_{t}", f"{hits}_layer[{mask}]")
                for var in self.AXES:
                    rdf = rdf.Define(f"{sel}_{var}_{t}", f"{name}_{var}_{t}[{mask}]")               
                
                identifier = ()
                for i in track_sel.identifier():
                    identifier=identifier+(i,)
                for i in hit_sel.identifier():
                    identifier=identifier+(i,)
                
                names[identifier] = sel
        self.names[name] = names
        return rdf

    def book(self, rdf, hit_assoc):
        if hit_assoc.direction != "reco2sim":
            return {}
        t, d = self.tag, {}
        layer = get_axis("layer")
        for identifier in self.names[self._name(hit_assoc)].keys():
            d[identifier] = {}
            for var, (bins, lo, hi, title) in self.AXES.items():
                sel = self.names[self._name(hit_assoc)][identifier]
                col = f"{sel}_{var}_{t}"
                
                d[identifier].update({f"hist_{var}": rdf.Histo2D(
                    (col, f"{col};layer;{title}", *layer, bins, lo, hi),
                    f"{sel}_layer_{t}", col)})
        return d

