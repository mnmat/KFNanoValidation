import pandas as pd
import numpy as np
import ROOT
import os

LANGAUS_CPP = os.path.join(os.path.dirname(__file__), "langaus.cpp")
if not hasattr(ROOT, "langaus"):                       # load only once per session
    ROOT.gInterpreter.LoadMacro(LANGAUS_CPP)           # returns nothing; check the result instead
    if not hasattr(ROOT, "langaus"):
        raise RuntimeError(f"could not load {LANGAUS_CPP}")


def calcWeights(weightsPerLayer): 
    res = [sum(wei)/2. for wei in zip(weightsPerLayer[:], weightsPerLayer[1:] + [weightsPerLayer[-1]])] 
    res[0] = dummy_weight; 
    return res;   

dummy_weight = 0.0
weightsPerLayer_V16 = [dummy_weight,5.55,12.86,9.4,12.86,
                       9.4,12.86,9.4,12.86,9.4,
                       12.86,9.4,12.86,9.4,12.86,
                       9.4,12.86,9.4,12.86,13.54,
                       12.86,13.54,12.86,13.54,12.86,
                       13.54,12.86,58.63,60.7,60.7,
                       60.7,60.7,60.7,60.7,60.7,
                       60.7,60.7,60.7,83.08,83.08,
                       83.43,83.61,83.61,83.61,83.61,
                       83.61,83.61,83.61]

dEdX_v16 = {
    "weights" : calcWeights(weightsPerLayer_V16),

    "weightsNose" : [0.0,   # there is no layer zero
                              39.500245, # MeV
                              39.756638,
                              39.756638,
                              39.756638,
                              39.756638,
                              66.020266,
                              92.283895,
                              92.283895]
}

w = dEdX_v16["weights"]
w = pd.DataFrame(w).reset_index()
w = w.rename(columns={"index":"Layer",0:"Weight"})

thicknessCorrection = [0.75, 0.76, 0.75, 0.85, 0.85, 0.84] 
sciThicknessCorrection =  0.69

weights = calcWeights(weightsPerLayer_V16)          # same as dEdX_v16["weights"]

def cpp_list(xs):
    return ", ".join(f"{x:.10g}" for x in xs)

if not hasattr(ROOT, "hgc"):                        # Declare only once per session
    ROOT.gInterpreter.Declare(f"""
    namespace hgc {{
    const std::vector<double> kLayerWeights = {{ {cpp_list(weights)} }};
    const std::vector<double> kSiThickCorr  = {{ {cpp_list(thicknessCorrection)} }};
    constexpr double kSciThickCorr = {sciThicknessCorrection};
    constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();

    // Sensor type -> index into kSiThickCorr (0: Si 120, 1: Si 200, 2: Si 300), 3: scintillator.
    // ADAPT the encoding to your branch.
    inline int sensorIndex(int dtype) {{
        switch (dtype) {{
            case 0: return 0;   // Si 120
            case 1: return 1;   // Si 200
            case 2: return 2;   // Si 300
            case 3: return 3;   // Sc
            default: return -1;
        }}
    }}

    inline double thicknessCorr(int layer, int dtype) {{
        const int s = sensorIndex(dtype);
        if (s == 3) return kSciThickCorr;
        if (s < 0)  return kNaN;                      // unknown type -> NaN, like the pandas version
        return kSiThickCorr[layer > 26 ? s + 3 : s];  // layer > 26 uses the second set of corrections
    }}

    template <typename E, typename L, typename D>
    ROOT::RVecD energyScaling(const E& e, const L& layer, const D& dtype) {{
        ROOT::RVecD out(e.size());
        for (std::size_t k = 0; k < e.size(); ++k) {{
            const int l = layer[k];
            if (l < 0 || l >= static_cast<int>(kLayerWeights.size())) {{ out[k] = kNaN; continue; }}
            out[k] = e[k] * 1e3 / kLayerWeights[l] * thicknessCorr(l, dtype[k]);
        }}
        return out;
    }}
    }}
    """)

def energy_scaling(rdf, prefix="HGCTrackRecHits", keys=("e",), suffix="_uncalib"):
    for key in keys:
        rdf = rdf.Define(f"{prefix}_{key}{suffix}",
                         f"hgc::energyScaling({prefix}_{key}, {prefix}_layer, {prefix}_dtype)")
    return rdf