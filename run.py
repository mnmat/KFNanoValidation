import numpy as np
import pandas as pd
import os
import uproot
import awkward as ak
import ROOT
import pdb

from DataReader.datareader import *
from Helpers.axes import *
from Helpers.helpers import *
from Matching.matching import *
from Matching.linking import *
from Matching.seedmatching import *
from Matching.pcalohits import *
from Modules.modules import *
from Plotting.plotting import *
from Plotting.fitting import *
from Langaus.helpers import *

ROOT.gROOT.ProcessLine('gErrorIgnoreLevel = kWarning;')

RECO = ["HGCTrack"]
SIM = ["TruthParticle"]
SEED     = ["GeneralTrack"]
SEED_ASSOC = ["GeneralTrack2Truth","Truth2GeneralTrack"]
ASSOC = ["Truth2HGCTrack","HGCTrack2Truth"]
RECO_HITS = ["HGCTrackRecHits"]
SIM_HITS = ["TruthCaloHits"]
PCALO_HITS = ["PCaloHits"]


ETAS = [1.5,1.7,1.9,2.1,2.3,2.5,2.7,2.9,3.0,3.1]
PTS = [1,3,5,10,15,20,50,100]
LAYERS = np.linspace(1,47,47).astype(int)
DTYPES = [0,1,2,3]
MIN_ENTRIES_LANGAUS = 50  # skip Langaus fits/plots below this (many layer/dtype slices are empty by geometry)

def get_hiteff_conditions_and_labels(etas,pts):
  conds = []
  labels = []
  for i in range(len(etas)-1):
      eta_min = etas[i]
      eta_max = etas[i+1]
      for j in range(len(pts)-1):
          pt_min = pts[j]
          pt_max = pts[j+1]
          
          label = f"eta_{eta_str(eta_min)}_{eta_str(eta_max)}_pt_{pt_min}_{pt_max}"

          conditions = [f"abs(TruthParticle_eta[i]) >= {eta_min}", f"abs(TruthParticle_eta[i]) < {eta_max}",
                            f"TruthParticle_pt[i] >= {pt_min}", f"TruthParticle_pt[i] < {pt_max}"]
          # conditions = ["true", "true"]

          cond_expr = " && ".join(f"({c})" for c in conditions)
          
          conds.append(cond_expr)
          labels.append(label)
  return conds, labels


def main(path="/Users/markmatthewman/Projects/PhD/KFNanoValidation/Samples/", outdir="./Output"):
  """Run the full validation on {path}/step3_nano_*.root, write plots to outdir.
  Returns the residual summary table (used by tests/test_golden.py)."""
  # other inputs:
  # path = "/eos/cms/store/group/dpg_hgcal/comm_hgcal/mmatthew/ME0/CMSSW_20_1_0_pre5/KFv1/Experiment/TestNanoVal/0PU"
  # path = "/eos/cms/store/group/dpg_hgcal/comm_hgcal/mmatthew/Integration/CMSSW_20_1_0_pre5/KFv1/Experiments/TestNanoValPcalo/0PU"

  tree = "Events"

  rdf = ROOT.RDataFrame(tree, f"{path}/step3_nano_*.root")
  rdf = energy_scaling(rdf)

  eta_axis = RangeAxis("eta","abs({sim}_eta[m])", ETAS)
  pt_axis = RangeAxis("pt","{sim}_pt[m]",PTS)
  dtype_axis = ValueAxis("dtype","{hits}_dtype",DTYPES,labels=["Si120", "Si200", "Si300", "Sc"])

  hit_sel = make_selections([dtype_axis])

  axes = [eta_axis, pt_axis]
  track_sel = make_selections(axes)

  # Setup Objects

  all_columns = [str(c) for c in rdf.GetColumnNames()]
  seed_dict = {name: Collection(name, f"n{name}", columns_for(name, all_columns)) for name in SEED}
  reco_dict  = {name: Collection(name, f"n{name}", columns_for(name,all_columns)) for name in RECO}
  sim_dict   = {name: Collection(name, f"n{name}", columns_for(name,all_columns)) for name in SIM}
  assoc_dict = {name: Collection(name, f"n{name}", columns_for(name,all_columns)) for name in ASSOC}
  seed_assoc_dict = {name: Collection(name, f"n{name}", columns_for(name,all_columns)) for name in SEED_ASSOC}
  reco_hit_dict  = {name: Collection(name, f"n{name}", columns_for(name,all_columns)) for name in RECO_HITS}
  sim_hit_dict  = {name: Collection(name, f"n{name}", columns_for(name,all_columns)) for name in SIM_HITS}
  if PCALO_HITS:
    pcalo_hit_dict  = {name: Collection(name, f"n{name}", columns_for(name,all_columns)) for name in PCALO_HITS}

  # Build Connections

  associations = build_associations(assoc_dict, reco_dict, sim_dict)
  seed_assocs = build_associations(seed_assoc_dict, seed_dict, sim_dict)
  recohitLinks = build_links(reco_dict,reco_hit_dict)
  simhitLinks = build_links(sim_dict, sim_hit_dict)
  pcalohitLinks = build_links(sim_dict, pcalo_hit_dict)
  hit_associations = build_hit_associations(associations,recohitLinks,simhitLinks)
  if PCALO_HITS:
    pcalohit_associations = build_hit_associations(associations,recohitLinks,pcalohitLinks,identifier="layer",sim_link_key = "TruthParticle2PCaloHits")

  seed_links        = build_seed_links(reco_dict, seed_dict)
  seed_associations = build_seed_associations(seed_assocs, seed_links)

  # Connections

  ## Matching Truth <-> Reco
  matching = ScoreStrategy()
  for association in associations:
    rdf = matching.define(rdf,association)
  for association in seed_assocs:
    rdf = matching.define(rdf, association)

  ## Linking Collections
  hit_matching = RecHitMatching()
  for hit_association in hit_associations:
    rdf = hit_matching.define(rdf, hit_association)

  ## Seed Matching
  seed_matching = SeedMatching()
  for sa in seed_associations:
      rdf = seed_matching.define(rdf, sa)

  ## PCaloHit Matching
  if PCALO_HITS:
    pcalohit_matching = PCaloHitMatching()
    for pcalohit_association in pcalohit_associations:
      rdf = pcalohit_matching.define(rdf,pcalohit_association)

  # Modules

  ## Track Efficiency
  eff = Efficiency()
  book_eff = []
  for key in ["eta","energy","pt"]:
    rdf = eff.define(rdf,associations[0],key,associations[0].match.branches[-1])
    book_eff.append(eff.book(rdf,associations[0],key))
  for key in ["eta"]:
    rdf = eff.define(rdf,associations[1],key,associations[1].match.branches[-1])
    book_eff.append(eff.book(rdf,associations[1],key))
  result_eff = {}
  for book in book_eff:
    result_eff.update(book)


  ## Seed Matching Track EFficiency
  book_seed_eff = []
  for key in ["eta","energy","pt"]:
    rdf = eff.define(rdf,seed_associations[1],key,seed_associations[1].match.branches[-1])
    book_seed_eff.append(eff.book(rdf,seed_associations[1],key))
  for key in ["eta"]:
    rdf = eff.define(rdf,seed_associations[0],key,seed_associations[0].match.branches[-1])
    book_seed_eff.append(eff.book(rdf,seed_associations[0],key))
  result_seed_eff = {}
  for book in book_seed_eff:
    result_seed_eff.update(book)


  ## Hit Efficiency
  conds, labels = get_hiteff_conditions_and_labels(ETAS,PTS) # TODO: generalize and move
  module = HitEfficiency(conds,labels)
  book_hit_eff = []
  for hit_association in hit_associations:
    rdf = module.define(rdf,hit_association)
    book_hit_eff.append(module.book(rdf,hit_association))
  result_hit_eff = {}
  for book in book_hit_eff:
    result_hit_eff.update(book)

  ## Langaus Plots
  # per hit: sensor type; layer is the x axis of the 2D histogram
  module = Langaus(hit_sel)
  book_langaus = []
  for key in recohitLinks.keys():
    kfHitLinks = recohitLinks[key]
    rdf = module.define(rdf,kfHitLinks)
    book_langaus.append(module.book(rdf,kfHitLinks))
  result_langaus = {}
  for book in book_langaus:
    result_langaus.update(book)

  residuals = Residuals(track_sel, hit_sel)  
  res_hists = {}
  for pcalohit_association in pcalohit_associations:
      rdf = residuals.define(rdf, pcalohit_association)           # residuals, pulls and cuts
      res_hists.update(residuals.book(rdf, pcalohit_association))


  # Summary tables
  fitter = GaussFit()
  df_res = write_summary_table(res_hists,fitter,selection="pull")
  fitter = LangausFit()
  df_lan = write_summary_table(result_langaus,fitter,selection="energy")


  # Plotting
  plotter = Plotter()  # PNG only; Plotter(formats=("png", "pdf")) for final plots

  outdir_ = f"{outdir}/TrackEfficiency"
  create_dirs(outdir_,True)
  for key in result_eff.keys():
    histos = result_eff[key]
    plotter.efficiency(histos["pass"],histos["total"],outdir_,key)

  outdir_ = f"{outdir}/SeedTrackEfficiency"
  create_dirs(outdir_,True)
  for key in result_seed_eff.keys():
    histos = result_seed_eff[key]
    plotter.efficiency(histos["pass"],histos["total"],outdir_,key)

  outdir_ = f"{outdir}/HitEfficiency"
  create_dirs(outdir_,True)
  for key in result_hit_eff.keys():
    histos = result_hit_eff[key]
    plotter.efficiency(histos["pass"],histos["total"],outdir_,key)

  outdir_ = f"{outdir}/HitEfficiencyNoDouble"
  create_dirs(outdir_,True)
  for key in result_hit_eff.keys():
    histos = result_hit_eff[key]
    if "total_no_double_counting" in histos.keys():
      plotter.efficiency(histos["pass"],histos["total_no_double_counting"],outdir_,key)

  outdir_ = f"{outdir}/Langaus"
  create_dirs(outdir_,True)
  for identifier, hists in result_langaus.items():
    label = "_".join(f"{k}_{v}" for axis in identifier for k, v in axis)   # identifier: one tuple of (name, value) pairs per axis
    for layer, h in residuals.slices(hists["hist_energy"], min_entries=MIN_ENTRIES_LANGAUS).items():
      plotter.langaus(h,outdir_,f"layer_{layer}_{label}")

  outdir_ = f"{outdir}/Residuals"
  for identifier, hists in res_hists.items():
      coords = dict(pair for axis in identifier for pair in axis)
      label = "_".join(f"{k}_{v}" for k, v in coords.items())
      legend = slice_title(coords, [k for k in coords if not k.endswith(DESCRIPTIVE)])   # e.g. "2.5 <= eta < 2.7, 20 <= pt < 50, Si300"
      for hname, h2 in hists.items():
          var = hname.removeprefix("hist_")
          is_pull = var.startswith("pull")
          fitter  = GaussFit() if is_pull else None
          xlabel  = var if is_pull else f"{var} [cm]"
          for layer, h in residuals.slices(h2, min_entries=10).items():
              plotter.hist1d(h, outdir_, f"{var}_layer{layer}_{label}", fitter, xlabel=xlabel,
                            label=f"layer {layer}\n{legend}")

  table_view(plotter, df_res, ["layer"], f"{outdir}/ResidualSummary", "Residuals")
  table_view(plotter, df_lan, ["layer"], f"{outdir}/LangausSummary", "Langaus")


  return df_res

if __name__ == '__main__':
  main()