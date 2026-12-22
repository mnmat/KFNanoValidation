import pandas as pd
import ROOT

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
from Filters.filters import *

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
DTYPES = [0,1,2,3]
# Filter per collection; rejected seeds, tracks and hits count as never reconstructed. Empty = keep everything.
# A KF track is good only if its seed is, a hit only if its track is.
# e.g. OBJECT_CUTS = {"GeneralTrack": {"pt": "{obj}_pt < 2"}, "HGCTrack": {"nhits": "{obj}_nRecHits > 40"}} (HGCTrack_nhits is 0 in the current samples)
#      HIT_CUTS = {"HGCTrackRecHits": {"distance": "hypot({hits}_tsosX - {hits}_x, {hits}_tsosY - {hits}_y) < 0.3"}}
OBJECT_CUTS = {}
HIT_CUTS = {}
MIN_ENTRIES_LANGAUS = 50  # skip Langaus fits/plots below this (many layer/dtype slices are empty by geometry)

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

  # same binning from the KF track, for the modules that need no truth
  eta_axis_reco = RangeAxis("eta","abs({reco}_eta[i])", ETAS)
  pt_axis_reco = RangeAxis("pt","{reco}_pt[i]",PTS)

  hit_sel = make_selections([dtype_axis])

  axes = [eta_axis, pt_axis]
  track_sel = make_selections(axes)
  track_sel_reco = make_selections([eta_axis_reco, pt_axis_reco])

  # same binning from the truth particle itself, for loops over the truth particles (index i)
  eta_axis_sim = RangeAxis("eta","abs({sim}_eta[i])", ETAS)
  pt_axis_sim = RangeAxis("pt","{sim}_pt[i]",PTS)
  track_sel_sim = make_selections([eta_axis_sim, pt_axis_sim])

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

  # Filter: before the matching, so rejected objects cannot be matched. Order: seeds -> seeded objects -> hits

  reco_filter = Filter(OBJECT_CUTS, HIT_CUTS)
  for seed in seed_dict.values():
    rdf = reco_filter.cut_objects(rdf, seed)
  for seed_link in seed_links.values():
    rdf = reco_filter.cut_objects(rdf, seed_link.obj, seed_link=seed_link)
  for link in recohitLinks.values():
    rdf = reco_filter.cut_hits(rdf, link)
  reco_filter.to_json(f"{outdir}/filter.json")   # with the plots: which cuts produced them

  # Connections

  ## Matching Truth <-> Reco
  matching = ScoreStrategy(filter_suffix=reco_filter.suffix)
  for association in associations:
    rdf = matching.define(rdf,association)
  for association in seed_assocs:
    rdf = matching.define(rdf, association)

  ## Linking Collections
  hit_matching = RecHitMatching(filter_suffix=reco_filter.suffix)
  for hit_association in hit_associations:
    rdf = hit_matching.define(rdf, hit_association)

  ## Seed Matching
  seed_matching = SeedMatching(filter_suffix=reco_filter.suffix)
  for sa in seed_associations:
      rdf = seed_matching.define(rdf, sa)

  ## PCaloHit Matching
  if PCALO_HITS:
    pcalohit_matching = PCaloHitMatching()
    for pcalohit_association in pcalohit_associations:
      rdf = pcalohit_matching.define(rdf,pcalohit_association)

  # Modules

  ## Track Efficiency
  eff = Efficiency(filter_suffix=reco_filter.suffix)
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
  # each direction binned by the object its loop runs over: truth particles (sim2reco), KF tracks (reco2sim)
  module = HitEfficiency(selections={"sim2reco": track_sel_sim, "reco2sim": track_sel_reco}, filter_suffix=reco_filter.suffix)
  result_hit_eff = {}
  hit_eff_by_direction = {"sim2reco": {}, "reco2sim": {}}   # sim2reco: efficiency, reco2sim: fake rate (summary table names)
  for hit_association in hit_associations:
    rdf = module.define(rdf,hit_association)
    book = module.book(rdf,hit_association)
    result_hit_eff.update(book)
    hit_eff_by_direction[hit_association.assoc.direction].update(book)

  ## Langaus Plots
  # per hit: sensor type; layer is the x axis of the 2D histogram
  module = Langaus(track_sel_reco, hit_sel, filter_suffix=reco_filter.suffix)
  book_langaus = []
  for key in recohitLinks.keys():
    kfHitLinks = recohitLinks[key]
    rdf = module.define(rdf,kfHitLinks)
    book_langaus.append(module.book(rdf,kfHitLinks))
  result_langaus = {}
  for book in book_langaus:
    result_langaus.update(book)

  residuals = Residuals(track_sel, hit_sel)   # no filter: debugging view of the raw KF; position-based hit cuts would bias residuals and pulls
  res_hists = {}
  for pcalohit_association in pcalohit_associations:
      rdf = residuals.define(rdf, pcalohit_association)           # residuals, pulls and cuts
      res_hists.update(residuals.book(rdf, pcalohit_association))

  ## Uncertainty
  module = Uncertainty(track_sel_reco, hit_sel, filter_suffix=reco_filter.suffix)
  book_uncertainty = []
  for key in recohitLinks.keys():
    kfHitLinks = recohitLinks[key]
    rdf = module.define(rdf,kfHitLinks)
    book_uncertainty.append(module.book(rdf,kfHitLinks))
  result_uncertainty = {}
  for book in book_uncertainty:
    result_uncertainty.update(book)
  

  # Summary tables
  fitter = GaussFit()
  df_res = write_summary_table(res_hists,fitter,selection="pull")
  fitter = LangausFit()
  df_lan = write_summary_table(result_langaus,fitter,selection="energy",min_entries=MIN_ENTRIES_LANGAUS)
  df_unc = write_summary_table(result_uncertainty,MedianIQR())   # median: the distributions have a long upper tail
  df_hiteff = pd.concat([
      write_efficiency_table(hit_eff_by_direction["sim2reco"], {"hitEfficiency": ("pass", "total"),
                                                                "hitEfficiencyNoDouble": ("pass", "total_no_double_counting")}),
      write_efficiency_table(hit_eff_by_direction["reco2sim"], {"hitFakeRate": ("pass", "total")}),
  ], ignore_index=True)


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
    plotter.efficiency(histos["pass"],histos["total"],outdir_,identifier_label(key))

  outdir_ = f"{outdir}/HitEfficiencyNoDouble"
  create_dirs(outdir_,True)
  for key in result_hit_eff.keys():
    histos = result_hit_eff[key]
    if "total_no_double_counting" in histos.keys():
      plotter.efficiency(histos["pass"],histos["total_no_double_counting"],outdir_,identifier_label(key),
                         ylabel="Hit efficiency (no double counting)")


  plot_slices(plotter,result_langaus,f"{outdir}/Langaus",min_entries=MIN_ENTRIES_LANGAUS)
  plot_slices(plotter,res_hists,f"{outdir}/Residuals")
  plot_slices(plotter,result_uncertainty,f"{outdir}/Uncertainty")

  table_view(plotter, df_res, ["layer"], f"{outdir}/ResidualSummary", "Residuals")
  table_view(plotter, df_lan, ["layer"], f"{outdir}/LangausSummary", "Langaus")
  table_view(plotter, df_unc, ["layer"], f"{outdir}/UncertaintySummary", "Uncertainty", references=REFERENCES, logy=LOGY)
  table_view(plotter, df_hiteff, ["layer"], f"{outdir}/HitEfficiencySummary", "HitEfficiency")

  create2DMaps(plotter,df_res,["eta"],["layer"],f"{outdir}/ResidualMaps", "Residuals")  
  create2DMaps(plotter,df_lan,["eta"],["layer"],f"{outdir}/LangausMaps", "Langaus")
  create2DMaps(plotter,df_unc,["eta"],["layer"],f"{outdir}/UncertaintyMaps", "Uncertainty")
  create2DMaps(plotter,df_hiteff,["eta"],["layer"],f"{outdir}/HitEfficiencyMaps", "HitEfficiency")

  return {"Residuals": df_res, "Langaus": df_lan, "Uncertainty": df_unc, "HitEfficiency": df_hiteff}

if __name__ == '__main__':
  main()