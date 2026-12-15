import numpy as np
import pandas as pd
import os
import uproot
import awkward as ak
import ROOT
import pdb

from DataReader.datareader import *
from Matching.matching import *
from Matching.linking import *
from Matching.seedmatching import *
from Matching.pcalohits import *
from Modules.modules import *
from Plotting.plotting import *
from Plotting.fitting import *
from Langaus.helpers import *

ROOT.gROOT.ProcessLine('gErrorIgnoreLevel = kWarning;')
ROOT.gROOT.ProcessLine('.L /eos/home-m/mmatthew/SWAN_projects/KF/KFv1/NanoAOD/KFNanoValidation/Langaus/langaus.cpp')
ROOT.gROOT.ProcessLine('langaus') # essentially reads the entire lines of the codes and PyROOT then makes a cpp executable out of it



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


def get_langaus_conditions_and_labels(layers,dtypes):
  conds = []
  labels = []
  for dtype in dtypes:
      for layer in layers:
          conditions = [f"HGCTrackRecHits_layer == {layer}",f"HGCTrackRecHits_dtype == {dtype}"]
          cond_expr = " && ".join(f"({c})" for c in conditions)
          conds.append(cond_expr)
          labels.append(f"layer_{layer}_dtype_{dtype}")
  return conds, labels

def main():

  path = "/eos/cms/store/group/dpg_hgcal/comm_hgcal/mmatthew/ME0/CMSSW_20_1_0_pre5/KFv1/Experiment/TestNanoVal/0PU"
  path = "/eos/cms/store/group/dpg_hgcal/comm_hgcal/mmatthew/Integration/CMSSW_20_1_0_pre5/KFv1/Experiments/TestNanoValPcalo/0PU"
  outdir = "/eos/home-m/mmatthew/www/test/KFNanoValPcalo/"

  tree = "Events"

  rdf = ROOT.RDataFrame(tree, f"{path}/step3_nano_*.root")
  rdf = energy_scaling(rdf)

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
  conds, labels = get_langaus_conditions_and_labels(LAYERS,DTYPES) # TODO: generalize and move
  module = Langaus(conds,labels)
  book_langaus = []
  for key in recohitLinks.keys():
    kfHitLinks = recohitLinks[key]
    rdf = module.define(rdf,kfHitLinks)
    book_langaus.append(module.book(rdf,kfHitLinks))
  result_langaus = {}
  for book in book_langaus:
    result_langaus.update(book)

  ## Residuals
  eta_edges = ETAS
  pt_edges = PTS

  # per track: pt and eta of the matched sim muon
  conditions, labels = [], []
  for e0, e1 in zip(eta_edges[:-1], eta_edges[1:]):
      for p0, p1 in zip(pt_edges[:-1], pt_edges[1:]):
          labels.append(f"eta{e0*10:.0f}to{e1*10:.0f}_pt{p0}to{p1}")
          conditions.append(
              f"abs({{sim}}_eta[m]) >= {e0} && abs({{sim}}_eta[m]) < {e1} && "
              f"{{sim}}_pt[m] >= {p0} && {{sim}}_pt[m] < {p1}"
          )

  # per hit: sensor type, in the order of the dtype numbering
  labels_hit     = ["Si120", "Si200", "Si300", "Sc"]
  conditions_hit = [f"{{hits}}_dtype == {i}" for i in range(len(labels_hit))]


  residuals = Residuals(conditions, labels, conditions_hit, labels_hit)  
  res_hists = {}
  for pcalohit_association in pcalohit_associations:
    rdf = residuals.define(rdf, pcalohit_association)           # residuals, pulls and cuts
    res_hists.update(residuals.book(rdf, pcalohit_association))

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
  for key in result_langaus.keys():
    histos = result_langaus[key]
    if histos["hist"].GetEntries() < MIN_ENTRIES_LANGAUS:
      continue
    plotter.langaus(histos["hist"],outdir_,key)

  for name, d in res_hists.items():
      coll, eta, pt, sensor, var, tag = name.rsplit("_", 5)
      is_pull = var.startswith("pull")
      folder  = f"{outdir}/{'pulls' if is_pull else 'residuals'}/{coll}/{eta}_{pt}/{sensor}"
      fitter  = GaussFit() if is_pull else None
      xlabel  = var if is_pull else f"{var} [cm]"

      for layer, h in residuals.slices(d["hist"], min_entries=10).items():
          plotter.hist1d(h, folder, f"{var}_layer{layer}", fitter, xlabel=xlabel,
                        label=f"{sensor}, layer {layer}\n{eta}, {pt}")

if __name__ == '__main__':
  main()