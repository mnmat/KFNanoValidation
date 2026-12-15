class PCaloHitMatching():
  def __init__(self, tag = "base"):
    self.tag = tag

  def define(self,rdf,hit_assoc,flag="flag"):
    direction = hit_assoc.direction
    if direction != "reco2sim":
      return rdf
  
    reco, sim = hit_assoc.recoLink, hit_assoc.simLink
    hits      = reco.children.head      # HGCTrackRecHits
    pcalo     = sim.children.head       # PCaloHits
    name      = f"{hits}2{pcalo}"
    flag      = f"{hit_assoc.assoc.match.head}_{flag}_{self.tag}"
    bestMatch = f"{hit_assoc.assoc.match.head}_idx_{self.tag}"

    loop = f"""
    const auto& flag      = {flag};
    const auto& bestMatch = {bestMatch};
    const auto& offset    = {reco.offset};
    const auto& count     = {reco.count};
    const auto& layer     = {hits}_layer;
    const auto& simOffset = {sim.offset};
    const auto& simCount  = {sim.count};
    const auto& simLayer  = {pcalo}_layer;

    ROOT::VecOps::RVec<int> out(layer.size(), -1);       // -1: no true position
    for (std::size_t i = 0; i < offset.size(); ++i) {{    // KF tracks
      if (flag[i] != 0) continue;                      // fake track
      const std::size_t m = bestMatch[i];
      if (m >= simOffset.size()) continue;             // no match
      if (std::abs(TruthParticle_pdgId[m]) != 13) continue;

      const std::size_t so = simOffset[m], sn = simCount[m];
      for (std::size_t j = offset[i]; j < offset[i] + count[i]; ++j) {{   // KF hits
          for (std::size_t k = so; k < so + sn; ++k) {{                   // PCaloHits
              if (simLayer[k] == layer[j]) {{
                  out[j] = k;
                  break;                               // first = entry point
              }}
          }}
      }}
    }}
    return out;
    """

    return rdf.Define(f"{name}_matched_flag_{self.tag}", loop)  