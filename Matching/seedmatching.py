class SeedMatching():
  def __init__(self, tag = "base", filter_suffix=None):
    self.tag = tag
    self.filter_suffix = filter_suffix  # sim2reco: ignore seeded objects with {obj}_{suffix} == 0

  def define(self, rdf, sa):
      src  = sa.seedAssoc.match.head      # e.g. GeneralTrack2Truth_match -> _idx, _quality, _flag
      link = sa.seedLink
      out  = sa.head
      tag = self.tag

      skip = ""
      if self.filter_suffix and sa.direction == "sim2reco":
          skip = f"if (!{link.obj.head}_{self.filter_suffix}[k]) continue;"

      if sa.direction == "reco2sim":
          # HGCTrack -> seed -> truth. Convention: flag 1 = fake (as in your MatchingStrategy)
          loop = f"""
          const auto& seedIdx = {link.mapping};
          const auto& sIdx    = {src}_idx_{tag};
          const auto& sQ      = {src}_quality_{tag};
          const auto& sFlag   = {src}_flag_{tag};

          const std::size_t nobj = seedIdx.size();
          ROOT::VecOps::RVec<int>   out_idx(nobj, -1);
          ROOT::VecOps::RVec<float> out_q(nobj, 9999.f);
          ROOT::VecOps::RVec<int>   out_flag(nobj, 1);          // default: fake (no valid seed)
          for (std::size_t i = 0; i < nobj; ++i) {{
              const int s = seedIdx[i];
              if (s < 0 || static_cast<std::size_t>(s) >= sIdx.size()) continue;
              out_idx[i]  = sIdx[s];
              out_q[i]    = sQ[s];
              out_flag[i] = sFlag[s];
          }}
          return std::make_tuple(out_idx, out_q, out_flag);
          """
      else:
          # truth -> best seed -> HGCTrack seeded by it. Convention: flag 1 = found
          loop = f"""
          const auto& seedIdx = {link.mapping};
          const auto& sIdx    = {src}_idx_{tag};
          const auto& sQ      = {src}_quality_{tag};
          const auto& sFlag   = {src}_flag_{tag};
          const std::size_t nseed = {link.seed.count};

          // Invert the mapping: seed -> HGCTrack (first good one wins if several share a seed)
          ROOT::VecOps::RVec<int> seed2obj(nseed, -1);
          for (std::size_t k = 0; k < seedIdx.size(); ++k) {{
              {skip}
              const int s = seedIdx[k];
              if (s >= 0 && static_cast<std::size_t>(s) < nseed && seed2obj[s] < 0) seed2obj[s] = k;
          }}

          const std::size_t nsim = sIdx.size();
          ROOT::VecOps::RVec<int>   out_idx(nsim, -1);
          ROOT::VecOps::RVec<float> out_q(nsim, 9999.f);
          ROOT::VecOps::RVec<int>   out_flag(nsim, 0);          // default: not found
          for (std::size_t i = 0; i < nsim; ++i) {{
              out_q[i] = sQ[i];
              const int s = sIdx[i];
              if (sFlag[i] != 1 || s < 0 || static_cast<std::size_t>(s) >= nseed) continue;  // no matched seed
              const int k = seed2obj[s];
              if (k < 0) continue;                                // seed matched, but no HGCTrack built from it
              out_idx[i]  = k;
              out_flag[i] = 1;
          }}
          return std::make_tuple(out_idx, out_q, out_flag);
          """

      return (rdf.Define(f"{out}_col", loop)
                .Define(f"{out}_idx_{tag}",     f"std::get<0>({out}_col)")
                .Define(f"{out}_quality_{tag}", f"std::get<1>({out}_col)")
                .Define(f"{out}_flag_{tag}",    f"std::get<2>({out}_col)"))