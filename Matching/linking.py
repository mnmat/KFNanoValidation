
class RecHitMatching():

  def __init__(self, tag = "base", filter_suffix=None):
    self.tag = tag 
    self.filter_suffix = filter_suffix  # sim2reco: ignore KF hits with {hits}_{suffix} == 0

  def evaluate(direction):
      if direction == "sim2reco":
          return 1 # looks tracks labelled as true
      if direction == "reco2sim":
          return 0 # looks for truth labelled as not fake

  def match_hits(self,rdf,direction,hit_assoc,flag):
    if direction == "sim2reco":
        offset = hit_assoc.simLink.offset
        count = hit_assoc.simLink.count
        nobj = hit_assoc.simLink.parent.count
        name = f"{hit_assoc.simLink.head}"
        
        matchOffset = hit_assoc.recoLink.offset
        matchCount = hit_assoc.recoLink.count
    else:
        offset = hit_assoc.recoLink.offset
        count = hit_assoc.recoLink.count
        nobj = hit_assoc.recoLink.parent.count
        name = f"{hit_assoc.recoLink.head}"

        matchOffset = hit_assoc.simLink.offset
        matchCount = hit_assoc.simLink.count    

    flag = f"{hit_assoc.assoc.head}_{flag}_{self.tag}"
    bestMatch = f"{hit_assoc.assoc.match.head}_idx_{self.tag}"    # e.g. "Truth2HGCTrack_match_idx"
    detid = hit_assoc.obj_identifier
    matchDetid = hit_assoc.match_identifier

    skip = ""
    if self.filter_suffix and direction == "sim2reco":
        skip = f"if (!{hit_assoc.recoLink.children.head}_{self.filter_suffix}[k]) continue;"

    loop = f"""
      const auto& nobj       = {nobj};
      const auto& offset     = {offset};
      const auto& count      = {count};
      const auto& flag       = {flag};
      const auto& identifier = {detid};

      const auto& bestMatch        = {bestMatch};
      const auto& match_offset     = {matchOffset};
      const auto& match_count      = {matchCount};
      const auto& match_identifier = {matchDetid};

      ROOT::VecOps::RVec<int> out_q(identifier.size(), {0 if direction == "sim2reco" else 1});   // one entry per hit, all 0 (sim2reco means not found, reco2sim means fake)
      for (std::size_t i = 0; i < static_cast<std::size_t>(nobj); ++i) {{
          if (flag[i] != {1 if direction == "sim2reco" else 0}) continue;                        // if track not associated, stays 0 (sim2reco), if track is fake, stays 1 (reco2sim)

          // 1) Get the detids of the best match's hits
          const std::size_t m  = bestMatch[i];
          const std::size_t mo = match_offset[m];
          const std::size_t mn = match_count[m];
          std::vector<std::decay_t<decltype(match_identifier[0])>> match_ids;
          match_ids.reserve(mn);
          for (std::size_t k = mo; k < mo + mn; ++k) {{
              {skip}
              match_ids.push_back(match_identifier[k]);
          }}
          std::sort(match_ids.begin(), match_ids.end());

          // 2) Flag this object's hits whose detid also appears in the match
          const std::size_t o = offset[i];
          const std::size_t n = count[i];
          for (std::size_t j = o; j < o + n; ++j) {{
              if (std::binary_search(match_ids.begin(), match_ids.end(), identifier[j]))
                  out_q[j] = {1 if direction == "sim2reco" else 0}; // if detid found, then sim2reco is 1 (found) and reco2sim is 0 (not fake)
          }}
      }}
      return out_q;
      """

    return rdf.Define(f"{name}_matched_flag_{self.tag}",loop)

  def mask_double_counted_hits(self,rdf,hit_assoc,flag):
    offset = hit_assoc.simLink.offset
    count = hit_assoc.simLink.count
    nobj = hit_assoc.simLink.parent.count
    name = f"{hit_assoc.simLink.head}"
    layer = f"{hit_assoc.simLink.children.head}_layer"


    flag = f"{hit_assoc.assoc.head}_{flag}_{self.tag}"


    hit_flag = f"{name}_matched_flag_{self.tag}"

    loop = f"""
    const auto& nobj       = {nobj};
    const auto& offset     = {offset};
    const auto& count      = {count};
    const auto& flag       = {flag};

    const auto& hit_flag = {hit_flag};
    const auto& layer = {layer};

    ROOT::VecOps::RVec<int> out_q(layer.size(), 0);   // one entry per hit, all 0 (sim2reco means not found, reco2sim means fake)
    for (std::size_t i = 0; i < static_cast<std::size_t>(nobj); ++i) {{
    //if (flag[i] != 1) continue;                        // if track not associated, stays 0 (sim2reco), if track is fake, stays 1 (reco2sim)

    const std::size_t o = offset[i];
    const std::size_t n = count[i];
    std::map<int, int> layer_map;
    for (std::size_t j = o; j < o + n; ++j) {{
        const std::size_t matched = hit_flag[j];
        const std::size_t l = layer[j];
        
        if (hit_flag[j]){{
            if (layer_map.count(l)){{
                out_q[layer_map[l]]=0;
            }}
            layer_map[l] = j;
            out_q[j] = 1;
        }}
        
        if (!layer_map.count(l)){{
            layer_map[l] = j;
            out_q[j] = 1; 
        }}
    }}
    }}
    return out_q;
    """
    return rdf.Define(f"{name}_matched_flag_no_double_counting_{self.tag}",loop)

  def define(self,rdf, hit_assoc,flag="flag"):
      
    #     flag = "HGCTrack2Truth_match_flag"

    direction = hit_assoc.direction
    rdf = self.match_hits(rdf,direction,hit_assoc,flag)
    if direction == "sim2reco":
        rdf = self.mask_double_counted_hits(rdf,hit_assoc,flag)
    return rdf