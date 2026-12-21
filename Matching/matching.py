from abc import ABC, abstractmethod
from DataReader.datareader import Collection, Association

THRESHOLD = {
    "ScoreStrategy": {"sim2reco": 0.5, "reco2sim": 0.6}
} 


class MatchingStrategy(ABC):
    name = "base"
    
    def __init__(self,tag = "base", threshold = THRESHOLD, denom=None, filter_suffix=None):
        self.threshold = threshold
        self.denom = denom          # source raw-energy branch, only needed by some strategies
        self.tag = tag
        self.filter_suffix = filter_suffix  # sim2reco: skip reco candidates with {reco}_{suffix} == 0

    @abstractmethod
    def quality_expr(self) -> str: ...
    @abstractmethod
    def worst_quality(self) -> str: ...
    @abstractmethod
    def is_better_expr(self) -> str: ...
    @abstractmethod
    def passes_expr(self, threshold: float) -> str: ...

    def flag_expr(self,direction) -> str:
        if direction == "sim2reco":
            return "best_idx >= 0 ? 1 : 0"
        elif direction == "reco2sim":
            return "best_idx < 0 ? 1 : 0"

    def define(self, rdf, a):    
        out_name = f"{a.match.head}"
        
        if a.direction == "sim2reco":
            branches = a.sim.branches
        elif a.direction == "reco2sim":
            branches = a.reco.branches

        threshold = self.threshold[self.name][a.direction]
            
            
        branches = branches + [f"{out_name}_idx",f"{out_name}_quality",f"{out_name}_flag"]
        out = Collection(
            head = f"{a.head}_match",
            count = a.count,
            branches = branches
        )
        
        skip = ""
        if self.filter_suffix and a.direction == "sim2reco":
            skip = f"if (!{a.reco.head}_{self.filter_suffix}[lidx[l]]) continue;"
        denom_decl = (f"const auto& edenom = {self.denom};" if self.denom
                      else "const ROOT::VecOps::RVec<float> edenom;")

        loop = f"""
        const auto& cnt    = {a.count};
        const auto& lidx   = {a.index};
        const auto& lscore = {a.score};
        const auto& lshare = {a.shared};
        {denom_decl}
        const int nobj = (int){a.nobj};
        const int ncnt = (int)cnt.size();
        ROOT::VecOps::RVec<int>   out_idx;  out_idx.reserve(nobj);
        ROOT::VecOps::RVec<float> out_q;    out_q.reserve(nobj);
        ROOT::VecOps::RVec<int>   out_flag; out_flag.reserve(nobj);
        int offset = 0;
        for (int i = 0; i < nobj; ++i) {{
            const int c = (i < ncnt) ? (int)cnt[i] : 0;
            int   best_idx = -1;
            float best     = {self.worst_quality()};
            const float denom = (i < (int)edenom.size()) ? edenom[i] : 0.f;
            for (int j = 0; j < c; ++j) {{
                const int   l      = offset + j;
                {skip}
                const float score  = lscore[l];
                const float shared = lshare[l];
                const float q      = {self.quality_expr()};
                if ({self.is_better_expr()}) {{ best = q; best_idx = lidx[l]; }}
            }}
            const float best_q = best;
            if (!({self.passes_expr(threshold)})) best_idx = -1;
            out_idx.push_back(best_idx);
            out_q.push_back(best_q);
            out_flag.push_back({self.flag_expr(a.direction)});
            offset += c;
        }}
        return std::make_tuple(out_idx, out_q, out_flag);
       """
        return (rdf.Define(f"{out_name}_col", loop)
                   .Define(f"{out_name}_idx_{self.tag}",     f"std::get<0>({out_name}_col)")
                   .Define(f"{out_name}_quality_{self.tag}", f"std::get<1>({out_name}_col)")
                   .Define(f"{out_name}_flag_{self.tag}",    f"std::get<2>({out_name}_col)"))

     
        
class ScoreStrategy(MatchingStrategy):
    name = "ScoreStrategy"

    def quality_expr(self) -> str:
        return "score"

    def worst_quality(self) -> str:
        return "9999.f"

    def is_better_expr(self) -> str:
        return "q < best"

    def passes_expr(self, threshold: float) -> str:
        return f"best_q < {threshold}f"