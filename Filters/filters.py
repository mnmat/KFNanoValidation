class Filter:
    """One filter per run. Defines {obj}_good per object and {hits}_good per hit (0/1); with no cuts every entry is 1.

    object_cuts : {name: condition}, per object (track, seed, ...): {obj}_<col>
    hit_cuts    : {name: condition}, per hit: {hits}_<col>
    The modules AND {hits}_{suffix} into their hit mask (argument filter_suffix).
    """

    def __init__(self, object_cuts=None, hit_cuts=None, suffix="good"):
        self.object_cuts = object_cuts or {}
        self.hit_cuts = hit_cuts or {}
        self.suffix = suffix

    @staticmethod
    def _join(conditions):
        return " && ".join(f"({c})" for c in conditions)

    def cut_objects(self, rdf, collection):
        """Tracks, seeds, ...: anything with columns {obj}_<col>."""
        obj = collection.head
        cond = self._join(self.object_cuts.values()).format(obj=obj)
        # a vector with one entry per object, also without cuts, so that cut_hits can Take from it
        return rdf.Define(f"{obj}_{self.suffix}", f"ROOT::RVecI({cond})" if cond else f"ROOT::RVecI({collection.count}, 1)")

    def cut_hits(self, rdf, link):
        """Hits of objects that pass cut_objects, and the hit cuts. Run cut_objects on link.parent first."""
        obj, hits = link.parent.head, link.children.head
        good_obj = f"{obj}_{self.suffix}"
        if not rdf.HasColumn(good_obj):
            raise RuntimeError(f"{good_obj} not defined: call cut_objects on {obj} first")
        conditions = [f"Take({good_obj}, {hits}_TrackIdx, 0)"]     # the object cut, for each hit; 0 if the index is out of range
        conditions += [c.format(hits=hits) for c in self.hit_cuts.values()]
        return rdf.Define(f"{hits}_{self.suffix}", f"ROOT::RVecI({self._join(conditions)})")
