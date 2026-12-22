import json
import os


class Filter:
    """One filter per run. Defines {obj}_good per object and {hits}_good per hit (0/1); with no cuts every entry is 1.

    object_cuts : {collection: {name: condition}}, per object (track, seed, ...): {obj}_<col>
    hit_cuts    : {collection: {name: condition}}, per hit: {hits}_<col>
    A collection without an entry has no cuts of its own.
    A child is good only if its parent is: seed -> object (cut_objects with seed_link), object -> hit (cut_hits).
    The matching and the modules read {name}_{suffix} (argument filter_suffix).
    to_json writes the cuts and the expressions actually defined, for the output folder.
    """

    def __init__(self, object_cuts=None, hit_cuts=None, suffix="good"):
        self.object_cuts = object_cuts or {}
        self.hit_cuts = hit_cuts or {}
        self.suffix = suffix
        self.expressions = {}   # {column: expression}, filled by cut_objects / cut_hits, in call order

    @staticmethod
    def _join(conditions):
        return " && ".join(f"({c})" for c in conditions)

    def _parent_good(self, rdf, parent):
        good = f"{parent}_{self.suffix}"
        if not rdf.HasColumn(good):
            raise RuntimeError(f"{good} not defined: call cut_objects on {parent} first")
        return good

    def cut_objects(self, rdf, collection, seed_link=None):
        """Tracks, seeds, ...: anything with columns {obj}_<col>.
        With seed_link, the object is good only if its seed is: run cut_objects on seed_link.seed first."""
        obj = collection.head
        conditions = []
        if seed_link is not None:
            good_seed = self._parent_good(rdf, seed_link.seed.head)
            conditions.append(f"Take({good_seed}, {seed_link.mapping}, 0)")    # the seed cut, for each object; 0 if the index is out of range
        conditions += [c.format(obj=obj) for c in self.object_cuts.get(obj, {}).values()]
        # a vector with one entry per object, also without cuts, so that children can Take from it
        expr = f"ROOT::RVecI({self._join(conditions)})" if conditions else f"ROOT::RVecI({collection.count}, 1)"
        return self._define(rdf, f"{obj}_{self.suffix}", expr)

    def cut_hits(self, rdf, link):
        """Hits of objects that pass cut_objects, and the hit cuts. Run cut_objects on link.parent first."""
        hits = link.children.head
        good_obj = self._parent_good(rdf, link.parent.head)
        conditions = [f"Take({good_obj}, {hits}_TrackIdx, 0)"]     # the object cut, for each hit; 0 if the index is out of range
        conditions += [c.format(hits=hits) for c in self.hit_cuts.get(hits, {}).values()]
        return self._define(rdf, f"{hits}_{self.suffix}", f"ROOT::RVecI({self._join(conditions)})")

    def _define(self, rdf, column, expr):
        self.expressions[column] = expr
        return rdf.Define(column, expr)

    def to_json(self, path):
        """Write the configured cuts and the defined expressions (with the seed -> object -> hit chain) to path."""
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w") as f:
            json.dump({"suffix": self.suffix, "object_cuts": self.object_cuts, "hit_cuts": self.hit_cuts,
                       "expressions": self.expressions}, f, indent=2)
