from dataclasses import dataclass
import itertools

@dataclass(frozen=True)
class Selection:
    coords: dict        # merged ax.coords(b) of every axis, e.g. {"eta_bin": 2, "eta_lo": 1.9, ...}
    condition: str
    label: str

    def identifier(self):
        return tuple(self.coords)


def make_selections(axes):
    out = []
    for bins in itertools.product(*(ax.bins() for ax in axes)):
        coords, conds = [], []
        label = ""
        for ax, b in zip(axes, bins):
            coords.append(ax.coords(b))
            conds.append(f"({ax.condition(b)})")
            label = f"{label}_{ax.name}_{b}"
        out.append(Selection(coords, " && ".join(conds),label))
    return out

@dataclass(frozen=True)
class ValueAxis:
    name: str
    expression: str          # e.g. "{hits}_layer"
    values: tuple
    labels: tuple = ()

    def bins(self):
        return range(len(self.values))

    def condition(self, i):
        return f"{self.expression} == {self.values[i]}"

    def coords(self, i):
        # every column of an axis is named {axis} or starts with {axis}_
        out = ((self.name, self.values[i]),)
        if self.labels:
            out += ((f"{self.name}_label", self.labels[i]),)
        return out
    
@dataclass(frozen=True)
class RangeAxis:
    name: str
    expression: str          # e.g. "abs({sim}_eta[m])"
    edges: tuple

    def bins(self):
        return range(len(self.edges) - 1)

    def condition(self, i):
        lo, hi = self.edges[i], self.edges[i + 1]
        return f"{self.expression} >= {lo} && {self.expression} < {hi}"

    def coords(self, i):     # columns for the summary table
        return ((f"{self.name}_bin", i), (f"{self.name}_lo", self.edges[i]), (f"{self.name}_hi", self.edges[i + 1]))
    