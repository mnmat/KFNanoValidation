from dataclasses import dataclass, field


RECO = ["HGCTrack"]
SIM = ["TruthParticle"]
ASSOC = ["Truth2HGCTrack","HGCTrack2Truth"]
RECO_HITS = ["HGCTrackRecHits"]
SIM_HITS = ["TruthCaloHits"]
        
ASSOCIATIONMAP = {"Truth":"TruthParticle"}
TRACK2HITMAP = {
    "HGCTrack" : "HGCTrack2HGCTrackRecHits",
    "TruthParticle": "TruthParticle2TruthCaloHits"
}
HIT2TRACKMAP = {
    "HGCTrackRecHits":"HGCTrack",
    "TruthCaloHits":"TruthParticle",
    "PCaloHits":"TruthParticle"
}

OBJ2SEEDMAP = {"HGCTrack": "GeneralTrack"}
SEED2OBJMAP = {"GeneralTrack": "HGCTrack"}


@dataclass
class Collection:
    head: str
    count: str
    branches: list[str] = field(default_factory=list)

        
def columns_for(name,all_columns):
    prefix = name + "_"
    cols = [c for c in all_columns if c.startswith(prefix)]
    if f"n{name}" in all_columns:
        cols.append(f"n{name}")
    return cols

@dataclass
class Association:
    head: str
    count: str
    index: str
    score: str
    shared: str
    reco: Collection
    sim: Collection
    direction: str
    nobj: str
    match : Collection
        
        
    def get_branches(self):
        if self.direction == "reco2sim":
            branches = self.reco.branches
        elif self.direction == "sim2reco":
            branches = self.sim.branches
        return branches + self.match.branches


@dataclass
class Link:
    head: str
    parent: Collection
    children: Collection
    count: str
    offset: str


@dataclass
class HitAssociation:
    direction: str
    recoLink: Link
    simLink: Link
    assoc: Association
    obj_identifier: str
    match_identifier: str

@dataclass
class SeedLink:
    head: str
    obj: Collection        # seeded object, e.g. HGCTrack
    seed: Collection       # seed, e.g. GeneralTrack
    mapping: str           # per-object seed index, e.g. HGCTrack_seedIdx


@dataclass
class SeedAssociation:
    head: str
    direction: str
    seedLink: SeedLink
    seedAssoc: Association   # matching between seed and truth, e.g. GeneralTrack2Truth
    reco: Collection         # the seeded object (HGCTrack); this field lets Efficiency work unchanged
    sim: Collection
    match: Collection


def build_seed_links(objs, seeds):
    seed_links = {}
    for obj_coll in objs.values():
        obj_name  = obj_coll.head
        seed_name = OBJ2SEEDMAP[obj_name]
        seed_links[f"{obj_name}2{seed_name}"] = SeedLink(
            head    = f"{obj_name}2{seed_name}",
            obj     = obj_coll,
            seed    = seeds[seed_name],
            mapping = f"{obj_name}_seedIdx",
        )
    return seed_links


def build_seed_associations(seed_assocs, seed_links):
    """seed_assocs: Associations between seed and truth (e.g. Truth2GeneralTrack, GeneralTrack2Truth),
    built with build_associations and already matched with ScoreStrategy."""
    out = []
    for a in seed_assocs:
        seed_name = a.reco.head                     # GeneralTrack
        obj_name  = SEED2OBJMAP[seed_name]          # HGCTrack
        link      = seed_links[f"{obj_name}2{seed_name}"]
        sim       = a.sim.head

        if a.direction == "sim2reco":
            key, nobj = f"{sim}2{obj_name}", a.sim.count
        else:
            key, nobj = f"{obj_name}2{sim}", link.obj.count

        head  = f"{key}_matchSeed"
        match = Collection(head, nobj, [f"{head}_idx", f"{head}_quality", f"{head}_flag"])
        out.append(SeedAssociation(head=head, direction=a.direction, seedLink=link,
                                   seedAssoc=a, reco=link.obj, sim=a.sim, match=match))
    return out


def build_associations(assoc_dict,reco_dict, sim_dict):
    associations = []
    for key in assoc_dict.keys():
        obj1, obj2 = key.split("2")
        if "Truth" in obj1:
            direction = "sim2reco"
            sim_coll = obj1
            rec_coll = obj2
            sim_coll = ASSOCIATIONMAP[sim_coll]
            nobj = sim_dict[sim_coll].count
        else:
            direction = "reco2sim"
            sim_coll = obj2
            rec_coll = obj1
            sim_coll = ASSOCIATIONMAP[sim_coll]
            nobj = reco_dict[rec_coll].count

    #     print(assoc_dict[key].branches)
    #     check_assoc(assoc_dict[key])
    
        match = Collection(f"{key}_match",nobj,[f"{key}_match_idx",f"{key}_match_quality",f"{key}_match_flag"])

        associations.append(Association(
           head = f"{key}_match",
           count = f"{key}_n{key}Links",
           index = f"{key}Links_index",
           score = f"{key}Links_score",
           shared = f"{key}Links_sharedEnergy",
           reco = reco_dict[rec_coll],
           sim = sim_dict[sim_coll],
           direction = direction,
           nobj = nobj,
           match = match))
    return associations
        
    
def build_hit_associations(associations, reco_links, sim_links,identifier="detid",sim_link_key = None):
    hit_associations = []
    for association in associations:
        direction = association.direction
        reco = association.reco.head
        sim = association.sim.head
        
        reco_link_key = TRACK2HITMAP[reco]
        reco_link = reco_links[reco_link_key]
    
        if not sim_link_key: # TODO: Find a solution to this. Potentially just renaming of the branches to Truth2TruthHits, KFTrack2KFTrackHits, so that I don't need the dictionary
            sim_link_key = TRACK2HITMAP[sim]
            sim_link = sim_links[sim_link_key]
        else:
            sim_link = sim_links[sim_link_key]
    
        if direction == "sim2reco":
            obj_identifier = f"{sim_link.children.head}_{identifier}"
            match_identifier = f"{reco_link.children.head}_{identifier}"
        else:
            obj_identifier = f"{reco_link.children.head}_{identifier}"
            match_identifier = f"{sim_link.children.head}_{identifier}"
    
    
        hitAssociation = HitAssociation(
            direction = direction,
            recoLink = reco_link,
            simLink = sim_link,
            assoc = association,
            obj_identifier = obj_identifier,
            match_identifier = match_identifier,
            )
        
        hit_associations.append(hitAssociation)
        
    return hit_associations


def build_links(parents, children):
    links = {}

    for children_key in children.keys():
        # TODO: Change the variable names for the counts and offsets in the NanoAODProducer to match the naming convention of the children.head
        children_coll = children[children_key]
        children_name = children_coll.head
        parent_name = HIT2TRACKMAP[children_name]
        parent = parents[parent_name]

        if children_name == "HGCTrackRecHits":
            children_name = "RecHits"

        links[f"{parent.head}2{children_coll.head}"] = Link(
            head = f"{parent.head}2{children_coll.head}",
            parent = parent,
            children = children_coll,
            count = f"{parent.head}_n{children_name}",
            offset = f"{parent.head}_o{children_name}"
        )
    return links

