"""Truth dict for PerformanceATLAS built from the GLOW ntuple (particle_* branches).

The ATLAS mltree truth (truthPart*, AntiKt4*Jets) is not available here, but
particle_* is a final-state truth collection and truth jets can be clustered from
it. Clustered jets are returned as AntiKt4TruthJets* so the eval package, which
uses truth_dict['AntiKt4TruthJets'] as its reference, runs unmodified.

Not available: AntiKt4EMPFlowJets / AntiKt4EMTopoJets (ATLAS reco outputs). Those
overlays are skipped, and can be merged later with add_reference_jets().
"""

from copy import deepcopy

import awkward as ak
import numpy as np
import uproot

from .helper_dicts import pdgid_class_dict
from .jet_helper import JetHelper, compute_jets

RESIDUAL_ABS_PDGID = 999
RESIDUAL_CLASS = 5
KEY_SCALE = np.int64(10**10)

_PARTICLE_BRANCHES = ["particle_pt", "particle_eta", "particle_phi", "particle_e", "particle_pdgid"]
_EVENT_BRANCHES = ["eventNumber", "mcChannelNumber"]


def _classes_from_pdgid(pdgid):
    flat = ak.to_numpy(ak.flatten(pdgid))
    uniq, inverse = np.unique(flat, return_inverse=True)
    # one dict lookup per distinct pdgid instead of one per particle
    lut = np.array([pdgid_class_dict.get(int(v), 0) for v in uniq], dtype=int)
    # +-999 is the residual pseudo-particle and is absent from pdgid_class_dict,
    # so the default would label it a charged hadron.
    lut[np.abs(uniq) == RESIDUAL_ABS_PDGID] = RESIDUAL_CLASS
    return ak.unflatten(ak.Array(lut[inverse]), ak.num(pdgid))


def load_truth_glow(
    root_path,
    event_numbers=None,
    mc_channel_numbers=None,
    tree_name="EventTree",
    abs_eta_max=4.0,
    pt_min=0.01,
    drop_residual=True,
    cluster_jets=True,
    jet_radius=0.4,
    jet_algo="antikt",
    n_procs=0,
    step_size=100_000,
    verbose=True,
):
    """Return a truth dict shaped like reader.load_truth_atlas's output.

    Defaults mirror the reco selection (pflow_indicator: class < 5, |eta| < 4).

    Pass the reco's event_number as `event_numbers` to load only what is needed.
    eventNumber is not unique across JZ slices, so also pass the reco's
    mc_channel_number as `mc_channel_numbers` to select exactly the reco events
    rather than every slice that happens to reuse those numbers.
    """
    wanted = None
    if event_numbers is not None:
        ev = np.asarray(event_numbers).astype(np.int64)
        if mc_channel_numbers is not None:
            wanted = np.unique(ev * KEY_SCALE + np.asarray(mc_channel_numbers).astype(np.int64))
            what = "(eventNumber, mcChannelNumber) keys"
        else:
            wanted = np.unique(ev)
            what = "event numbers"
        if verbose:
            print(f"Restricting truth to {len(wanted):,} requested {what}")

    chunks = []
    with uproot.open(root_path) as f:
        tree = f[tree_name]
        if verbose:
            print(f"Reading {root_path} ({tree.num_entries:,} entries)")
        for arr in tree.iterate(_PARTICLE_BRANCHES + _EVENT_BRANCHES, step_size=step_size, library="ak"):
            if wanted is not None:
                k = ak.to_numpy(arr["eventNumber"]).astype(np.int64)
                if mc_channel_numbers is not None:
                    k = k * KEY_SCALE + ak.to_numpy(arr["mcChannelNumber"]).astype(np.int64)
                keep = np.isin(k, wanted)
                if not keep.any():
                    continue
                arr = arr[keep]
            chunks.append(arr)

    if not chunks:
        raise ValueError(f"No events selected from {root_path}")
    arr = ak.concatenate(chunks)
    del chunks

    event_number = ak.to_numpy(arr["eventNumber"]).astype(np.int64)
    mc_channel_number = ak.to_numpy(arr["mcChannelNumber"]).astype(np.int64)
    if verbose:
        print(f"Loaded {len(event_number):,} events")

    particle_pt = arr["particle_pt"]
    particle_eta = arr["particle_eta"]
    particle_phi = arr["particle_phi"]
    particle_e = arr["particle_e"]
    particle_pdgid = arr["particle_pdgid"]
    particle_class = _classes_from_pdgid(particle_pdgid)

    mask = np.abs(particle_eta) < abs_eta_max
    if pt_min is not None:
        # hung_match_ev divides by ref_pt**2; a single pt==0 truth particle makes
        # linear_sum_assignment raise "cost matrix is infeasible".
        mask = mask & (particle_pt >= pt_min)
    if drop_residual:
        mask = mask & (particle_class != RESIDUAL_CLASS)
    if verbose:
        kept, tot = int(ak.sum(mask)), int(ak.sum(ak.num(particle_pt)))
        print(f"Truth particles kept: {kept:,} / {tot:,} ({100 * kept / tot:.2f}%)")

    particle_pt = particle_pt[mask]
    particle_eta = particle_eta[mask]
    particle_phi = particle_phi[mask]
    particle_e = particle_e[mask]
    particle_pdgid = particle_pdgid[mask]
    particle_class = particle_class[mask]

    merged = {
        "particle_pt": particle_pt,
        "particle_eta": particle_eta,
        "particle_phi": particle_phi,
        "particle_e": particle_e,
        "particle_class": particle_class,
        "particle_class_mod": deepcopy(particle_class),
        "particle_pdgid": particle_pdgid,
        "particle_gen_status": ak.ones_like(particle_class),
        "event_number": event_number,
        "mc_channel_number": mc_channel_number,
        "unique_event_key": event_number * KEY_SCALE + mc_channel_number,
    }

    if cluster_jets:
        merged.update(
            _cluster_truth_jets(
                particle_pt, particle_eta, particle_phi, particle_e,
                radius=jet_radius, algo=jet_algo, n_procs=n_procs, verbose=verbose,
            )
        )
    return merged


def _cluster_truth_jets(pt, eta, phi, e, radius=0.4, algo="antikt", n_procs=0, verbose=True):
    if verbose:
        print(f"Clustering truth jets ({algo}, R={radius}) over {len(pt):,} events...")

    jets = compute_jets(JetHelper(radius=radius, algo=algo), pt, eta, phi, e, fourth_name="E", n_procs=n_procs)

    out = {
        "AntiKt4TruthJetsPt": ak.Array([[j.pt for j in ev] for ev in jets]),
        "AntiKt4TruthJetsEta": ak.Array([[j.eta for j in ev] for ev in jets]),
        "AntiKt4TruthJetsPhi": ak.Array([[j.phi for j in ev] for ev in jets]),
        "AntiKt4TruthJetsE": ak.Array([[j.e for j in ev] for ev in jets]),
    }
    if verbose:
        n = ak.to_numpy(ak.num(out["AntiKt4TruthJetsPt"]))
        print(f"Clustered {int(n.sum()):,} jets ({n.mean():.2f}/event)")
    return out


_JET_GROUPS = [
    ["AntiKt4TruthJetsPt", "AntiKt4TruthJetsEta", "AntiKt4TruthJetsPhi", "AntiKt4TruthJetsE"],
    ["AntiKt4EMPFlowJetsPt", "AntiKt4EMPFlowJetsEta", "AntiKt4EMPFlowJetsPhi", "AntiKt4EMPFlowJetsE"],
    ["AntiKt4EMTopoJetsPt", "AntiKt4EMTopoJetsEta", "AntiKt4EMTopoJetsPhi", "AntiKt4EMTopoJetsE"],
]


def _resolve_jet_paths(jets_path):
    import glob

    if isinstance(jets_path, str) and jets_path.endswith(".txt"):
        with open(jets_path) as f:
            return [ln.strip() for ln in f if ln.strip() and not ln.startswith("#")]
    if isinstance(jets_path, (list, tuple)):
        return list(jets_path)
    paths = sorted(glob.glob(jets_path))
    if not paths:
        raise ValueError(f"No ROOT files matched jets_path: {jets_path}")
    return paths


def add_reference_jets(
    truth_dict, jets_path, scale_E_pT=1, step_size=200_000, tree_name="EventTree", verbose=True, **_
):
    """Merge ATLAS reference jet collections into an existing truth dict.

    Unlike reader._load_jets_atlas, which uproot.concatenates every entry of every
    file before selecting (11.2M rows to return ~50k here), this reads in chunks
    and keeps only rows whose (eventNumber, mcChannelNumber) is wanted, so peak
    memory is one chunk rather than the whole collection. Files whose channels are
    not needed are skipped outright.
    """
    target_keys = np.asarray(truth_dict["unique_event_key"]).astype(np.int64)
    wanted = np.unique(target_keys)
    wanted_channels = set((wanted % KEY_SCALE).tolist())

    paths = _resolve_jet_paths(jets_path)

    with uproot.open(paths[0]) as probe:
        available = set(probe[tree_name].keys())
    groups = [g for g in _JET_GROUPS if all(b in available for b in g)]
    if not groups:
        raise ValueError(f"No AntiKt4* jet collections found in {paths[0]}")
    branches = [b for g in groups for b in g]
    if verbose:
        print(f"Loading jets from {len(paths)} file(s): {[g[0][:-2] for g in groups]}")

    kept = []
    n_scanned = 0
    for path in paths:
        with uproot.open(path) as f:
            tree = f[tree_name]
            mc = tree["mcChannelNumber"].array(library="np").astype(np.int64)
            if not wanted_channels & set(np.unique(mc).tolist()):
                if verbose:
                    print(f"  {path.split('/')[-1]}: no wanted channels, skipped")
                continue
            for chunk in tree.iterate(
                branches + ["eventNumber", "mcChannelNumber"], step_size=step_size, library="ak"
            ):
                n_scanned += len(chunk)
                k = ak.to_numpy(chunk["eventNumber"]).astype(np.int64) * KEY_SCALE + ak.to_numpy(
                    chunk["mcChannelNumber"]
                ).astype(np.int64)
                m = np.isin(k, wanted)
                if m.any():
                    kept.append(chunk[m])
        if verbose:
            n_kept = sum(len(c) for c in kept)
            print(f"  {path.split('/')[-1]}: {n_kept:,} rows kept so far")

    if not kept:
        raise ValueError("No jet entries matched the truth events.")
    arr = ak.concatenate(kept)
    del kept

    keys = ak.to_numpy(arr["eventNumber"]).astype(np.int64) * KEY_SCALE + ak.to_numpy(
        arr["mcChannelNumber"]
    ).astype(np.int64)
    key_to_idx = {}
    for i, k in enumerate(keys):
        key_to_idx.setdefault(int(k), i)
    missing = [int(k) for k in target_keys if int(k) not in key_to_idx]
    if missing:
        raise ValueError(
            f"{len(missing)} truth event keys not found in jets files (e.g. {missing[:5]})"
        )
    order = np.fromiter((key_to_idx[int(k)] for k in target_keys), dtype=np.int64, count=len(target_keys))

    for g in groups:
        for b in g:
            v = arr[b][order]
            truth_dict[b] = v * scale_E_pT if (b.endswith("Pt") or b.endswith("JetsE")) else v
    if verbose:
        print(f"Scanned {n_scanned:,} jet entries, attached {len(order):,} aligned to truth")
    return truth_dict
