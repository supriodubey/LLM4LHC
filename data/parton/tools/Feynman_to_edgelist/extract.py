"""Use MadGraph's internal API to generate Feynman diagrams for a given process."""

import sys
import os
import warnings
import logging

# Add the MG directory to the path so we can import madgraph
_MG_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "MG")


def _get_mg_interface(mg_path=None):
    """Create and return a MadGraph command interface."""
    path = mg_path if mg_path is not None else _MG_PATH
    if path not in sys.path:
        sys.path.insert(0, path)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        from madgraph.interface.madgraph_interface import MadGraphCmd

    logging.getLogger("madgraph").setLevel(logging.ERROR)
    cmd = MadGraphCmd()
    cmd.no_notification()
    return cmd


def generate_diagrams(process_string, model="sm", mg_path=None):
    """Generate Feynman diagrams for a given process.

    Parameters
    ----------
    process_string : str
        MadGraph process string, e.g. "e+ e- > mu+ mu-".
    model : str
        Model name to import (default: "sm").
    mg_path : str, optional
        Path to the MadGraph directory. If None, uses the default MG/ path
        relative to this package.

    Returns
    -------
    list of dict
        Each dict contains:
        - "process": human-readable process string
        - "diagrams": list of MadGraph Diagram objects
        - "model": the Model object (for particle lookups)
        - "n_initial": number of initial-state particles
    """
    cmd = _get_mg_interface(mg_path=mg_path)
    cmd.exec_cmd(f"import model {model}")
    cmd.exec_cmd(f"generate {process_string}")

    results = []
    for amp in cmd._curr_amps:
        process = amp.get("process")
        model_obj = process.get("model")
        legs = process.get("legs")
        n_initial = len([l for l in legs if not l.get("state")])

        results.append({
            "process": process.nice_string(),
            "diagrams": list(amp.get("diagrams")),
            "model": model_obj,
            "n_initial": n_initial,
        })

    return results


def get_edgelists(process_string, model="sm", mg_path=None):
    """Generate diagrams and convert them all to edge-list strings.

    Parameters
    ----------
    process_string : str
        MadGraph process string, e.g. "e+ e- > mu+ mu-".
    model : str
        Model name (default: "sm").
    mg_path : str, optional
        Path to the MadGraph directory. If None, uses the default MG/ path
        relative to this package.

    Returns
    -------
    list of dict
        Each dict contains:
        - "process": human-readable process string
        - "edgelists": list of edge-list strings (one per diagram)
        - "edgelists_raw": list of list-of-tuples (structured edge data)
    """
    from .edgelist import diagram_to_edgelist, edgelist_to_string

    amp_data = generate_diagrams(process_string, model=model, mg_path=mg_path)
    results = []
    for amp in amp_data:
        edgelists_str = []
        edgelists_raw = []
        for diag in amp["diagrams"]:
            edges = diagram_to_edgelist(diag, amp["model"], amp["n_initial"])
            edgelists_raw.append(edges)
            edgelists_str.append(edgelist_to_string(edges))
        results.append({
            "process": amp["process"],
            "edgelists": edgelists_str,
            "edgelists_raw": edgelists_raw,
        })
    return results
