"""Shared definitions of the Complete-LO dataset build (data/amplitude/complete_lo/README.md): the input paths, the
MadGraph generate line, folder name and prompt process string of every variant, and a reader for MadGraph's
matrix.f.

Variants restrict the diagrams of a process. Family b, the processes with two coupling-order classes, gets the
default class (<f>), the other class (<f>__ew) and both (<f>__all). Family a, the processes with an internal photon
and Z, gets one variant per boson (<f>__photon, <f>__zboson; <f>__honly for the 5 with an internal Higgs).

Main functions: version_lines (the generate lines of a process) and load_pipeline (imports the MadGraph-default
generator). Imports nothing from MadGraph, so it can be imported before load_pipeline sets that up.
"""
import json
import os
import re
import sys

def _setting(name):
    """A path of the job environment: the job files export COMPLETE_LO_ROOT, and repro/site_env.sh, sourced with it,
    exports the CV_* paths. No fallback: a script started without it stops here instead of reading another folder."""
    value = os.environ.get(name)
    if not value:
        sys.exit(f"cv_common: {name} is not set; export COMPLETE_LO_ROOT (the dataset root) and source "
                 "repro/site_env.sh, as the job files do")
    return value


PARTON = _setting("CV_PARTON")                   # copy of data/parton (the upstream generator), read-only
STORED = _setting("CV_STORED")                   # the MadGraph-default process folders, read-only
COMPLETE_LO_ROOT = _setting("COMPLETE_LO_ROOT")  # the dataset root
FAMILIES = _setting("CV_FAMILIES")               # the processes of family a and b (repro/inputs/families_stepA.json)
SURVEY = _setting("CV_SURVEY")                   # coupling orders of every diagram (repro/inputs/diagram_orders.json)
sys.dont_write_bytecode = True        # no __pycache__ in the read-only copy of data/parton
ALPHA_S_FIXED = 0.13
FRAME = "partonic centre-of-mass frame: lab momenta boosted along z with beta=(pz1+pz2)/(E1+E2)"

# family a: the 5 processes with an internal Higgs, which also get the Higgs-only variant
HONLY = {"bbx_tamtap", "bbx_atamtap", "bbx_gtamtap", "gb_btamtap", "gbx_bxtamtap"}

# particle names, longest first, for reading the internal lines (propagators) out of edge-list strings
NAMES = sorted(["mu-", "mu+", "ta-", "ta+", "ve~", "vm~", "vt~", "e-", "e+", "w+", "w-", "d~", "u~", "s~", "c~",
                "b~", "t~", "ve", "vm", "vt", "d", "u", "s", "c", "b", "t", "g", "a", "z", "h"],
               key=len, reverse=True)
PROP = re.compile(r"V\d+~(" + "|".join(re.escape(n) for n in NAMES) + r")~")


def load_families():
    with open(FAMILIES) as f:
        return json.load(f)


def order_tokens(cls):
    """(QCD, QED) class -> explicit order tokens; 0 is written as '=0' (a cap of 0, no WEIGHTED optimisation)."""
    q, e = cls
    return f"{'QCD=0' if q == 0 else f'QCD<={q}'} {'QED=0' if e == 0 else f'QED<={e}'}"


def version_lines(folder, fam):
    """{version: MadGraph generate line} of one training process.

    family a: parent = the stored line (its folder links to the MadGraph-default one); photon excludes Z and H
    ('/ z h'), zboson excludes photon and H ('/ a h'), honly excludes photon and Z ('/ a z').
    family b: parent = the default coupling-order class, ew = the other class, all = both.
    """
    info = fam["info"][folder]
    bare = info["line"]
    if folder in fam["family_a"]:
        (cls,) = [tuple(c) for c in info["classes"]]
        o = order_tokens(cls)
        lines = {"parent": bare, "photon": f"{bare} {o} / z h", "zboson": f"{bare} {o} / a h"}
        if folder in HONLY:
            lines["honly"] = f"{bare} {o} / a z"
        return lines
    if folder in fam["family_b"]:
        classes = [tuple(c) for c in info["classes"]]
        (kept,) = [tuple(c) for c in info["kept_class"]]
        (other,) = [c for c in classes if c != kept]
        allc = (max(kept[0], other[0]), max(kept[1], other[1]))
        return {"parent": f"{bare} {order_tokens(kept)}", "ew": f"{bare} {order_tokens(other)}",
                "all": f"{bare} {order_tokens(allc)}"}
    raise KeyError(f"{folder} is in neither family a nor family b")


def family_of(folder, fam):
    return "a" if folder in fam["family_a"] else "b" if folder in fam["family_b"] else None


def version_folder(parent, version):
    """The folder of a version: the parent keeps the process's folder name, every other version is
    <parent>__<version>."""
    return parent if version == "parent" else f"{parent}__{version}"


def internals_of_edgelists(strings):
    found = []
    for s in strings:
        for n in PROP.findall(s):
            if n not in found:
                found.append(n)
    return found


# Stored proc_str brackets name a species once: a fermion by its particle name, a W by the charge the stored string
# chose (w+ or w-), while edge lists print antiparticle names and 'w+' for every W. Compare at species level.
_SPECIES = {"b~": "b", "t~": "t", "u~": "u", "d~": "d", "s~": "s", "c~": "c", "ta+": "ta-", "e+": "e-",
            "mu+": "mu-", "ve~": "ve", "vm~": "vm", "vt~": "vt", "w+": "w", "w-": "w"}


def species(name):
    return _SPECIES.get(name, name)


def bracket_list(proc_str):
    m = re.search(r"\[([^\]]+)\]", proc_str)
    return [p.strip() for p in m.group(1).split(",")] if m else []


def version_proc_str(parent_proc_str, version_internals):
    """The prompt's process string of a version: the parent's bracket list of internal particles, restricted to the
    version's, in the parent's order (new ones appended). All variants are Standard Model, so it names no theory."""
    plist = bracket_list(parent_proc_str)
    vs = {species(x) for x in version_internals}
    keep = [p for p in plist if species(p) in vs]
    have = {species(p) for p in keep}
    for x in version_internals:                       # species the parent string lacks (not expected) are appended
        if species(x) not in have:
            keep.append(x); have.add(species(x))
    head, tail = parent_proc_str.split(">", 1)[0].strip(), parent_proc_str.rsplit(">", 1)[1].strip()
    if not keep:
        return f"{head} > {tail}"
    return f"{head} > [{', '.join(keep)}] > {tail}"


def read_matrix_f(sa_dir):
    """NCOMB, HELAVGFACTOR, IDEN and the NHEL table of the single P-dir of a standalone output."""
    sub = os.path.join(sa_dir, "SubProcesses")
    pdirs = sorted(d for d in os.listdir(sub) if d.startswith("P") and os.path.isdir(os.path.join(sub, d)))
    if len(pdirs) != 1:
        raise RuntimeError(f"expected exactly one P-dir in {sub}, found {pdirs}")
    txt = open(os.path.join(sub, pdirs[0], "matrix.f")).read()
    ncomb = int(re.search(r"PARAMETER \(\s*NCOMB=(\d+)\)", txt).group(1))
    helavg = int(re.search(r"PARAMETER \(HELAVGFACTOR=(\d+)\)", txt).group(1))
    iden = int(re.search(r"DATA IDEN/\s*(\d+)/", txt).group(1))
    rows = re.findall(r"DATA \(NHEL\(I,\s*(\d+)\),I=1,\d+\) /([^/]+)/", txt)
    nhel = [[int(x) for x in r[1].split(",")] for r in sorted(rows, key=lambda r: int(r[0]))]
    ndiag = len(re.findall(r"C\s+Amplitude\(s\) for diagram number", txt))
    if len(nhel) != ncomb:
        raise RuntimeError(f"NHEL table has {len(nhel)} rows, NCOMB={ncomb}")
    return dict(pdir=pdirs[0], ncomb=ncomb, helavgfactor=helavg, iden=iden, nhel=nhel, n_diagrams=ndiag)


def model_copy(work_base, name="sm"):
    """A private copy of the model for every MadGraph session that may cache a new pickle (Feynman gauge, CMS):
    `import model <path>` writes py3_model*.pkl into the copy, never into the shared install (a Feynman-gauge
    import writes models/sm/py3_model_Feynman.pkl)."""
    import shutil
    dst = os.path.join(work_base, "mgmodels", name)
    if not os.path.isdir(dst):
        shutil.copytree(os.path.join(os.environ["MG5_DIR"], "models", name), dst,
                        ignore=shutil.ignore_patterns("py3_model*.pkl", "*.pyc", "__pycache__"))
    return dst


def load_pipeline(work_base, output_base):
    """Import upstream's generate_processes and the MadGraph-default generator (generate_amplitudes,
    patch_amplitude_metadata) with their work and output folders set: the variables go in before the import, which
    reads them, as in the task scripts."""
    os.environ["MG5_WORK_BASE"] = work_base
    os.environ["AMPLITUDE_OUTPUT_BASE"] = output_base
    if PARTON not in sys.path:
        sys.path.insert(0, PARTON)
    ampgen = os.environ.get("CV_AMPGEN")     # data/amplitude/madgraph_default: generate_amplitudes, patch_amplitude_metadata
    if ampgen and ampgen not in sys.path:
        sys.path.insert(0, ampgen)
    import generate_processes as gp
    import generate_amplitudes as ga
    import patch_amplitude_metadata as pam
    assert ga.AMPLITUDE_OUTPUT_BASE == output_base and gp.WORK_BASE == work_base
    return gp, ga, pam
