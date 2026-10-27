"""Copies of upstream's generate_processes.render_diagrams and render_edgelists (data/parton/generate_processes.py)
whose diagram list comes from `generate <version line>` (MasterCmd -> _curr_amps[0]) instead of
Amplitude(Process(legs)), which gives every tree diagram. So the images and edge lists of a version show the diagrams
of its own generate line. Everything else is as in the originals: the drawer (gp._SingleEpsDiagramDrawer), the
Ghostscript and ImageMagick calls and settings (the binaries from GS_BIN and CONVERT_BIN, which repro/site_env.sh
sets), diagram_to_edgelist, edgelist_to_string, the file names, and extract_virtuals on that amplitude.
render_edgelists returns the edge-list strings instead of their number.

Main parts: VersionAmplitudes (the amplitude of a generate line), render_diagrams and render_edgelists. Used by
generate_variants.py, heldout_std.py, build_layout.py and rerender_stored.py.
"""
import os
import subprocess


class VersionAmplitudes:
    """One MasterCmd per Python process with one model (`import model <model>`; the callers pass a private copy of sm,
    cv_common.model_copy). The drawer, diagram_to_edgelist and the mass table all get cmd._curr_model, the object the
    version line was generated with."""

    def __init__(self, model="sm"):
        from madgraph.interface.master_interface import MasterCmd
        self.cmd = MasterCmd()
        self.cmd.exec_cmd(f"import model {model}", errorhandling=False, printcmd=False, precmd=True)
        self.model = self.cmd._curr_model

    def amplitude(self, line, expected_pdgs=None):
        self.cmd.exec_cmd(f"generate {line}", errorhandling=False, printcmd=False, precmd=True)
        amps = self.cmd._curr_amps
        if len(amps) != 1:                                  # single-amplitude lines only
            raise RuntimeError(f"'{line}' gave {len(amps)} amplitudes")
        if expected_pdgs is not None:                       # leg numbering drives the diagram enumeration order
            got = [l['id'] for l in amps[0]['process']['legs']]
            if got != list(expected_pdgs):
                raise RuntimeError(f"'{line}': legs {got} != catalog order {list(expected_pdgs)}")
        return amps[0]


def render_diagrams(gp, process, model, amplitude, output_diagrams_dir):
    """Copy of gp.render_diagrams; only the source of `amplitude` differs."""
    import tempfile

    diagrams = amplitude.get('diagrams')

    ninitial = len(process["incoming"])
    noutgoing = len(process["pdg_ids_outgoing"])
    virtuals = gp.extract_virtuals(amplitude, ninitial, noutgoing)

    if not diagrams:
        return 0, virtuals

    count = 0
    for variant, show_couplings in [("with_couplings", True),
                                     ("without_couplings", False)]:
        variant_dir = os.path.join(output_diagrams_dir, variant)
        gp.ensure_directory(variant_dir)

        for i, diag in enumerate(diagrams):
            png_file = os.path.join(variant_dir, f"diagram_{i + 1}.png")

            with tempfile.NamedTemporaryFile(
                suffix=".ps", delete=False
            ) as tmp:
                tmp_ps = tmp.name

            try:
                drawer = gp._SingleEpsDiagramDrawer(
                    diagram=diag, filename=tmp_ps,
                    model=model, amplitude=amplitude,
                    show_couplings=show_couplings, number=i,
                )
                drawer.draw()

                png_raw = tmp_ps + ".png"
                subprocess.run(
                    [os.environ.get("GS_BIN", "gs"), "-dBATCH", "-dNOPAUSE", "-dQUIET",
                     "-sDEVICE=pnggray", "-r300",
                     "-dTextAlphaBits=4", "-dGraphicsAlphaBits=4",
                     "-dEPSCrop",
                     f"-sOutputFile={png_raw}", tmp_ps],
                    capture_output=True, timeout=1800,
                )

                subprocess.run(
                    [os.environ.get("CONVERT_BIN", "convert"), png_raw,
                     "-trim", "+repage",
                     "-bordercolor", "white", "-border", "30",
                     png_file],
                    capture_output=True, timeout=1800,
                )

                if os.path.isfile(png_file):
                    count += 1
                if os.path.isfile(png_raw):
                    os.remove(png_raw)
            finally:
                if os.path.isfile(tmp_ps):
                    os.remove(tmp_ps)

    return count, virtuals


def render_edgelists(gp, process, model, amplitude, output_diagrams_dir):
    """Copy of gp.render_edgelists; only the source of `amplitude` differs. Returns the edge-list strings."""
    from tools.Feynman_to_edgelist.edgelist import diagram_to_edgelist, edgelist_to_string

    diagrams = amplitude.get('diagrams')
    if not diagrams:
        return []

    ninitial = len(process["incoming"])
    edgelists_dir = os.path.join(output_diagrams_dir, "edgelists")
    gp.ensure_directory(edgelists_dir)

    for old_file in os.listdir(edgelists_dir):
        if old_file.startswith("diagram_") and old_file.endswith(".txt"):
            os.remove(os.path.join(edgelists_dir, old_file))

    strings = []
    for i, diag in enumerate(diagrams):
        edges = diagram_to_edgelist(diag, model, ninitial)
        string = edgelist_to_string(edges)
        txt_file = os.path.join(edgelists_dir, f"diagram_{i + 1}.txt")
        with open(txt_file, "w") as f:
            f.write(string + "\n")
        strings.append(string)

    return strings
