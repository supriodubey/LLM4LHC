"""Plot Feynman diagrams from edge lists using matplotlib.

Line styles follow physics conventions:
  - straight (with arrow): fermions
  - wavy: photon, W, Z bosons
  - curly (loopy): gluons
  - dashed: scalars (Higgs)
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyArrowPatch


# ---------------------------------------------------------------------------
# Line-drawing primitives
# ---------------------------------------------------------------------------

def _draw_straight(ax, x0, y0, x1, y1, **kw):
    """Solid line with arrow (fermion)."""
    ax.annotate(
        "", xy=(x1, y1), xytext=(x0, y0),
        arrowprops=dict(
            arrowstyle="-|>",
            lw=1.5,
            color=kw.get("color", "black"),
            shrinkA=0, shrinkB=0,
        ),
    )


def _draw_wavy(ax, x0, y0, x1, y1, **kw):
    """Wavy line (photon / W / Z)."""
    n_waves = max(4, int(np.hypot(x1 - x0, y1 - y0) * 8))
    t = np.linspace(0, 1, 300)
    dx, dy = x1 - x0, y1 - y0
    length = np.hypot(dx, dy)
    # Perpendicular direction
    if length == 0:
        return
    px, py = -dy / length, dx / length
    amp = 0.04
    xs = x0 + t * dx + amp * np.sin(2 * np.pi * n_waves * t) * px
    ys = y0 + t * dy + amp * np.sin(2 * np.pi * n_waves * t) * py
    ax.plot(xs, ys, color=kw.get("color", "black"), lw=1.5, solid_capstyle="round")


def _draw_curly(ax, x0, y0, x1, y1, **kw):
    """Curly / loopy line (gluon)."""
    n_loops = max(4, int(np.hypot(x1 - x0, y1 - y0) * 6))
    t = np.linspace(0, 1, 500)
    dx, dy = x1 - x0, y1 - y0
    length = np.hypot(dx, dy)
    if length == 0:
        return
    px, py = -dy / length, dx / length
    amp = 0.05
    # Curly = large transverse oscillation + small longitudinal modulation
    xs = x0 + t * dx + amp * np.sin(2 * np.pi * n_loops * t) * px
    ys = y0 + t * dy + amp * np.sin(2 * np.pi * n_loops * t) * py
    # Add the "loopy" look by modulating amplitude
    loop_amp = amp * (1 + 0.6 * np.cos(2 * np.pi * n_loops * t))
    xs = x0 + t * dx + loop_amp * np.sin(2 * np.pi * n_loops * t) * px
    ys = y0 + t * dy + loop_amp * np.sin(2 * np.pi * n_loops * t) * py
    ax.plot(xs, ys, color=kw.get("color", "black"), lw=1.5, solid_capstyle="round")


def _draw_dashed(ax, x0, y0, x1, y1, **kw):
    """Dashed line (scalar / Higgs)."""
    ax.plot([x0, x1], [y0, y1], linestyle="--", color=kw.get("color", "black"),
            lw=1.5, dashes=(5, 3))


# Map line-type strings to drawing functions
_LINE_DRAWERS = {
    "straight": _draw_straight,
    "wavy": _draw_wavy,
    "curly": _draw_curly,
    "dashed": _draw_dashed,
}

# PDG code -> line type (fallback when model is not available)
_PDG_LINE_TYPE = {
    22: "wavy", 23: "wavy", 24: "wavy", -24: "wavy",
    21: "curly",
    25: "dashed",
}


def _get_line_type(pdg_code, model=None):
    """Determine the visual line type for a particle."""
    if model is not None:
        try:
            part = model.get("particle_dict")[pdg_code]
            lt = part.get("line")
            if lt and lt != "None":
                return lt
        except (KeyError, TypeError):
            pass
    return _PDG_LINE_TYPE.get(abs(pdg_code), "straight")


def _is_antiparticle(pdg_code):
    """Heuristic: negative PDG code means antiparticle (for fermions)."""
    return pdg_code < 0


# ---------------------------------------------------------------------------
# Layout
# ---------------------------------------------------------------------------

def _layout_nodes(edges):
    """Compute (x, y) positions for all nodes in an edge list.

    Layout strategy (left-to-right, like standard Feynman diagrams):
      - Initial-state external legs on the far left   (x = 0)
      - Final-state external legs on the far right     (x = 1)
      - Internal vertices positioned by relative distance to initial/final
        state, with force-directed y-positioning to avoid overlaps
    """
    # Collect all unique nodes
    nodes = set()
    for e in edges:
        nodes.add(e["from_node"])
        nodes.add(e["to_node"])

    # Separate by type
    ext_initial = sorted(n for n in nodes if n[0] == "ext"
                         and any(e["from_node"] == n and e["type"] == "external_initial"
                                 for e in edges))
    ext_final = sorted(n for n in nodes if n[0] == "ext"
                       and any(e["to_node"] == n and e["type"] == "external_final"
                               for e in edges))
    vtx_nodes = sorted(n for n in nodes if n[0] == "vtx")

    pos = {}

    # Initial external legs at x=0, evenly spaced in y
    n_in = len(ext_initial)
    for i, node in enumerate(ext_initial):
        y = (n_in - 1 - i) / max(n_in - 1, 1) if n_in > 1 else 0.5
        pos[node] = (0.0, y)

    # Final external legs at x=1, evenly spaced in y
    n_out = len(ext_final)
    for i, node in enumerate(ext_final):
        y = (n_out - 1 - i) / max(n_out - 1, 1) if n_out > 1 else 0.5
        pos[node] = (1.0, y)

    if not vtx_nodes:
        return pos

    # Build adjacency from edges
    adj = {n: set() for n in nodes}
    for e in edges:
        adj[e["from_node"]].add(e["to_node"])
        adj[e["to_node"]].add(e["from_node"])

    # --- X positioning: use d_in / (d_in + d_out) ---
    d_in = _bfs_distances(ext_initial, adj, nodes)
    d_out = _bfs_distances(ext_final, adj, nodes)

    for vn in vtx_nodes:
        di = d_in.get(vn, 1)
        do = d_out.get(vn, 1)
        x = 0.2 + 0.6 * di / max(di + do, 1)
        pos[vn] = (x, 0.5)  # y=0.5 placeholder

    # --- Y positioning ---
    # Seed y from initial-state legs only (not final-state), so that
    # t-channel vertices connected to different initial legs get
    # different starting y values instead of averaging to 0.5.
    vtx_initial_ys = {}  # vtx -> list of initial-leg y values
    for e in edges:
        if e["type"] == "external_initial":
            vn = e["to_node"]
            vtx_initial_ys.setdefault(vn, []).append(pos[e["from_node"]][1])

    for vn in vtx_nodes:
        if vn in vtx_initial_ys:
            pos[vn] = (pos[vn][0], np.mean(vtx_initial_ys[vn]))

    # Vertices with no direct initial-state leg: seed from already-placed neighbors
    for vn in vtx_nodes:
        if vn not in vtx_initial_ys:
            neighbor_ys = [pos[nb][1] for nb in adj[vn]
                           if nb in pos and nb != vn]
            if neighbor_ys:
                pos[vn] = (pos[vn][0], np.mean(neighbor_ys))

    # Force-directed relaxation on y only (x is fixed).
    # Forces: attraction to ext-leg neighbors + repulsion between vertices.
    min_sep = 0.25
    for iteration in range(80):
        forces = {vn: 0.0 for vn in vtx_nodes}

        for vn in vtx_nodes:
            x_v, y_v = pos[vn]

            # Attraction toward EXTERNAL neighbor average y only
            # (avoids vtx-vtx attraction collapsing them together)
            ext_neighbor_ys = [pos[nb][1] for nb in adj[vn]
                               if nb in pos and nb[0] == "ext"]
            if ext_neighbor_ys:
                target_y = np.mean(ext_neighbor_ys)
                forces[vn] += 0.15 * (target_y - y_v)

            # Repulsion from other vertices (bounded, no x_proximity division)
            for vn2 in vtx_nodes:
                if vn2 == vn:
                    continue
                y2 = pos[vn2][1]
                dy = y_v - y2
                if abs(dy) < min_sep:
                    sign = 1.0 if dy >= 0 else -1.0
                    # Soft repulsion, capped to avoid oscillation
                    gap = max(abs(dy), 0.01)
                    repulsion = sign * 0.08 * (min_sep - gap) / min_sep
                    forces[vn] += repulsion

        # Apply forces with damping
        max_force = 0.0
        damping = max(0.3, 1.0 - iteration * 0.02)
        for vn in vtx_nodes:
            f = forces[vn] * damping
            new_y = np.clip(pos[vn][1] + f, 0.0, 1.0)
            max_force = max(max_force, abs(f))
            pos[vn] = (pos[vn][0], new_y)

        if max_force < 1e-4:
            break

    # --- Adjust external leg y to fan out from their vertex ---
    ext_at_vtx = {}
    for e in edges:
        if e["type"] == "external_initial":
            vn = e["to_node"]
            ext_at_vtx.setdefault(vn, []).append(e["from_node"])
        elif e["type"] == "external_final":
            vn = e["from_node"]
            ext_at_vtx.setdefault(vn, []).append(e["to_node"])

    for vn, ext_nodes in ext_at_vtx.items():
        vx, vy = pos[vn]
        n_ext = len(ext_nodes)
        spread = min(0.3, 0.15 * n_ext)
        for k, en in enumerate(sorted(ext_nodes)):
            if n_ext > 1:
                offset = spread * (1 - 2 * k / (n_ext - 1))
            else:
                offset = 0.0
            ey = np.clip(vy + offset, 0.0, 1.0)
            pos[en] = (pos[en][0], ey)

    return pos


def _bfs_distances(sources, adj, all_nodes):
    """BFS shortest distance from any source node to all reachable nodes."""
    dist = {}
    queue = list(sources)
    for n in queue:
        dist[n] = 0
    visited = set(queue)
    while queue:
        current = queue.pop(0)
        for neighbor in adj[current]:
            if neighbor not in visited:
                visited.add(neighbor)
                dist[neighbor] = dist[current] + 1
                queue.append(neighbor)
    return dist


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def plot_diagram(edges, model=None, ax=None, title=None):
    """Plot a single Feynman diagram from its edge list.

    Parameters
    ----------
    edges : list of dict
        Edge list as returned by ``diagram_to_edgelist``.
    model : madgraph Model object, optional
        Used to look up particle line types. If None, uses PDG heuristics.
    ax : matplotlib Axes, optional
        Axes to draw on. If None, a new figure is created.
    title : str, optional
        Title for the plot.

    Returns
    -------
    fig, ax
    """
    if ax is None:
        fig, ax = plt.subplots(1, 1, figsize=(6, 4))
    else:
        fig = ax.figure

    pos = _layout_nodes(edges)

    # Draw edges
    for edge in edges:
        n0 = edge["from_node"]
        n1 = edge["to_node"]
        x0, y0 = pos[n0]
        x1, y1 = pos[n1]
        pdg = edge["particle_pdg"]
        line_type = _get_line_type(pdg, model)

        drawer = _LINE_DRAWERS.get(line_type, _draw_straight)

        if line_type == "straight":
            # Fermion arrow direction: particles flow forward in time (left to right)
            # For antiparticles the arrow is reversed
            if _is_antiparticle(pdg):
                drawer(ax, x1, y1, x0, y0)
            else:
                drawer(ax, x0, y0, x1, y1)
        else:
            drawer(ax, x0, y0, x1, y1)

        # Label at midpoint
        mx, my = (x0 + x1) / 2, (y0 + y1) / 2
        name = edge["particle_name"]
        # Offset label perpendicular to the line
        dx, dy = x1 - x0, y1 - y0
        length = np.hypot(dx, dy)
        if length > 0:
            ox, oy = -dy / length * 0.06, dx / length * 0.06
        else:
            ox, oy = 0, 0.06
        ax.text(mx + ox, my + oy, name, fontsize=10, ha="center", va="center",
                fontstyle="italic", color="blue")

    # Draw vertex dots
    vtx_nodes = {n for n in pos if n[0] == "vtx"}
    for vn in vtx_nodes:
        x, y = pos[vn]
        ax.plot(x, y, "ko", markersize=5, zorder=5)

    # Draw external particle labels
    for edge in edges:
        if edge["type"] == "external_initial":
            node = edge["from_node"]
            x, y = pos[node]
            name = edge["particle_name"]
            leg = edge["leg_number"]
            ax.text(x - 0.06, y, f"{name}({leg})", fontsize=10, ha="right",
                    va="center", fontweight="bold")
        elif edge["type"] == "external_final":
            node = edge["to_node"]
            x, y = pos[node]
            name = edge["particle_name"]
            leg = edge["leg_number"]
            ax.text(x + 0.06, y, f"{name}({leg})", fontsize=10, ha="left",
                    va="center", fontweight="bold")

    ax.set_xlim(-0.2, 1.2)
    ax.set_ylim(-0.15, 1.15)
    ax.set_aspect("equal")
    ax.axis("off")
    if title:
        ax.set_title(title, fontsize=12)

    return fig, ax


def plot_process(process_string, model_name="sm", save_path=None, show=True, mg_path=None):
    """Generate and plot all Feynman diagrams for a process.

    Parameters
    ----------
    process_string : str
        MadGraph process string, e.g. "e+ e- > mu+ mu-".
    model_name : str
        Model name (default: "sm").
    save_path : str, optional
        If given, save the figure to this path (e.g. "diagrams.pdf").
    show : bool
        Whether to call plt.show().
    mg_path : str, optional
        Path to the MadGraph directory. If None, uses the default MG/ path.

    Returns
    -------
    fig : matplotlib Figure
    """
    from .extract import generate_diagrams
    from .edgelist import diagram_to_edgelist, edgelist_to_string

    amp_data = generate_diagrams(process_string, model=model_name, mg_path=mg_path)

    all_edges = []
    all_titles = []
    model = None
    for amp in amp_data:
        model = amp["model"]
        for i, diag in enumerate(amp["diagrams"]):
            edges = diagram_to_edgelist(diag, amp["model"], amp["n_initial"])
            edge_str = edgelist_to_string(edges)
            all_edges.append(edges)
            all_titles.append(f"Diagram {i}: {edge_str}")

    n = len(all_edges)
    if n == 0:
        print("No diagrams generated.")
        return None

    # Grid layout
    ncols = min(n, 3)
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(6 * ncols, 4 * nrows),
                             squeeze=False)
    fig.suptitle(process_string, fontsize=14, fontweight="bold")

    for idx, (edges, title) in enumerate(zip(all_edges, all_titles)):
        r, c = divmod(idx, ncols)
        plot_diagram(edges, model=model, ax=axes[r][c], title=title)

    # Hide unused axes
    for idx in range(n, nrows * ncols):
        r, c = divmod(idx, ncols)
        axes[r][c].axis("off")

    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved to {save_path}")

    if show:
        plt.show()

    return fig
