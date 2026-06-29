"""Convert MadGraph Diagram objects into edge lists.

Edge-list format
----------------
Each edge connects two nodes (vertices or external particles) via a particle.

For the example  e+ e- > a > mu+ mu-:
    e-(1)-e+(2)-V0~a~V1-mu+(3)-mu-(4)

Vertex IDs (V0, V1, ...) are integers assigned to each interaction vertex.
Leg numbers in parentheses identify external particles.
"""

# Map of PDG codes to MadGraph ASCII particle names.
# These must match the names used throughout the dataset (metadata, catalogs, etc.).
_DISPLAY_NAMES = {
    1: "d", -1: "d~",
    2: "u", -2: "u~",
    3: "s", -3: "s~",
    4: "c", -4: "c~",
    5: "b", -5: "b~",
    6: "t", -6: "t~",
    11: "e-", -11: "e+",
    13: "mu-", -13: "mu+",
    15: "ta-", -15: "ta+",
    12: "ve", -12: "ve~",
    14: "vm", -14: "vm~",
    16: "vt", -16: "vt~",
    21: "g",
    22: "a", 23: "z", 24: "w+", -24: "w-",
    25: "h",
}


def _particle_display_name(pdg_code, model):
    """Get a display name for a particle given its PDG code."""
    if pdg_code in _DISPLAY_NAMES:
        return _DISPLAY_NAMES[pdg_code]
    part = model.get("particle_dict")[pdg_code]
    return part.get_name()


def diagram_to_edgelist(diagram, model, n_initial):
    """Convert a MadGraph Diagram object to a list of edges.

    Each edge is a dict with keys:
        - "particle_pdg": PDG code of the particle on this edge
        - "particle_name": display name
        - "from_node": source node identifier
        - "to_node": target node identifier
        - "leg_number": the MG internal leg number (for external legs)
          or a propagator identifier (for internal lines)
        - "type": "external_initial", "external_final", or "internal"

    Node identifiers:
        - External legs: ("ext", leg_number)
        - Vertices: ("vtx", index)

    Parameters
    ----------
    diagram : madgraph Diagram object
    model : madgraph Model object
    n_initial : int
        Number of initial-state particles.

    Returns
    -------
    list of dict
    """
    vertices = diagram.get("vertices")
    n_vertices = len(vertices)

    # In MadGraph's diagram representation:
    # - Vertices 0..N-2 are "real" interaction vertices. In each, legs[:-1] are
    #   input legs and legs[-1] is the output (propagator) leg.
    # - Vertex N-1 is the "closing" vertex that collects all remaining legs.
    #   All its legs are inputs (no output leg).
    #
    # The propagator's leg number = min(input leg numbers) of the producing vertex.
    # This means the propagator reuses an external leg number! We must therefore
    # identify external legs by their first appearance (before they're consumed
    # as propagators) and track propagators by (vertex_index, position).

    # Step 1: For each non-final vertex, record the propagator it produces.
    # A propagator connects the producing vertex to whichever later vertex
    # consumes a leg with that same number.
    propagators = []  # list of (producer_vtx, leg_number, pdg)
    prop_leg_numbers = set()
    for v_idx in range(n_vertices - 1):
        prop_leg = vertices[v_idx].get("legs")[-1]
        propagators.append((v_idx, prop_leg.get("number"), prop_leg.get("id")))
        prop_leg_numbers.add(prop_leg.get("number"))

    # Step 2: Find where each propagator is consumed.
    # A propagator with a given leg number produced at vertex P is consumed
    # at the first later vertex where that leg number appears as an input.
    prop_consumer = {}  # (producer_vtx_idx) -> consumer_vtx_idx
    consumed_at = {}  # leg_number -> consumer_vtx_idx (the latest producer's consumer)

    for prod_idx, leg_num, pdg in propagators:
        # Search subsequent vertices for this leg number as input
        for v_idx in range(prod_idx + 1, n_vertices):
            legs = vertices[v_idx].get("legs")
            input_legs = legs[:-1] if v_idx < n_vertices - 1 else legs
            for leg in input_legs:
                if leg.get("number") == leg_num:
                    prop_consumer[prod_idx] = v_idx
                    break
            if prod_idx in prop_consumer:
                break

    # Step 3: Identify external legs.
    # External legs are the input legs of each vertex that are NOT propagators
    # coming from a previous vertex. We need to check: for each input leg in a
    # vertex, is it the propagator output of some earlier vertex?
    #
    # Key insight: a leg number that appears as an input in vertex V is a propagator
    # if and only if there exists a vertex P < V whose output leg has the same number.

    # Build: for each leg_number, which vertex (if any) produces it as a propagator
    prop_number_to_producer = {}  # leg_number -> producer_vtx_idx
    for prod_idx, leg_num, pdg in propagators:
        prop_number_to_producer[leg_num] = prod_idx  # last producer wins

    # Actually we need to be more careful. Multiple vertices can produce propagators
    # with the same leg number (chain of vertices). Let's track it properly.
    # Build ordered map: for each vertex, the propagator leg numbers produced so far.
    # A leg is external if, at the vertex where it appears as input, no previous
    # vertex has produced a propagator with that number that hasn't been consumed yet.

    # Track "active" propagators: produced but not yet consumed
    active_props = {}  # leg_number -> producer_vtx_idx

    edges = []
    seen_external = set()  # track external leg numbers we've already processed

    for v_idx in range(n_vertices):
        legs = vertices[v_idx].get("legs")
        input_legs = legs[:-1] if v_idx < n_vertices - 1 else legs

        for leg in input_legs:
            leg_num = leg.get("number")
            pdg = leg.get("id")
            state = leg.get("state")

            if leg_num in active_props:
                # This is a propagator being consumed - don't create an edge here,
                # the propagator edge is handled below
                del active_props[leg_num]
            else:
                # This is an external leg
                if leg_num not in seen_external:
                    seen_external.add(leg_num)
                    is_initial = not state
                    # MadGraph internally crosses incoming particles (stores
                    # the antiparticle PDG code). Negate to recover the
                    # physical incoming particle identity — but only for
                    # particles that are not their own antiparticle.
                    if is_initial:
                        part = model.get("particle_dict")[pdg]
                        if part.get("self_antipart"):
                            phys_pdg = pdg
                        else:
                            phys_pdg = -pdg
                    else:
                        phys_pdg = pdg
                    edge = {
                        "particle_pdg": phys_pdg,
                        "particle_name": _particle_display_name(phys_pdg, model),
                        "leg_number": leg_num,
                        "type": "external_initial" if is_initial else "external_final",
                    }
                    if is_initial:
                        edge["from_node"] = ("ext", leg_num)
                        edge["to_node"] = ("vtx", v_idx)
                    else:
                        edge["from_node"] = ("vtx", v_idx)
                        edge["to_node"] = ("ext", leg_num)
                    edges.append(edge)

        # After processing inputs, register this vertex's output propagator
        if v_idx < n_vertices - 1:
            prop_leg = legs[-1]
            active_props[prop_leg.get("number")] = v_idx

    # Step 4: Create edges for propagators
    for prod_idx, leg_num, pdg in propagators:
        consumer_idx = prop_consumer.get(prod_idx, n_vertices - 1)
        edges.append({
            "particle_pdg": pdg,
            "particle_name": _particle_display_name(pdg, model),
            "from_node": ("vtx", prod_idx),
            "to_node": ("vtx", consumer_idx),
            "leg_number": leg_num,
            "type": "internal",
        })

    return edges


def edgelist_to_string(edges):
    """Convert a list of edge dicts to a compact string representation.

    Chains through the propagator graph so each vertex appears once,
    with all its external legs attached.

    Format:
      - External legs at a vertex:  name(num)-name(num)-...-V<id>
      - Propagator between vertices: ~name~
      - Branches (when a vertex has >1 propagator) are space-separated

    Examples:
      e+ e- > a > mu+ mu-:   e-(1)-e+(2)-V0~a~V1-mu+(3)-mu-(4)
      g g > g > t t~:        g(1)-g(2)-V0~g~V1-t(3)-t~(4)
      t-channel:             u~(1)-z(3)-V0~u~~V1-u(2)-g(4)

    Parameters
    ----------
    edges : list of dict

    Returns
    -------
    str
    """
    # Group external legs by vertex (merging initial and final)
    vtx_legs = {}  # vtx_id -> list of (leg_num, "name(num)")
    for edge in edges:
        name = edge["particle_name"]
        leg_num = edge["leg_number"]
        if edge["type"] == "external_initial":
            vtx_id = edge["to_node"][1]
            vtx_legs.setdefault(vtx_id, []).append(
                (leg_num, f"{name}({leg_num})")
            )
        elif edge["type"] == "external_final":
            vtx_id = edge["from_node"][1]
            vtx_legs.setdefault(vtx_id, []).append(
                (leg_num, f"{name}({leg_num})")
            )

    # Propagator adjacency: vtx_id -> list of (neighbor_vtx, particle_name)
    prop_adj = {}
    for edge in edges:
        if edge["type"] == "internal":
            fv = edge["from_node"][1]
            tv = edge["to_node"][1]
            name = edge["particle_name"]
            prop_adj.setdefault(fv, []).append((tv, name))
            prop_adj.setdefault(tv, []).append((fv, name))

    # All vertex IDs
    all_vtx = set(vtx_legs.keys()) | set(prop_adj.keys())

    # DFS traversal to build chains.
    # Each chain is a list of tokens that get joined with no separator:
    #   "legs-V0" + "~prop~" + "V1-legs" -> "legs-V0~prop~V1-legs"
    visited = set()
    chains = []

    def _vtx_str(vid):
        """Return the string for a vertex: its external legs + V<id>."""
        legs = vtx_legs.get(vid, [])
        legs_sorted = sorted(legs)
        leg_strs = [s for _, s in legs_sorted]
        if leg_strs:
            return "-".join(leg_strs) + f"-V{vid}"
        return f"V{vid}"

    def _dfs(vid, coming_from_prop=None):
        """DFS from vid, return a chain string.
        coming_from_prop is the propagator name that led here (for the
        connecting ~name~ prefix)."""
        visited.add(vid)
        vstr = _vtx_str(vid)

        # Get unvisited propagator neighbors
        neighbors = [(nv, pname) for nv, pname in prop_adj.get(vid, [])
                     if nv not in visited]

        if not neighbors:
            # Leaf vertex: just return its string
            return vstr

        # First neighbor continues the chain inline
        first_nv, first_pname = neighbors[0]
        sub = _dfs(first_nv)
        result = f"{vstr}~{first_pname}~{sub}"

        # Additional neighbors become separate branch chains
        for nv, pname in neighbors[1:]:
            sub = _dfs(nv)
            chains.append(f"{vstr}~{pname}~{sub}")

        return result

    # Find good starting vertices: prefer those with initial-state legs,
    # then most external legs, then lowest ID
    start_order = sorted(all_vtx, key=lambda v: (
        -sum(1 for e in edges
             if e["type"] == "external_initial" and e["to_node"] == ("vtx", v)),
        -len(vtx_legs.get(v, [])),
        v
    ))

    for start in start_order:
        if start not in visited:
            chain = _dfs(start)
            chains.insert(0, chain)  # main chain first

    return "  ".join(chains)
