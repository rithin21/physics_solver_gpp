from __future__ import annotations


def result_to_wl_graph(result):
    """ReasoningResult -> (nodes, edges) for wl_histogram."""
    problem = result.problem
    constraints = getattr(result, "applied_constraints", None)
    if constraints is None:
        constraints = result.constraints_fired
    fired = set(constraints)
    target = problem.target
    nodes: dict[str, str] = {}
    edges: list[tuple[str, str, str]] = []

    def qty_node(sym: str) -> str:
        q = problem.quantities.get(sym)
        if q is None:
            origin = "derived"          # solved by an earlier step
        elif q.source_text in fired:
            origin = "implied"          # set by a constraint / meta rule
        else:
            origin = "given"
        nodes[f"q:{sym}"] = f"{origin}:{sym}{'*' if sym == target else ''}"
        return f"q:{sym}"

    for i, step in enumerate(result.steps):
        eq, law = f"eq:{i}", f"law:{i}"
        nodes[eq] = step.equation_node
        nodes[law] = step.law_node
        for sym in step.substitution:
            edges.append((qty_node(sym), eq, "input_of"))
        edges.append((eq, qty_node(step.solved_symbol), "produces"))
        edges.append((eq, law, "expressed_as"))

    for cid in constraints:
        c = f"c:{cid}"
        for sym, q in problem.quantities.items():
            if q.source_text == cid and f"q:{sym}" in nodes:
                nodes[c] = cid
                edges.append((c, f"q:{sym}", "implies"))

    return nodes, edges

def case_to_wl_graph(case,graph=None):
    """RetrievedCase -> (nodes, edges). Approximate: cases don't store
    which symbols feed which equation, so all inputs go to the first one."""
    nodes: dict[str, str] = {}
    edges: list[tuple[str, str, str]] = []
    given = set(case.known_symbols)
    implied = set(case.implied_values) - given

    def qty(sym: str, origin: str) -> str:
        nodes[f"q:{sym}"] = f"{origin}:{sym}{'*' if sym == case.unknown else ''}"
        return f"q:{sym}"

    eqs, laws = case.equations_used, case.law_nodes
    for i, eq_id in enumerate(eqs):
        nodes[f"eq:{i}"] = eq_id
        nodes[f"law:{i}"] = laws[i] if i < len(laws) else (laws[-1] if laws else "law_unknown")
        edges.append((f"eq:{i}", f"law:{i}", "expressed_as"))
        if i > 0:
            edges.append((f"eq:{i-1}", f"eq:{i}", "feeds"))

    if eqs:
        for sym in given:
            edges.append((qty(sym, "given"), "eq:0", "input_of"))
        for sym in implied:
            edges.append((qty(sym, "implied"), "eq:0", "input_of"))
        edges.append((f"eq:{len(eqs)-1}", qty(case.unknown, "derived"), "produces"))

    if implied:
        for cid in case.constraints_fired:
            nodes[f"c:{cid}"] = cid
            syms = set(implied)                      # fallback: unknown constraint
            if graph is not None:
                try:
                    syms = (set(graph.node(cid).get("implies", {})) & implied) or syms
                except Exception:
                    pass
            for sym in syms:
                edges.append((f"c:{cid}", f"q:{sym}", "implies"))

    return nodes, edges

def query_to_wl_graph(problem, graph):
    """ExtractedProblem + PhysicsKnowledgeGraph -> predicted (nodes, edges), pre-solve."""
    nodes: dict[str, str] = {}
    edges: list[tuple[str, str, str]] = []
    target = problem.target
    given = set(problem.quantities)
    trig = set(problem.trigger_phrases)

    implied: dict[str, str] = {}          # symbol -> constraint id
    for cid, attrs in graph.nodes_by_type("constraint"):
        if any(t in trig for t in attrs.get("trigger_phrases", [])):
            for sym in attrs.get("implies", {}):
                if sym not in given:
                    implied[sym] = cid

    origin = {s: "given" for s in given}
    origin.update({s: "implied" for s in implied})
    known = set(origin)

    def qty(sym: str) -> str:
        nodes[f"q:{sym}"] = f"{origin.get(sym, 'derived')}:{sym}{'*' if sym == target else ''}"
        return f"q:{sym}"

    equations = graph.nodes_by_type("equation")
    used: set[str] = set()
    path = []                              # (node_id, attrs, solved_symbol)
    for _ in range(20):
        enabled = []
        for nid, attrs in equations:
            unk = set(attrs["symbols"]) - known
            if nid not in used and len(unk) == 1:
                enabled.append((nid, attrs, next(iter(unk))))
        if not enabled:
            break
        direct = [e for e in enabled if e[2] == target]
        chosen = direct[:1] or enabled
        for nid, attrs, sym in chosen:
            used.add(nid)
            path.append((nid, attrs, sym))
            known.add(sym)
        if target in known:
            break

    for i, (nid, attrs, sym) in enumerate(path):
        nodes[f"eq:{i}"] = nid
        law = graph.incoming(nid, "expressed_as") or graph.outgoing(nid, "derives_from")
        nodes[f"law:{i}"] = law[0] if law else "law_unknown"
        edges.append((f"eq:{i}", f"law:{i}", "expressed_as"))
        for s in set(attrs["symbols"]) - {sym}:
            edges.append((qty(s), f"eq:{i}", "input_of"))
        edges.append((f"eq:{i}", qty(sym), "produces"))

    if implied:
        for cid in set(implied.values()):
            nodes[f"c:{cid}"] = cid
            for sym, c in implied.items():
                if c == cid and f"q:{sym}" in nodes:
                    edges.append((f"c:{cid}", f"q:{sym}", "implies"))
    return nodes, edges