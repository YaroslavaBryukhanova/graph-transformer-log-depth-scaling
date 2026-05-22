import re
import random
import string

import networkx as nx


def _var_names(n):
    """Generate n unique short variable names"""
    names = list(string.ascii_lowercase)
    for a in string.ascii_lowercase:
        for b in string.ascii_lowercase:
            names.append(a + b)
            if len(names) >= n:
                return names[:n]
    return names[:n]


def graph_to_equations_prompt(instance):
    """
    Build the equations prompt used in evaluation.

    Each edge u->v becomes "var_v = var_u".
    Source nodes get numeric values.
    The model must return the value of the target variable.

    Returns: (system_msg, user_msg, correct_answer)
    """
    G = instance['graph']
    target = instance['target']
    N = instance['N']

    # Random variable names
    var_list = _var_names(N)
    random.shuffle(var_list)
    node_to_var = {node: var_list[i] for i, node in enumerate(sorted(G.nodes()))}

    # Source nodes get numeric values
    sources = [n for n in G.nodes() if G.in_degree(n) == 0]
    avail = list(range(10))
    random.shuffle(avail)
    source_val = {s: avail[i % 10] for i, s in enumerate(sources)}
    # Keep different chains distinct when possible
    if len(sources) >= 2 and len(set(source_val.values())) == 1:
        source_val[sources[1]] = (source_val[sources[0]] + 1) % 10

    # Propagate values through the graph
    node_val = dict(source_val)
    for node in nx.topological_sort(G):
        if node in source_val:
            continue
        preds = list(G.predecessors(node))
        if preds:
            node_val[node] = node_val[preds[0]]

    # Build assignment list
    eqs = []
    for s in sources:
        eqs.append(f"{node_to_var[s]} = {source_val[s]}")
    edge_eqs = [f"{node_to_var[v]} = {node_to_var[u]}" for u, v in G.edges()]
    random.shuffle(edge_eqs)
    eqs.extend(edge_eqs)
    random.shuffle(eqs)

    eq_str = ". ".join(eqs) + "."
    target_var = node_to_var[target]
    correct = node_val[target]

    system_msg = (
        "You are solving a variable assignment problem. "
        "Variables are assigned either numeric values or the values of other variables. "
        "Determine the numeric value of the asked variable by following "
        "the chain of assignments."
    )
    user_msg = (
        f"{eq_str}\n\n"
        f"What is the value of {target_var}? "
        f"Say directly only the numeric value, without any other words."
    )
    return system_msg, user_msg, correct


def extract_answer(response_text, max_val):
    """Extract an integer answer from LLM response."""
    # Try "Answer: X" or "value: X" pattern
    m = re.search(r'(?:answer|result|value)\s*[:=]\s*(\d+)', response_text, re.I)
    if m:
        val = int(m.group(1))
        if 0 <= val < max_val:
            return val
    # Fallback: for short responses take first number, for CoT take last
    numbers = re.findall(r'\b(\d+)\b', response_text.strip())
    if numbers:
        candidate = int(numbers[-1]) if len(response_text) > 30 else int(numbers[0])
        if 0 <= candidate < max_val:
            return candidate
    return -1
