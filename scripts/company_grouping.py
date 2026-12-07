"""Small, dependency-free helpers for fuzzy grouping of merchant names."""
from difflib import SequenceMatcher

from audit_v1 import entity_group


def normalize_company_key(company):
    """Use the canonical company grouping helper from ``audit_v1``."""
    return entity_group(company)


def _similarity(left, right):
    return SequenceMatcher(None, left, right).ratio()


def group_company_names(companies, threshold=0.9, method="components"):
    """Return fuzzy clusters of normalized names.

    ``components`` is single-link clustering: any chain of qualifying pairs is
    joined. ``anchor`` compares each name only with a fixed cluster anchor.
    Empty names are omitted because they do not identify a merchant.
    """
    names = sorted({normalize_company_key(name) for name in companies} - {""})
    if method not in {"components", "anchor"}:
        raise ValueError("method must be 'components' or 'anchor'")

    if method == "components":
        parent = list(range(len(names)))

        def find(index):
            while parent[index] != index:
                parent[index] = parent[parent[index]]
                index = parent[index]
            return index

        def union(left, right):
            root_left, root_right = find(left), find(right)
            if root_left != root_right:
                parent[max(root_left, root_right)] = min(root_left, root_right)

        for i, left in enumerate(names):
            for j in range(i + 1, len(names)):
                if _similarity(left, names[j]) >= threshold:
                    union(i, j)
        clusters = {}
        for i, name in enumerate(names):
            clusters.setdefault(find(i), []).append(name)
        return sorted((tuple(group) for group in clusters.values()), key=lambda g: g[0])

    # Deterministic anchor: longest name first, then lexical order.
    ordered = sorted(names, key=lambda name: (-len(name), name))
    clusters = []
    anchors = []
    for name in ordered:
        matches = [( _similarity(name, anchor), i)
                   for i, anchor in enumerate(anchors)
                   if _similarity(name, anchor) >= threshold]
        if matches:
            _, index = max(matches, key=lambda item: (item[0], -item[1]))
            clusters[index].append(name)
        else:
            anchors.append(name)
            clusters.append([name])
    return sorted((tuple(sorted(group)) for group in clusters), key=lambda g: g[0])
