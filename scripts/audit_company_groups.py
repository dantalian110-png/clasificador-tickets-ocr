"""Compare exact, fuzzy-component, and anchor merchant groups on train."""
from collections import Counter
from pathlib import Path

import pandas as pd

from company_grouping import group_company_names, normalize_company_key

BASE = Path(__file__).resolve().parent.parent
CSV = BASE / "outputs" / "sroie_train_lines_v1.csv"
THRESHOLD = 0.9


def report(method, names, tickets_per_name):
    groups = group_company_names(names, threshold=THRESHOLD, method=method)
    ticket_sizes = [sum(tickets_per_name[name] for name in group) for group in groups]
    print("METHOD", method, "groups", len(groups),
          "largest_name_count", max(map(len, groups), default=0),
          "largest_ticket_count", max(ticket_sizes, default=0))
    large = [(group, sum(tickets_per_name[name] for name in group))
             for group in groups if len(group) > 3]
    print("GROUPS_OVER_3_NAMES", len(large))
    for group, ticket_count in sorted(large, key=lambda item: (-len(item[0]), item[0])):
        print("LARGE_GROUP", "names", len(group), "tickets", ticket_count,
              "members", group)
    largest_groups = sorted(groups, key=lambda group: (-len(group), group))[:10]
    print("TOP_GROUPS", [(len(group), sum(tickets_per_name[n] for n in group), group)
                         for group in largest_groups])


def main():
    frame = pd.read_csv(CSV)
    tickets = frame[["ticket_id", "company_group"]].drop_duplicates()
    tickets["name_key"] = tickets["company_group"].map(normalize_company_key)
    name_counts = Counter(tickets["name_key"])
    print("TICKETS", len(tickets), "EXACT_GROUPS", tickets.company_group.nunique(),
          "NORMALIZED_KEYS", len(name_counts))
    names = list(name_counts)
    report("components", names, name_counts)
    report("anchor", names, name_counts)


if __name__ == "__main__":
    main()
