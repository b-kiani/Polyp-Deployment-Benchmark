"""Check published CSVs without private data. Ordinals index the zero-based sorted image stems.
Component numbers follow first appearance in ascending ordinal order. Partitions are numbered 1-3.
These checks establish consistency of the listed constraints only. They cannot rule out missing links.
"""
from pathlib import Path
from collections import Counter
import csv
import hashlib

BASE = Path(__file__).resolve().parent

def check(condition, message):
    if not condition:
        raise ValueError(message)

def read(name, expected):
    text = (BASE / name).read_text(encoding="utf-8")
    check(hashlib.sha256(text.encode()).hexdigest() == expected, "Unexpected content in " + name)
    return list(csv.DictReader(text.splitlines()))

links = read("split_constraints.csv", "452076685ca6fa955761ea1f191fee85f70390bc1df89b1195e8895b5782e514")
splits = read("provisional_splits.csv", "ad5d29fbbc57a94fa6add0ef5416daa12a80471ea8be2631ef98a7e74718a88a")
check(Counter(r["reason"] for r in links) == {"automated": 18, "visual": 4}, "Review counts")
check(len(splits) == 3000, "Assignment count")
parent = list(range(1000))

def root(i):
    while parent[i] != i:
        i = parent[i]
    return i

seen = set()
for row in links:
    a, b = int(row["first_ordinal"]), int(row["second_ordinal"])
    check(0 <= a < b < 1000 and (a,b) not in seen, "Invalid or duplicate pair")
    seen.add((a,b))
    parent[root(b)] = root(a)
keys = {}
component = [keys.setdefault(root(i),len(keys)) for i in range(1000)]
check(len(keys) == 978, "Component count")
test_sets = []
for fold in ("1", "2", "3"):
    rows = [r for r in splits if r["partition"] == fold]
    roles = {int(r["ordinal"]):r["role"] for r in rows}
    check(len(rows) == 1000 and set(roles) == set(range(1000)), "Incomplete partition")
    check(Counter(roles.values()) == {"train":700, "val":100, "test":200}, "Role counts")
    check(all(int(r["component"]) == component[int(r["ordinal"])] for r in rows), "Components")
    check(all(roles[i] == roles[j] for i,j in seen), "Pair crosses a split boundary")
    test_sets.append({i for i,role in roles.items() if role == "test"})
check(test_sets[0] == test_sets[1] == test_sets[2], "Holdout differs between partitions")
print("PASS | 3 partitions | 978 components | 22 links preserved | same 200 test images")
