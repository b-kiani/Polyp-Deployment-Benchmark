"""Run from the repository checkout with Python 3. No data download is needed.

N0 used eight examples in a disposable engineering check. Three of those fell
in the later provisional test set. Exclude those three singleton components
from every role, retaining the original zero-based ordinals and component labels.
This verifies the known constraints only. Patient independence remains unverified.
"""
import csv
import hashlib
from collections import Counter
from pathlib import Path

BASE = Path(__file__).resolve().parent
SMOKE = {138, 224, 395, 572, 719, 779, 867, 906}
EXCLUDE = {138, 395, 719}

def check(ok, reason):
    if not ok:
        raise ValueError(reason)

def read(filename, checksum):
    # Normalise checkout line endings before comparing with the LF release.
    raw = (BASE / filename).read_bytes().replace(b"\r\n", b"\n")
    check(hashlib.sha256(raw).hexdigest() == checksum, "Digest mismatch for " + filename)
    return list(csv.DictReader(raw.decode("ascii").splitlines()))

prior = read("provisional_splits.csv", "ad5d29fbbc57a94fa6add0ef5416daa12a80471ea8be2631ef98a7e74718a88a")
links = read("split_constraints.csv", "452076685ca6fa955761ea1f191fee85f70390bc1df89b1195e8895b5782e514")
rows = read("n3_splits.csv", "a10b3b91dc5536e99defe5774b4a8ecd653840d0b2ea80e8de65af9530f6f60f")
check(len(rows) == 2991 and len(prior) == 3000, "Unexpected row count")
check(len(links) == 22, "Incomplete constraints")
expected = [r for r in prior if int(r["ordinal"]) not in EXCLUDE]
expected.sort(key=lambda r: (int(r["partition"]), int(r["ordinal"])))
check(rows == expected, "Unexpected reassignment, reindexing or sort order")
holdouts = []
for fold in ("1","2","3"):
    old = {int(r["ordinal"]): r for r in prior if r["partition"] == fold}
    check({i for i in SMOKE if old[i]["role"] == "test"} == EXCLUDE, "N0 overlap differs")
    sizes = Counter(r["component"] for r in old.values())
    check(all(sizes[old[i]["component"]] == 1 for i in EXCLUDE), "Excluded component has other images")
    new = {int(r["ordinal"]): r for r in rows if r["partition"] == fold}
    check(set(new) == set(range(1000)) - EXCLUDE, "Unexpected ordinal set")
    check(Counter(r["role"] for r in new.values()) == {"train":700,"val":100,"test":197}, "Role counts")
    components = {}
    for r in new.values():
        check(components.setdefault(r["component"],r["role"]) == r["role"], "Split component")
    check(len(components) == 975, "Component count differs")
    for edge in links:
        a,b = int(edge["first_ordinal"]),int(edge["second_ordinal"])
        check(a in new and b in new and new[a]["component"] == new[b]["component"], "Broken link")
    holdouts.append({i for i,r in new.items() if r["role"] == "test"})
    check(holdouts[-1].isdisjoint(SMOKE), "N0 examples remain in the holdout")
check(holdouts[0] == holdouts[1] == holdouts[2], "Holdouts differ")
print("PASS | 3 partitions | 700 train / 100 val / 197 common test | 975 components | 22 links preserved")
