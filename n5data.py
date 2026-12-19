"""N5 private data loader for Kvasir-SEG and FAR-POLYP-SEG.

Stage n3_splits.csv and far_audit.json next to this file. Pass an ephemeral
directory outside notebook outputs as root. Clean it up after all workers exit.
Set KVASIR_ARCHIVE or FAR_ARCHIVE to use the corresponding original ZIP offline.

Kvasir-SEG, Jha et al., https://datasets.simula.no/kvasir-seg/
FAR-POLYP-SEG, Lalinia et al., https://doi.org/10.5281/zenodo.20284781
CC BY 4.0 for FAR-POLYP-SEG, https://creativecommons.org/licenses/by/4.0/
"""
import csv
import hashlib
import http.client
import io
import json
import os
import random
import re
import ssl
import tempfile
import time
import zipfile
from collections import Counter, defaultdict
from contextlib import contextmanager
from pathlib import Path, PurePosixPath
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import numpy as np
from PIL import Image

_BASE = Path(__file__).resolve().parent
_FAR_AUDIT = "f6dedd295f822165f11cd41a8e9520047fa1e59f9be507eae7b7c00f787ad7b6"
_METADATA = None

URL = "https://datasets.simula.no/downloads/kvasir-seg.zip"
EXPECTED = "03b30e21d584e04facf49397a2576738fd626815771afbbf788f74a7153478f7"
def sha(b):
    return hashlib.sha256(b).hexdigest()
def verified_source():
    req = Request(URL, headers={"User-Agent":"CBMS-academic-audit/1.0"})
    try:
        return urlopen(req, timeout=60)
    except URLError as e:
        if not isinstance(e.reason, ssl.SSLCertVerificationError) or e.reason.verify_code not in (20,21):
            raise
    # Complete an omitted intermediate in a process-local context. Keep chain and hostname checks.
    # Issuer: https://www.sectigo.com/knowledge-base/detail/Access-New-Sectigo-Certificate-Chain
    # Digest: https://radar.cloudflare.com/certificate-transparency/ca/8C54C334B66BA4E426772AF4A3F9136C19A1AEC729FDB28C535C07A5A4EF22E0
    fingerprint = "8c54c334b66ba4e426772af4a3f9136c19a1aec729fdb28c535c07a5a4ef22e0"
    for url in ("https://crt.sectigo.com/SectigoPublicServerAuthenticationCADVR36.crt",
                "http://crt.sectigo.com/SectigoPublicServerAuthenticationCADVR36.crt",
                "https://ssl-tools.net/certificates/dd55b4520291e276588f0dd02fafd83a7368e0fa.pem"):
        try:
            with urlopen(url,timeout=12) as response:
                der = response.read(16384)
            if der.startswith(b"-----BEGIN"):
                der = ssl.PEM_cert_to_DER_cert(der.decode("ascii"))
            if sha(der) != fingerprint:
                continue
        except (OSError, ValueError):
            continue
        ctx = ssl.create_default_context()
        ctx.verify_flags &= ~ssl.VERIFY_X509_PARTIAL_CHAIN
        ctx.load_verify_locations(cadata=ssl.DER_cert_to_PEM_cert(der))
        return urlopen(req, timeout=60, context=ctx)
    raise OSError("Verified issuer unavailable. Attach original archive and rerun.")

FAR_SHA256 = "026a7b1e2ce9407e77b73373e999afcdbcbac776c5ac84c7944acf6285ed994d"
FAR_URLS = (
    "https://zenodo.org/records/20284781/files/Dataset.zip",
    "https://zenodo.org/api/records/20284781/files/Dataset.zip/content",
    "https://zenodo.org/records/20284781/files/Dataset.zip?download=1",
)


def _public(name, digest):
    data = (_BASE / name).read_bytes().replace(b"\r\n", b"\n")
    if sha(data) != digest:
        raise ValueError("Unexpected release digest for " + name)
    return data


def _verify(path, expected):
    if not path.is_file():
        raise FileNotFoundError("Supply an original dataset ZIP")
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != expected:
            raise ValueError("Archive SHA-256 mismatch")
    return path


@contextmanager
def _download_lock(path):
    # Kaggle workers share a temporary directory. A crashed process releases
    # the advisory lock. A verified file is always published by atomic rename.
    if os.name == "posix":
        import fcntl
        with path.open("a+b") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            yield
    else:
        yield


def _archive(root, *, far=False):
    var, name, expected, limit = (
        ("FAR_ARCHIVE", "FAR-POLYP-SEG-20284781.zip", FAR_SHA256, 512)
        if far else ("KVASIR_ARCHIVE", "kvasir-seg.zip", EXPECTED, 128)
    )
    attached = os.environ.get(var, "").strip()
    if attached:
        return _verify(Path(attached), expected)

    folder = Path(root).resolve()
    if folder.is_relative_to(Path("/kaggle/working").resolve()):
        raise ValueError("Keep archives in private temporary storage outside notebook outputs")
    folder.mkdir(exist_ok=True, parents=True)
    dest = folder / name
    if dest.exists():
        return _verify(dest, expected)
    with _download_lock(folder / (name + ".lock")):
        if dest.exists():
            return _verify(dest, expected)
        errors = []
        attempts = 6 if far else 4
        for attempt in range(attempts):
            pause = min(30, 2 ** (attempt + 1))
            tmp = None
            try:
                if far:
                    req = Request(FAR_URLS[attempt % len(FAR_URLS)], headers={
                        "User-Agent": "FAR-POLYP-SEG-academic-validation/1.0",
                        "Accept-Encoding": "identity",
                    })
                    stream = urlopen(req, timeout=120)
                else:
                    stream = verified_source()
                with stream as src, tempfile.NamedTemporaryFile(dir=folder, delete=False) as f:
                    tmp = Path(f.name)
                    if src.status != 200 or not src.geturl().startswith("https://"):
                        raise OSError("Invalid archive response")
                    if src.read(4) != b"PK\x03\x04":
                        raise OSError("Non-ZIP response")
                    f.write(b"PK\x03\x04")
                    while chunk := src.read(2**20):
                        f.write(chunk)
                        if f.tell() > limit * 2**20:
                            raise ValueError("Unexpected archive size")
                    length = src.headers.get("Content-Length")
                    if length and int(length) != f.tell():
                        raise OSError("Truncated archive")
                _verify(tmp, expected)
                tmp.replace(dest)
                return dest
            except HTTPError as exc:
                errors.append(f"HTTP {exc.code}")
                after = exc.headers.get("Retry-After", "") if exc.headers else ""
                exc.close()
                if after.isdigit():
                    if int(after) > 120:
                        break
                    pause = max(pause, int(after))
            except (OSError, ValueError, http.client.HTTPException) as exc:
                errors.append(type(exc).__name__)
            finally:
                if tmp is not None:
                    tmp.unlink(missing_ok=True)
            if attempt + 1 < attempts:
                time.sleep(pause)
        raise RuntimeError(f"Could not verify {name} ({', '.join(errors)}). Supply it via {var}.")


# Kvasir identifiers and all assignments are reconstructed with the released
# N4 worker. Only aggregate fingerprints and published ordinals are embedded.
def inventory(z):
    pairs = {"images":{}, "masks":{}}
    for item in z.infolist():
        path = PurePosixPath(item.filename)
        group = path.parent.name.lower()
        if group not in pairs or path.suffix.lower() not in {".jpg",".jpeg"} or path.name.startswith("."):
            continue
        if path.stem in pairs[group]:
            raise ValueError("Duplicate image or mask identifier")
        pairs[group][path.stem] = item.filename
    if not pairs["images"] or pairs["images"].keys() != pairs["masks"].keys():
        raise ValueError("Empty or unmatched image and mask identifiers")
    return pairs

SPLIT_EXPECTED = "76f2cd0ec00d8489952e203bfce722b5dcbd13ad234bc7e125c867cf984aa0d6"
LINKS = [(17, 985), (69, 174), (112, 989), (141, 990), (308, 675), (361, 977), (393, 978), (422, 501), (464, 477), (477, 927), (488, 979), (519, 980), (528, 602), (536, 701), (550, 981), (609, 982), (662, 665), (672, 983), (704, 984), (767, 986), (798, 987), (866, 904)]
def rebuild(ids):
    if len(ids)!=1000 or len(set(ids))!=1000 or len(LINKS)!=22:
        raise ValueError("Cohort mismatch")
    parent=list(range(len(ids)))
    def root(i):
        while i!=parent[i]:
            i=parent[i]
        return i
    for i,j in sorted(LINKS):
        a,b=sorted((root(i),root(j)))
        parent[b]=a
    c=defaultdict(list)
    for i in range(len(ids)):
        c[root(i)].append(i)
    def order(groups,key):
        return sorted(groups,key=lambda g:sha((str(key)+"|"+"|".join(ids[i] for i in g)).encode()))
    def take(groups,target):
        cut=min(range(1,len(groups)),key=lambda k:abs(sum(len(g) for g in groups[:k])-target))
        return groups[:cut],groups[cut:]
    test,pool=take(order(list(c.values()),2027),200)
    rows,parts=[],{}
    for fold in (1,2,3):
        val,train=take(order(pool,2027+fold),100)
        role={}
        for name,bucket in (("train",train),("val",val),("test",test)):
            for g in bucket:
                gid=sha("|".join(ids[i] for i in g).encode())
                for i in g:
                    role[i]=name
                    rows.append(dict(partition=fold,id=ids[i],component=gid,role=name,provisional=True))
        if len(role)!=1000 or any(role[i]!=role[j] for i,j in LINKS):
            raise ValueError("Split safeguard failure")
        parts[fold]=role
    buf=io.StringIO(newline="")
    w=csv.DictWriter(buf, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
    if sha(buf.getvalue().encode())!=SPLIT_EXPECTED:
        raise ValueError("N1c split hash mismatch")
    compact={}
    csvbuf=io.StringIO()
    writer=csv.writer(csvbuf,lineterminator="\n")
    writer.writerow(["partition","ordinal","component","role"])
    for fold in sorted(parts):
        for i in range(len(ids)):
            key=compact.setdefault(root(i),len(compact))
            if i in (138,395,719):
                if parts[fold].pop(i)!="test" or len(c[root(i)])!=1:
                    raise ValueError("Quarantine changed")
                continue
            writer.writerow([fold,i,key,parts[fold][i]])
        if Counter(parts[fold].values()) != dict(train=700,val=100,test=197):
            raise ValueError("Unexpected role counts")
    if sha(csvbuf.getvalue().encode())!=N3_HASH:raise ValueError("N3 split mismatch")
    return parts
SUBSETS={1: '7fde2e5ccb05dce2dfe46454bd400c840fe94766f101cfae29b2168e24cd3ae7', 2: '6d0828cdec4297dd6cb357ea7213676eac66e49c0dd06ceec67f040c9329ec7a', 3: 'ce95bb14768d380bd0e4b7119ab62722facac7548f5489fea2e16410a85c8e25'}
def development_order(roles, fold):
    chosen={}
    for label,n,seed in (("train",700,703),("val",100,704)):
        idx=[i for i in range(1000) if roles.get(i)==label]
        if len(idx)!=n or {138,395,719}.intersection(idx):
            raise ValueError("Unsafe development membership")
        random.Random(seed).shuffle(idx)
        chosen[label]=idx
    if sha(json.dumps(chosen).encode())!=SUBSETS[fold]:
        raise ValueError("N4 development order mismatch")
    return chosen
N3_HASH="a10b3b91dc5536e99defe5774b4a8ecd653840d0b2ea80e8de65af9530f6f60f"


def _assignments(ids):
    raw = _public("n3_splits.csv", N3_HASH)
    roles = rebuild(ids)
    rows = list(csv.DictReader(raw.decode("ascii").splitlines()))
    groups, holdout, validation = {}, None, {}
    if len(rows) != 2991:
        raise ValueError("Incomplete assignment file")
    for p in (1, 2, 3):
        part = {int(r["ordinal"]): r for r in rows if int(r["partition"]) == p}
        if {i: r["role"] for i, r in part.items()} != roles[p]:
            raise ValueError("N3 role mismatch")
        component_roles = {}
        for i, row in part.items():
            g = int(row["component"])
            if groups.setdefault(i, g) != g or component_roles.setdefault(g, row["role"]) != row["role"]:
                raise ValueError("Inconsistent N3 component")
        if len(component_roles) != 975 or any(groups[a] != groups[b] for a, b in LINKS):
            raise ValueError("N3 grouping mismatch")
        test = sorted(i for i, r in part.items() if r["role"] == "test")
        if len(test) != 197 or len({groups[i] for i in test}) != 194:
            raise ValueError("Unexpected internal cohort")
        if holdout is not None and test != holdout:
            raise ValueError("Internal cohort changed by partition")
        holdout = test
        validation[p] = development_order(roles[p], p)["val"]
    return groups, holdout, validation


def _kvasir(root, partition=None, *, images_only=False):
    if partition is not None and (type(partition) is not int or partition not in (1, 2, 3)):
        raise ValueError("Invalid validation partition")
    with zipfile.ZipFile(_archive(root)) as z:
        pairs = inventory(z)
        ids = sorted(pairs["images"])
        groups, test, val = _assignments(ids)
        chosen = test if partition is None else val[partition]
        if images_only:
            return [z.read(pairs["images"][ids[i]]) for i in chosen]
        return [(groups[i], z.read(pairs["images"][ids[i]]), z.read(pairs["masks"][ids[i]]))
                for i in chosen]


def load_timing(root):
    """Return only the 100 encoded partition-1 validation images in N4 order."""
    return _kvasir(root, 1, images_only=True)


def load_val(root, p):
    """Return (component, image bytes, mask bytes) in N4 validation order."""
    if p is None:
        raise ValueError("A validation partition is required")
    return _kvasir(root, p)


# The N3 ordering and folder links are part of the cohort fingerprint.
def far_inventory(z: zipfile.ZipFile):
    """Return (patient folder, raw JPEG member, mask member or None) sorted by patient number.

    None is reserved for explicitly labelled Healthy frames. Pair masks by
    patient and filename only. Never infer a negative label from a missing mask.
    Call far_archive before this function to verify the pinned release.
    """
    groups = {kind: {} for kind in ("healthy", "polyp", "binarymask", "annotated")}
    patients = {}
    for info in z.infolist():
        if info.is_dir():
            continue
        parts = info.filename.replace("\\", "/").split("/")
        if "__MACOSX" in parts or parts[-1].startswith("."):
            continue
        if not parts[-1].casefold().endswith((".jpg", ".jpeg")):
            continue
        if len(parts) < 3 or ".." in parts or not 0 < info.file_size <= 8 * 2**20:
            raise ValueError("Unexpected FAR image entry")
        patient, role, name = parts[-3:]
        m = re.fullmatch(r"patient[ _-]*(\d+)", patient, flags=re.I)
        role = role.casefold()
        if m is None or role not in groups:
            raise ValueError("Unrecognised patient or frame type in FAR")
        number = int(m.group(1))
        if patients.setdefault(number, patient).casefold() != patient.casefold():
            raise ValueError("Ambiguous patient folder")
        key = number, name.casefold()
        if key in groups[role]:
            raise ValueError("Duplicate patient, frame type and filename")
        groups[role][key] = info.filename
    polyps, masks = groups["polyp"], groups["binarymask"]
    normals = groups["healthy"]
    if polyps.keys() != masks.keys() or polyps.keys() != groups["annotated"].keys():
        raise ValueError("Unmatched FAR images, masks or overlays")
    positive_patients = {k[0] for k in polyps}
    normal_only = set(patients) - positive_patients
    counts = (len(patients), len(polyps), len(normals), len(positive_patients),
              len(normal_only), sum(k[0] in normal_only for k in normals))
    if counts != (455, 432, 7749, 187, 268, 4802):
        raise ValueError(f"Unexpected FAR cohort counts {counts}")
    rows = [(patients[k[0]], member, masks[k]) for k, member in polyps.items()]
    rows += [(patients[k[0]], member, None) for k, member in normals.items()]
    return sorted(rows, key=lambda r: (int(re.search(r"\d+$", r[0]).group()), r[1].casefold()))


def cohort(z,records):
    """Quarantine every member of repeated RGB groups before model scoring.
    Link all patient folders sharing an image for the uncertainty analysis.
    """
    def digest(b):
        return hashlib.sha256(b).hexdigest()
    pids=sorted({r[0] for r in records})
    index={p:i for i,p in enumerate(pids)}
    parent=list(range(len(pids)))
    def find(i):
        while i!=parent[i]:
            i=parent[i]
        return i
    groups=defaultdict(list)
    masks={}
    pos_pids=set()
    for i,(p,x,y) in enumerate(records):
        with Image.open(io.BytesIO(z.read(x))) as f:
            rgb=f.convert("RGB")
            h=digest(str(rgb.size).encode()+rgb.tobytes())
        groups[h].append(i)
        if y:
            pos_pids.add(p)
            with Image.open(io.BytesIO(z.read(y))) as gt:
                a=np.asarray(gt.convert("L"))>=128
                if gt.size!=rgb.size or not a.any() or a.all():
                    raise ValueError("Invalid FAR mask")
                masks[i]=digest(a.tobytes())
    removed=set()
    affected=set()
    summary=Counter(dict(mixed_labels=0,positive_mask_disagreements=0,repeated_positive_groups=0,
                         repeated_normal_groups=0,cross_folder_groups=0))
    for members in groups.values():
        if len(members)==1:continue
        removed.update(members)
        folders={index[records[i][0]] for i in members}
        affected.update(folders)
        summary["cross_folder_groups"]+=int(len(folders)>1)
        summary["mixed_labels"]+=int(len({i in masks for i in members})>1)
        pos=members[0] in masks
        summary["repeated_positive_groups" if pos else "repeated_normal_groups"]+=1
        if pos:
            summary["positive_mask_disagreements"]+=int(len({masks.get(i) for i in members})>1)
        for j in folders:
            a,b=sorted((find(min(folders)),find(j)))
            parent[b]=a
    roots=[find(i) for i in range(len(parent))]
    eligible=[i for i in range(len(records)) if i not in removed]
    def stats(idx):
        pts={index[records[i][0]] for i in idx}
        return len(idx),len(pts),len({roots[p] for p in pts})
    positive,positive_folders,positive_clusters=stats([i for i in eligible if i in masks])
    controls,control_folders,control_clusters=stats([i for i in eligible if i not in masks])
    locked=dict(summary,unique_rgb=len(groups),removed=len(removed),
                removed_positive=sum(i in masks for i in removed),removed_normal=sum(i not in masks for i in removed),
                affected_folders=len(affected),all_clusters=len(set(roots)),largest_cluster=max(Counter(roots).values()),
                eligible=len(eligible),eligible_folders=stats(eligible)[1],eligible_clusters=stats(eligible)[2],
                positive=positive,positive_folders=positive_folders,positive_clusters=positive_clusters,
                controls=controls,control_folders=control_folders,control_clusters=control_clusters,
                controls_negative_only=sum(records[i][0] not in pos_pids for i in eligible if i not in masks),
                selection_sha256=digest(json.dumps([eligible,roots],separators=(",",":")).encode()))
    if (len(records), len(groups), len(removed), locked["cross_folder_groups"], locked["mixed_labels"]) != (8181, 8132, 87, 37, 0):
        raise ValueError("FAR duplicate audit changed")
    return locked,removed,roots,{index[p] for p in pos_pids}


def _far(root):
    # Reuse the pinned N3 overlap evidence for the two exact source ZIPs.
    # Rebuild the inventory, duplicate exclusions and links from the FAR pixels.
    audit = json.loads(_public("far_audit.json", _FAR_AUDIT))
    if (audit["far_sha256"] != FAR_SHA256 or audit["kvasir_sha256"] != EXPECTED
            or audit["split"] != N3_HASH or audit["exact_reference_n"] != 1000
            or audit["similarity_reference_n"] != 800 or audit["exact_files"] != 0
            or audit["exact_rgb"] != 0 or audit["similarity_alerts"] != 0):
        raise ValueError("Cross-source audit does not match")
    with zipfile.ZipFile(_archive(root, far=True)) as z:
        records = far_inventory(z)
        locked, removed, roots, positive_folders = cohort(z, records)
        if locked != audit["cohort"]:
            raise ValueError("FAR selection or cluster fingerprint changed")
        folders = {name: j for j, name in enumerate(sorted({r[0] for r in records}))}
        cases = {"positive": [], "healthy": []}
        metadata = {"positive": [], "healthy": []}
        for ordinal, (name, image, mask) in enumerate(records):
            if ordinal in removed:
                continue
            key = "positive" if mask is not None else "healthy"
            folder = folders[name]
            cases[key].append((roots[folder], z.read(image), z.read(mask) if mask is not None else None))
            metadata[key].append((folder, folder in positive_folders))
    for key, count, nfolders, nclusters in (("positive", 432, 187, 186), ("healthy", 7662, 454, 444)):
        if (len(cases[key]) != count or len({f for f, flag in metadata[key]}) != nfolders
                or len({r[0] for r in cases[key]}) != nclusters):
            raise ValueError("FAR outcome counts changed")
    if sum(not flag for f, flag in metadata["healthy"]) != 4742:
        raise ValueError("FAR negative-only folder assignment changed")
    return cases, metadata


def load_cases(root, far=True):
    """Return ordered evaluation triples (group, encoded image, encoded mask).

    Internal groups are N3 components. FAR groups are linked-folder roots.
    Only explicit Healthy frames have mask None. Never pool IDs across sources.
    """
    global _METADATA
    _METADATA = None
    result = {"internal": _kvasir(root)}
    if far:
        external, metadata = _far(root)
        result.update(external)
        _METADATA = metadata
    return result


def load_metadata():
    """Return aligned FAR (folder index, any original positive) pairs in this process."""
    if _METADATA is None:
        raise RuntimeError("Call load_cases(root, far=True) first")
    return {key: list(rows) for key, rows in _METADATA.items()}
