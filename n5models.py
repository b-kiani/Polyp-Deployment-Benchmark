"""Private N5 checkpoint readers. No data access or ML imports on import.

Use the frozen N4 and separate NN7 result rows as the trust anchors. Pass the
whole roster to discover before reading evaluation pixels. The model factories
and primary heads below come from the verified N4 notebook. Its original
research-use limitations and the individual source licences still apply.
"""
import ast
import functools
import hashlib
import importlib.metadata
import inspect
import json
import math
import os
from pathlib import Path
import re
import tempfile
import time
from urllib.request import urlopen

NNU = "nnUNet_2d"
ULTRA = "ultralight_vm_unet"
SOURCE_DIGESTS={'JCruan519/EGE-UNet/models/egeunet.py': 'c9ae22ca5c6c13a74bb9f0b72958c35708e8b0853541f42e400df6c28ebfc310', 'DengPingFan/PraNet/lib/PraNet_Res2Net.py': '4bc0d9e9f799f0e85902631143030e2fa1e9f585672d449adb4e2e0757fd4c20', 'DengPingFan/PraNet/lib/Res2Net_v1b.py': '93ba17a7087d3f56f302cd0db2d249cfdcf3ed8b1244cd4efa5bc94baeffdcaa', 'wurenkai/UltraLight-VM-UNet/models/UltraLight_VM_UNet.py': '202a834955b08efd046b053e384a21431cf19d0b9422a81ae4356f895bcd0ea0', 'jeya-maria-jose/UNeXt-pytorch/archs.py': '7486a70d6398484da496727f49f7b0d0c14aac0b49bda0cd34b4f877737831ba'}
EXPECTED_PARAMS={'unet_reference': 31037633, 'lraspp_mobilenet_v3': 3218138, 'unext': 1471921, 'egeunet': 53374, 'pranet': 32547319, 'ultralight_vm_unet': 49457}


_DATASET = dict(channel_names={"0": "R", "1": "G", "2": "B"},
                labels={"background": 0, "polyp": 1}, numTraining=700,
                file_ending=".png", overwrite_image_reader_writer="NaturalImage2DIO")


def _checked(ok, message):
    if not ok:
        raise ValueError(message)


def _key(row):
    p, seed = row["partition"], row["seed"]
    _checked(p in (1, 2, 3) and seed in (2027, 2028, 2029), "Unknown fit")
    _checked(row["status"] == "PASS" and re.fullmatch("[0-9a-f]{64}", row["checkpoint"]),
             "Invalid checkpoint result")
    if row["model"] == NNU:
        _checked((row["version"], row["epochs"], row["iterations"], row["patch"]) ==
                 ("2.9.0", 50, 8750, [256, 256]), "Unexpected nnU-Net fit")
        return (f"nn7_p{p}_s{seed}", "checkpoint_final.safetensors")
    name, arm, trial = row["model"], row["arm"], row["trial"]
    _checked(name in EXPECTED_PARAMS and row["updates"] == 8750 and
             (arm == "wide" or (name == "unet_reference" and arm == "restricted"))
             and re.fullmatch("[0-9a-f]{64}", trial), "Unexpected N4 fit")
    return (f"n4_p{p}_lane_{row['lane']}", f"{name}-{seed}-{arm}-{trial[:16]}.pt")


@functools.lru_cache(maxsize=256)
def _file_hash(path, stat_key):
    # Immutable Kaggle mounts. Include the identity and modification time so a
    # changed local fixture never inherits a check from a different file.
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _digest(path):
    s = path.stat()
    return _file_hash(path, (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns))


def _validate(row, path):
    _checked((path.parent.name, path.name) == _key(row), "Mismatched checkpoint location")
    _checked(_digest(path) == row["checkpoint"], "Checkpoint SHA-256 mismatch for " + path.name)
    if row["model"] == NNU:
        folder = path.parent
        _checked(_digest(folder/"plans.json") == row["plan"], "nnU-Net plan SHA-256 mismatch")
        plans = json.loads((folder/"plans.json").read_bytes())
        config = plans["configurations"]["2d"]
        _checked(config["batch_size"] == 4 and config["patch_size"] == row["patch"] and
                 config["architecture"]["network_class_name"] == row["architecture"],
                 "Unexpected nnU-Net architecture or plan")
        _checked(json.loads((folder/"dataset.json").read_bytes()) == _DATASET,
                 "Changed nnU-Net dataset description")


def discover(rows, root=Path("/kaggle/input")):
    """Verify the complete supplied roster before returning any checkpoint."""
    rows = list(rows)
    keys = [_key(r) for r in rows]
    _checked(rows and len(set(keys)) == len({r["checkpoint"] for r in rows}) == len(rows),
             "Empty or repeated model roster")
    found = {key: [] for key in keys}
    folders = {key[0] for key in keys}
    for dirname, _, files in os.walk(root):
        folder = Path(dirname)
        if folder.name in folders:
            for file in files:
                key = (folder.name, file)
                if key in found:
                    found[key].append(folder/file)
    missing = ["/".join(k) for k in keys if not found[k]]
    if missing:
        raise FileNotFoundError(f"Missing {len(missing)} checkpoints, first: {missing[0]}")
    verified = []
    for row, key in zip(rows, keys):
        # A retained partial run may share a filename with its complete retry.
        # Only the final digest in the frozen roster can qualify.
        for path in sorted(found[key]):
            if _digest(path) == row["checkpoint"]:
                _validate(row, path)
                verified.append((row, path))
                break
        else:
            raise ValueError("No matching SHA-256 for " + "/".join(key))
    return verified


def _build_n4(name):
    import torch
    from torch import nn
    from torch.nn import functional as F
    def block(i,o):
        return nn.Sequential(nn.Conv2d(i,o,3,padding=1,bias=False),nn.BatchNorm2d(o),nn.ReLU(inplace=True),
            nn.Conv2d(o,o,3,padding=1,bias=False),nn.BatchNorm2d(o),nn.ReLU(inplace=True))
    class ReferenceUNet(nn.Module):
        def __init__(self):
            super().__init__()
            widths=[64,128,256,512,1024]
            self.down=nn.ModuleList([block(i,o) for i,o in zip([3]+widths,widths)])
            self.up=nn.ModuleList([nn.ConvTranspose2d(2*w,w,2,2) for w in widths[-2::-1]])
            self.merge=nn.ModuleList([block(2*w,w) for w in widths[-2::-1]])
            self.head=nn.Conv2d(64,1,1)
        def forward(self,x):
            skip=[]
            for j,layer in enumerate(self.down):
                x=layer(F.max_pool2d(x,2) if j else x)
                skip.append(x)
            for layer,fuse,s in zip(self.up,self.merge,skip[-2::-1]):
                x=fuse(torch.cat((s,layer(x)),dim=1))
            return self.head(x)
    class Logits(nn.Module):
        def __init__(self,model):
            super().__init__()
            self.model=model
        def forward(self,x):
            return self.model(x)["out"]

    if name == "unet_reference":
        return ReferenceUNet()
    if name == "lraspp_mobilenet_v3":
        from torchvision.models.segmentation import lraspp_mobilenet_v3_large
        # Both the ImageNet-initialised backbone and the final head are saved.
        return Logits(lraspp_mobilenet_v3_large(weights=None, weights_backbone=None,
                                               num_classes=1, progress=False))
    return make_external(name)[0]


class BaselineUnavailable(RuntimeError):
    """A source, dependency or output contract could not be verified."""


# Do not resolve branches in a training run. An empty value disables that model.
BASELINE_COMMITS = {
    "unext": "6ad0855114a35afbf81decf5dc912cd8de70476a",
    "egeunet": "f52ba30c6bf7d0ca479c2c9d4a3cbda999f49d3a",
    "ultralight_vm_unet": "48640b9962a3732836d7224f25e448c50c4ef7d1",
    "pranet": "95f12bd4e32ec954b5069654abae7de9473fd1f5",
}
_RESEARCH_SOURCES = {
    "unext": ("jeya-maria-jose/UNeXt-pytorch", "MIT", "UNext", ("archs.py",)),
    "egeunet": ("JCruan519/EGE-UNet", "Apache-2.0", "EGEUNet", ("models/egeunet.py",)),
    "ultralight_vm_unet": ("wurenkai/UltraLight-VM-UNet", "MIT", "UltraLight_VM_UNet",
                           ("models/UltraLight_VM_UNet.py",)),
    "pranet": ("DengPingFan/PraNet", "research and education only, see README section 7",
               "PraNet", ("lib/Res2Net_v1b.py", "lib/PraNet_Res2Net.py")),
}



@functools.lru_cache(maxsize=5)
def _n2_fetch(repo, commit, path):
    """Keep only verified definitions in process memory. Never fetch weights."""
    expected = SOURCE_DIGESTS[repo + "/" + path]
    url = f"https://raw.githubusercontent.com/{repo}/{commit}/{path}"
    for attempt in range(3):
        try:
            with urlopen(url, timeout=45) as response:
                _checked(response.status == 200 and response.geturl() == url,
                         "Unexpected source response")
                raw = response.read(512 * 1024 + 1)
            break
        except OSError:
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)
    _checked(hashlib.sha256(raw).hexdigest() == expected, "Source SHA-256 mismatch for " + path)
    return raw.decode("utf-8-sig"), expected


def _n2_definitions(source, path, kind, target):
    """Retain definitions only. Use a module-local namespace for dependencies."""
    tree = ast.parse(source, filename=path)
    tree.body = [node for node in tree.body if isinstance(node, (ast.ClassDef, ast.FunctionDef))]
    found = [node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == target]
    if path.endswith("Res2Net_v1b.py"):
        if not any(isinstance(node, ast.ClassDef) and node.name == "Res2Net" for node in tree.body):
            raise BaselineUnavailable("Unexpected PraNet backbone file")
        # In the official backbone, model_zoo and local checkpoints are conditional
        # on pretrained. Remove the entire opt-in branch for this random-init arm.
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name.startswith("res2net"):
                node.body = [s for s in node.body if not (
                    isinstance(s, ast.If) and isinstance(s.test, ast.Name) and s.test.id == "pretrained")]
    else:
        if len(found) != 1:
            raise BaselineUnavailable(f"Expected exactly one {target} in {path}")
        methods = {s.name: s for s in found[0].body if isinstance(s, ast.FunctionDef)}
        if not {"__init__", "forward"} <= methods.keys():
            raise BaselineUnavailable(f"Missing constructor or forward for {target}")
        returns = [s for s in ast.walk(methods["forward"]) if isinstance(s, ast.Return)]
        if kind in {"egeunet", "ultralight_vm_unet"}:
            if not returns:
                raise BaselineUnavailable("Missing output head")
            for node in returns:
                final = node.value.elts[-1] if isinstance(node.value, ast.Tuple) else node.value
                if not (isinstance(final, ast.Call) and ast.unparse(final.func) in
                        {"torch.sigmoid", "F.sigmoid"} and len(final.args) == 1):
                    raise BaselineUnavailable(f"Unexpected final sigmoid signature for {target}")
                # Bypass only the terminal sigmoid. Internal attention gates stay intact.
                node.value = final.args[0]
        elif kind == "pranet":
            calls = [s for s in ast.walk(methods["__init__"]) if isinstance(s, ast.Call)
                     and isinstance(s.func, ast.Name) and s.func.id.startswith("res2net50")]
            if len(calls) != 1 or calls[0].args:
                raise BaselineUnavailable("Unrecognised PraNet backbone constructor")
            calls[0].keywords = [ast.keyword(arg="pretrained", value=ast.Constant(False))]
            if len(returns) != 1 or not isinstance(returns[0].value, ast.Tuple) or len(returns[0].value.elts) != 4:
                raise BaselineUnavailable("Expected four ordered PraNet logits")
            returns[0].value = returns[0].value.elts[-1]
        elif len(returns) != 1 or ast.unparse(returns[0].value) != "self.final(out)":
            raise BaselineUnavailable("Unexpected UNeXt primary output")
    # No checkpoint deserialisation or implicit network fetches in the retained body.
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            op = ast.unparse(node.func)
            if op.split(".")[-1] in {"load", "load_url", "load_state_dict_from_url", "urlopen",
                                      "exec", "eval", "__import__", "system", "popen"}:
                raise BaselineUnavailable(f"Review required for upstream call {op} in {path}")
    return ast.fix_missing_locations(tree)


def make_external(name: str):
    """Return a raw-logit PyTorch model for RGB inputs at 256 or 352 pixels."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    key = name.strip().lower().replace("-", "").replace("_", "")
    key = {"ultralightvmunet": "ultralight_vm_unet"}.get(key, key)
    if key not in _RESEARCH_SOURCES:
        raise BaselineUnavailable(f"No registered adapter for {name}")
    commit = BASELINE_COMMITS[key]
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise BaselineUnavailable(f"{key} is disabled pending a verified 40-character commit")
    repo, licence, cls, paths = _RESEARCH_SOURCES[key]
    space = {"__name__": "cbms_" + key, "torch": torch, "nn": nn, "F": F, "math": math}
    packages = ["torch"]
    options = {"num_classes": 1, "input_channels": 3}
    try:
        if key != "pranet":
            from timm.models.layers import DropPath, to_2tuple, trunc_normal_
            space.update(DropPath=DropPath, to_2tuple=to_2tuple, trunc_normal_=trunc_normal_)
            packages.append("timm")
        if key == "egeunet":
            from einops import rearrange
            space["rearrange"] = rearrange
            packages.append("einops")
            options.update(bridge=True, gt_ds=True)
        elif key == "ultralight_vm_unet":
            if not torch.cuda.is_available():
                raise BaselineUnavailable("Official fused Mamba requires CUDA")
            from mamba_ssm import Mamba
            import causal_conv1d
            import selective_scan_cuda
            space["Mamba"] = Mamba
            import numpy as np
            from einops import rearrange
            space.update(np=np,rearrange=rearrange)
            packages.extend(["mamba-ssm", "causal-conv1d"])
        elif key == "unext":
            options["deep_supervision"] = False
        elif key == "pranet":
            options = {}
        hashes = {}
        for path in paths:
            source, hashes[path] = _n2_fetch(repo, commit, path)
            tree = _n2_definitions(source, path, key, cls)
            exec(compile(tree, f"{repo}/{commit}/{path}", "exec"), space)
        constructor = space[cls]
        inspect.signature(constructor).bind(**options)
        core = constructor(**options)
        if not isinstance(core, nn.Module):
            raise BaselineUnavailable("Constructor did not return a torch.nn.Module")
        versions = {p: importlib.metadata.version(p) for p in packages}
    except BaselineUnavailable:
        raise
    except Exception as exc:
        raise BaselineUnavailable(f"{key} at {commit} unavailable: {type(exc).__name__}: {exc}") from exc

    class PrimaryHead(nn.Module):
        def __init__(self, model):
            super().__init__()
            self.model = model

        def forward(self, x):
            out = self.model(x)
            if (not torch.is_tensor(out) or out.ndim != 4 or
                    out.shape != (x.shape[0], 1, x.shape[-2], x.shape[-1])):
                raise BaselineUnavailable("Primary head must return one raw logit map at input resolution")
            return out

    record = dict(name=key, repo="https://github.com/" + repo, commit=commit, licence=licence,
                  source_sha256=hashes, constructor=cls, kwargs=options, versions=versions,
                  parameters=sum(p.numel() for p in core.parameters()), pretrained=False,
                  objective="primary raw logits only, no auxiliary loss", adapter_revision="N2.1",
                  scope="shared recipe, random initialisation, no upstream checkpoint")
    if key == "ultralight_vm_unet":
        record["kernel_status"] = "see session logs for CUDA scan checks"
    if key == "pranet":
        record["variant"] = "random-init Res2Net with fourth lateral output, research/education only"
    return PrimaryHead(core), record



def _rgb(rgb):
    import numpy as np
    _checked(isinstance(rgb, np.ndarray) and rgb.dtype == np.uint8 and rgb.shape == (256, 256, 3),
             "Expected a 256 by 256 RGB uint8 array")
    return np.ascontiguousarray(rgb) if rgb.flags.writeable else rgb.copy(order="C")


class _N4:
    uses_amp = False
    precision = "FP32"

    def __init__(self, row, path, device):
        import torch
        name = row["model"]
        if name == ULTRA and device.type != "cuda":
            raise BaselineUnavailable("UltraLight requires the official CUDA Mamba extensions")
        net = _build_n4(name)
        self.parameters = sum(p.numel() for p in net.parameters())
        _checked(self.parameters == EXPECTED_PARAMS[name], "N4 parameter count changed")
        saved = torch.load(path, map_location="cpu", weights_only=True)
        signature = saved["signature"]
        digest = hashlib.sha256(json.dumps(signature, sort_keys=True, allow_nan=False).encode()).hexdigest()
        fields = ("partition", "model", "seed", "arm", "lr", "lane", "shard", "init")
        _checked(saved["trial"] == digest == row["trial"] and saved["curve"] == row["curve"]
                 and all(signature[k] == row[k] for k in fields)
                 and signature["epochs"] == 50 and signature["batch"] == 4
                 and saved["curve"][-1][:2] == [50, 8750], "N4 checkpoint signature mismatch")
        net.load_state_dict(saved["weights"], strict=True)
        del saved
        self.network = net.to(device).eval()
        # N4 normalised uint8 RGB on the GPU. Compute all 256 possible results
        # once on the selected device so the CPU preparation step retains that
        # device's FP32 rounding, including the division by 255.
        mean = torch.tensor([.485, .456, .406], dtype=torch.float32, device=device)[:, None]
        std = torch.tensor([.229, .224, .225], dtype=torch.float32, device=device)[:, None]
        levels = torch.arange(256, device=device).float().div_(255)
        self._values = ((levels[None] - mean) / std).cpu().numpy()

    def prepare(self, rgb):
        import numpy as np
        import torch
        rgb = _rgb(rgb)
        result = np.empty((3, 256, 256), dtype=np.float32)
        for channel in range(3):
            result[channel] = self._values[channel, rgb[:, :, channel]]
        return torch.from_numpy(result)

    def close(self):
        self.network = None


class _NNUNet:
    """Single-fold official inference, with an independent crop per item.

    The finite pad marker is only a transport convention for stacking tensors.
    The network never receives it. Inference does not rely on order, attributes
    attached to a tensor, or a separate queue of crop metadata.
    """
    _pad = -1_000_000.0

    def __init__(self, row, path, device):
        import torch
        from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor

        _checked(importlib.metadata.version("nnunetv2") == row["version"] == "2.9.0",
                 "Need the verified nnU-Net 2.9.0 environment")
        self.device = device
        self._tmp = tempfile.TemporaryDirectory(prefix="n5_nnu_")
        root = Path(self._tmp.name)
        self._image = root/"case.png"
        # NN7 exported the trainer fold and its dataset/plan side by side.
        # Restore the official inference layout with read-only source links.
        for name in ("plans.json", "dataset.json"):
            (root/name).symlink_to((path.parent/name).resolve())
        (root/"fold_all").symlink_to(path.parent.resolve(), target_is_directory=True)
        previous = torch.backends.cudnn.benchmark
        try:
            self._predictor = nnUNetPredictor(use_mirroring=False, device=device, allow_tqdm=False)
        finally:
            torch.backends.cudnn.benchmark = previous
        predictor = self._predictor
        predictor.initialize_from_trained_model_folder(
            str(root), use_folds=("all",), checkpoint_name=path.name)
        # Load one fold only. The official loader initialises the network from
        # its first fold. Isolate the same direct predictor call used by NN7.
        parameters = getattr(predictor, "list_of_parameters", None)
        if parameters is not None:
            _checked(len(parameters) == 1, "More than one nnU-Net fold")
            if isinstance(parameters[0], dict):
                predictor.network.load_state_dict(parameters[0], strict=True)
            predictor.list_of_parameters = None
        predictor.network.to(device).eval()
        self.parameters = sum(p.numel() for p in predictor.network.parameters())
        _checked(self.parameters == row["parameters"] and not predictor.use_mirroring,
                 "Wrong nnU-Net parameter count or mirroring configuration")
        self._pm, self._cm = predictor.plans_manager, predictor.configuration_manager
        self._dataset = predictor.dataset_json
        _checked(self._dataset == _DATASET and list(self._cm.patch_size) == [256, 256],
                 "Unexpected predictor inputs")
        self._prep = self._cm.preprocessor_class(verbose=False)
        self._probe()

    def _png_case(self, rgb):
        from PIL import Image
        # The NN7 reference path is only executed during the synthetic check.
        Image.fromarray(_rgb(rgb)).save(self._image, compress_level=1)
        data, _, props = self._prep.run_case(
            [str(self._image)], None, self._pm, self._cm, self._dataset)
        return data, props

    def _case(self, rgb):
        import numpy as np
        # NaturalImage2DIO on a single RGB PNG transposes the lossless pixels,
        # inserts a singleton slice and reports the spacing below. Feed the
        # same arrays to nnU-Net without file I/O inside a timed measurement.
        pixels = np.vstack([_rgb(rgb).transpose(2, 0, 1)[:, None]],
                           dtype=np.float32, casting="unsafe")
        data, _, props = self._prep.run_case_npy(
            pixels, None, {"spacing": (999, 1, 1)}, self._pm, self._cm, self._dataset)
        return data, props

    def prepare(self, rgb):
        import numpy as np
        import torch
        data, props = self._case(rgb)
        shape = tuple(props["shape_after_cropping_and_before_resampling"])
        box = tuple(slice(int(a), int(b)) for a, b in props["bbox_used_for_cropping"])
        _checked(tuple(props["shape_before_cropping"]) == (1, 256, 256)
                 and data.shape == (3, *shape) and data.dtype == np.float32
                 and len(box) == 3 and tuple(s.stop - s.start for s in box) == shape
                 and np.isfinite(data).all() and not np.any(data == self._pad),
                 "Unexpected nnU-Net preprocessing or resampling")
        full = np.full((3, 1, 256, 256), self._pad, dtype=np.float32)
        full[(slice(None), *box)] = data
        return torch.from_numpy(full[:, 0])

    def network(self, x):
        import numpy as np
        import torch
        _checked(x.ndim == 4 and tuple(x.shape[1:]) == (3, 256, 256)
                 and x.dtype == torch.float32 and len(x), "Wrong nnU-Net batch")
        # Transfer the two 256-element occupancy vectors per image once. The
        # preprocessor's crop is rectangular in the transposed coordinates.
        valid = x[:, 0] != self._pad
        extents = torch.stack((valid.any(2), valid.any(1)), dim=1).cpu().numpy()
        output = []
        for item, (rows, cols) in zip(x, extents):
            ys, xs = np.flatnonzero(rows), np.flatnonzero(cols)
            _checked(len(ys) and len(xs), "Empty nnU-Net crop")
            y = slice(int(ys[0]), int(ys[-1]) + 1)
            x_slice = slice(int(xs[0]), int(xs[-1]) + 1)
            inp = item[:, None, y, x_slice].contiguous()
            z = self._predictor.predict_sliding_window_return_logits(inp)
            _checked(tuple(z.shape) == (2, *inp.shape[1:]) and z.device.type == self.device.type,
                     "Unexpected output shape or nnU-Net device fallback")
            z = z.float()
            score = z.new_full((1, 256, 256), -30.0)
            score[:, y, x_slice] = z[1] - z[0]
            output.append(score.permute(*self._pm.transpose_backward))
        return torch.stack(output)

    def _probe(self):
        """Check batch packing against the original NN7 path on synthetic RGB."""
        import numpy as np
        import torch
        rng = np.random.default_rng(301)
        samples = rng.integers(1, 256, size=(2, 256, 256, 3), dtype=np.uint8)
        samples[1, :7] = 0
        samples[1, :, -13:] = 0
        observed = set()
        def record(module, args):
            observed.add(torch.is_autocast_enabled(self.device.type))
        hook = self._predictor.network.register_forward_pre_hook(record)
        try:
            with torch.inference_mode():
                references = []
                for rgb in samples:
                    data, props = self._png_case(rgb)
                    memory, metadata = self._case(rgb)
                    fields = ("shape_before_cropping", "shape_after_cropping_and_before_resampling",
                              "bbox_used_for_cropping")
                    _checked(np.array_equal(data, memory) and all(
                        np.array_equal(props[key], metadata[key]) for key in fields),
                        "In-memory nnU-Net input differs from the NN7 PNG path")
                    inp = torch.from_numpy(np.ascontiguousarray(data))
                    z = self._predictor.predict_sliding_window_return_logits(inp).float().cpu()
                    score = torch.full(tuple(props["shape_before_cropping"]), -30.0)
                    box = tuple(slice(int(a), int(b)) for a, b in props["bbox_used_for_cropping"])
                    score[box] = z[1] - z[0]
                    references.append(score.permute(*self._pm.transpose_backward))
                batch = torch.stack([self.prepare(rgb) for rgb in samples]).to(self.device)
                result = self.network(batch).cpu()
                expected = torch.stack(references)
                _checked(result.shape == expected.shape == (2, 1, 256, 256),
                         "Wrong nnU-Net output grid")
                self.replay_max_abs_error = float((result - expected).abs().max())
                _checked(self.replay_max_abs_error <= 1e-5, "nnU-Net packing changed logits")
        finally:
            hook.remove()
        _checked(len(observed) == 1, "Unresolved nnU-Net autocast state")
        self.uses_amp = observed.pop()
        self.precision = "AMP" if self.uses_amp else "FP32"

    def close(self):
        self._predictor = self._prep = None
        self._tmp.cleanup()


def load_model(row, path, device):
    """Load the selected final checkpoint on a CPU or CUDA device in eval mode."""
    import torch
    path = Path(path)
    _validate(row, path)
    device = torch.device(device)
    _checked(device.type in ("cuda", "cpu"), "Expected a CUDA or CPU target")
    cls = _NNUNet if row["model"] == NNU else _N4
    return cls(row, path, device)
