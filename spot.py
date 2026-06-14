from __future__ import annotations
import argparse, hashlib, io, json, math, os, random
from pathlib import Path
from collections import defaultdict

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageEnhance

SEED = 91827364501
W, H = 720, 720
N_CELLS_MIN, N_CELLS_MAX = 28, 38
MIN_EDITS, MAX_EDITS = 4, 7
MIN_EDIT_SEP = 85
MIN_VISIBLE_PX = 60
BOX_PAD = 14

CELL_TYPES = ["basophil", "eosinophil", "erythroblast", "ig",
              "lymphocyte", "monocyte", "neutrophil", "platelet"]

TYPE_WEIGHTS = {
    "neutrophil": 40, "lymphocyte": 25, "monocyte": 8,
    "eosinophil": 6, "basophil": 3, "ig": 5,
    "erythroblast": 5, "platelet": 8,
}

SWAP_TARGETS = {
    "neutrophil":   ["ig", "monocyte", "eosinophil"],
    "lymphocyte":   ["erythroblast", "ig", "basophil"],
    "monocyte":     ["neutrophil", "ig"],
    "eosinophil":   ["basophil", "neutrophil"],
    "basophil":     ["eosinophil", "lymphocyte"],
    "ig":           ["neutrophil", "lymphocyte"],
    "erythroblast": ["lymphocyte", "ig"],
    "platelet":     ["erythroblast", "lymphocyte"],
}

EDIT_WEIGHTS = [
    ("type_swap",  0.22),
    ("morph_swap", 0.16),
    ("size_change", 0.14),
    ("orientation", 0.14),
    ("migration",  0.14),
    ("defocus",    0.10),
    ("removal",    0.05),
    ("addition",   0.05),
]

STAGE_DRIFT_PX = 4
STAGE_ROT_DEG = 0.35
ILLUM_JIT = 0.06
NOISE_SIGMA = (3.0, 6.0)
DEFOCUS_BLUR = (0.0, 0.5)

BG_BASE = (235, 225, 215)
RBC_COUNT = (150, 220)
CELL_DISPLAY_SCALE = (0.28, 0.42)
PLATELET_SCALE = (0.12, 0.18)


def rng_for(pid):
    h = hashlib.md5(f"{SEED}|{pid}".encode()).hexdigest()
    return random.Random(int(h[:16], 16))


def extract_wbc(img_path):
    img = Image.open(img_path).convert("RGB")
    arr = np.asarray(img).astype(np.float32)
    h, w = arr.shape[:2]
    cx, cy = w // 2, h // 2

    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
    brightness = 0.299 * r + 0.587 * g + 0.114 * b

    nucleus = (brightness < 130).astype(np.float32)
    cyto = ((brightness >= 130) & (brightness < 200) &
            (b > g * 0.8)).astype(np.float32) * 0.7

    cell_score = np.maximum(nucleus, cyto)

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    max_r = min(w, h) * 0.42
    center_weight = np.clip(1.0 - dist / max_r, 0, 1)
    cell_score *= center_weight

    mask = (cell_score > 0.3).astype(np.uint8) * 255
    mask_img = Image.fromarray(mask)
    mask_img = mask_img.filter(ImageFilter.MaxFilter(11))
    mask_img = mask_img.filter(ImageFilter.MinFilter(5))
    mask_img = mask_img.filter(ImageFilter.GaussianBlur(4))

    result = img.copy().convert("RGBA")
    result.putalpha(mask_img)
    return result


def preprocess_cell_bank(pbc_dir, bank_dir, max_per_type=600):
    bank_dir = Path(bank_dir)
    if bank_dir.exists() and any(bank_dir.iterdir()):
        counts = {}
        for ct in CELL_TYPES:
            td = bank_dir / ct
            if td.exists():
                counts[ct] = len(list(td.glob("*.png")))
        if all(counts.get(ct, 0) > 0 for ct in CELL_TYPES):
            print(f"cell bank already exists at {bank_dir}, skipping extraction")
            return

    pbc = Path(pbc_dir)
    print(f"extracting WBCs from {pbc} -> {bank_dir}")

    for ct in CELL_TYPES:
        src = pbc / ct
        if not src.exists():
            print(f"  warning: {src} not found, skipping")
            continue
        dst = bank_dir / ct
        dst.mkdir(parents=True, exist_ok=True)

        files = sorted(src.glob("*.jpg")) + sorted(src.glob("*.png"))
        files = files[:max_per_type]
        done = 0
        for f in files:
            try:
                cell = extract_wbc(f)
                cell.save(dst / f"{f.stem}.png")
                done += 1
            except Exception as e:
                pass
        print(f"  {ct}: {done}/{len(files)} extracted")

    print("cell bank ready")


def load_cell_bank(bank_dir):
    bank = defaultdict(list)
    bank_dir = Path(bank_dir)
    for ct in CELL_TYPES:
        td = bank_dir / ct
        if not td.exists():
            continue
        for f in sorted(td.glob("*.png")):
            bank[ct].append(str(f))
    total = sum(len(v) for v in bank.values())
    print(f"loaded cell bank: {total} cells across {len(bank)} types")
    return dict(bank)


def load_random_cell(bank, cell_type, rng, target_size=None):
    paths = bank[cell_type]
    path = rng.choice(paths)
    cell = Image.open(path).convert("RGBA")
    if target_size:
        cell = cell.resize((target_size, target_size), Image.LANCZOS)
    return cell


def make_smear_background(rng):
    img = Image.new("RGB", (W, H), BG_BASE)
    draw = ImageDraw.Draw(img)

    arr = np.asarray(img).astype(np.float32)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    gx, gy = rng.uniform(-1, 1), rng.uniform(-1, 1)
    grad = (gx * xx / W + gy * yy / H) * rng.uniform(3, 7)
    arr[:, :, 0] += grad
    arr[:, :, 2] -= grad * 0.4
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    draw = ImageDraw.Draw(img)

    n_rbc = rng.randint(*RBC_COUNT)
    for _ in range(n_rbc):
        rx, ry = rng.randint(5, W - 5), rng.randint(5, H - 5)
        rr = rng.randint(10, 17)
        shade = rng.randint(208, 228)
        draw.ellipse([rx - rr, ry - rr, rx + rr, ry + rr],
                     fill=(shade, shade - 12, shade - 8))
        pr = int(rr * rng.uniform(0.3, 0.5))
        draw.ellipse([rx - pr, ry - pr, rx + pr, ry + pr],
                     fill=(min(255, shade + 14), min(255, shade + 5),
                           min(255, shade + 7)))

    img = img.filter(ImageFilter.GaussianBlur(rng.uniform(0.6, 1.0)))
    return img


def weighted_type_pick(rng):
    types = list(TYPE_WEIGHTS.keys())
    weights = [TYPE_WEIGHTS[t] for t in types]
    total = sum(weights)
    r = rng.random() * total
    acc = 0
    for t, w in zip(types, weights):
        acc += w
        if r <= acc:
            return t
    return types[-1]


def place_cell(img_rgba, cell_rgba, cx, cy):
    w, h = cell_rgba.size
    x, y = cx - w // 2, cy - h // 2
    if x < 0 or y < 0 or x + w > W or y + h > H:
        x = max(0, min(W - w, x))
        y = max(0, min(H - h, y))
    img_rgba.paste(cell_rgba, (x, y), cell_rgba)


def compose_scene(bank, rng, bg_state):
    bg_rng = random.Random()
    bg_rng.setstate(bg_state)
    bg = make_smear_background(bg_rng).convert("RGBA")

    n_cells = rng.randint(N_CELLS_MIN, N_CELLS_MAX)
    cells = []
    positions = []

    for _ in range(n_cells):
        ct = weighted_type_pick(rng)
        if ct not in bank or not bank[ct]:
            continue

        is_platelet = (ct == "platelet")
        smin, smax = PLATELET_SCALE if is_platelet else CELL_DISPLAY_SCALE
        scale = rng.uniform(smin, smax)
        size = int(360 * scale)

        cell = load_random_cell(bank, ct, rng, target_size=size)
        angle = rng.uniform(0, 360)
        cell = cell.rotate(angle, resample=Image.BICUBIC, expand=False)

        min_sep = 35 if is_platelet else 65
        placed = False
        margin = size // 2 + 10
        for _ in range(60):
            cx = rng.randint(margin, W - margin)
            cy = rng.randint(margin, H - margin)
            if all(math.dist((cx, cy), (px, py)) >= min_sep
                   for px, py, _, _ in positions):
                placed = True
                break

        if not placed:
            continue

        positions.append((cx, cy, ct, size))
        cells.append({
            "cx": cx, "cy": cy, "type": ct, "size": size,
            "angle": angle, "cell_img": cell,
            "src_path": rng.choice(bank[ct]),
        })

    return bg, cells


def render_scene(bg, cells):
    img = bg.copy()
    for c in cells:
        if c is not None:
            place_cell(img, c["cell_img"], c["cx"], c["cy"])
    return img.convert("RGB")


def bbox(c, pad=BOX_PAD):
    r = c["size"] // 2 + pad
    return [max(0, c["cx"] - r), max(0, c["cy"] - r),
            min(W, c["cx"] + r), min(H, c["cy"] + r)]


def union_box(b1, b2):
    return [min(b1[0], b2[0]), min(b1[1], b2[1]),
            max(b1[2], b2[2]), max(b1[3], b2[3])]


def pick_edit(rng):
    r = rng.random()
    acc = 0.0
    for name, w in EDIT_WEIGHTS:
        acc += w
        if r <= acc:
            return name
    return EDIT_WEIGHTS[-1][0]


def apply_one_edit(cell, etype, rng, bank):
    c = dict(cell)
    c["cell_img"] = cell["cell_img"].copy()

    if etype == "removal":
        return None, bbox(c)

    if etype == "type_swap":
        targets = SWAP_TARGETS.get(c["type"], [])
        targets = [t for t in targets if t in bank and bank[t]]
        if not targets:
            return c, bbox(c)
        new_type = rng.choice(targets)
        new_cell = load_random_cell(bank, new_type, rng, target_size=c["size"])
        new_cell = new_cell.rotate(c["angle"], resample=Image.BICUBIC, expand=False)
        c["cell_img"] = new_cell
        c["type"] = new_type
        return c, bbox(c)

    if etype == "morph_swap":
        if c["type"] in bank and len(bank[c["type"]]) > 1:
            new_cell = load_random_cell(bank, c["type"], rng, target_size=c["size"])
            new_cell = new_cell.rotate(c["angle"], resample=Image.BICUBIC, expand=False)
            c["cell_img"] = new_cell
        return c, bbox(c)

    if etype == "size_change":
        old_box = bbox(c)
        factor = rng.choice([0.7, 0.75, 1.3, 1.35])
        new_size = max(30, min(200, int(c["size"] * factor)))
        c["cell_img"] = c["cell_img"].resize((new_size, new_size), Image.LANCZOS)
        c["size"] = new_size
        return c, union_box(old_box, bbox(c))

    if etype == "orientation":
        delta = rng.choice([-1, 1]) * rng.uniform(45, 135)
        c["cell_img"] = c["cell_img"].rotate(delta, resample=Image.BICUBIC, expand=False)
        c["angle"] += delta
        return c, bbox(c)

    if etype == "migration":
        old_box = bbox(c)
        ang = rng.uniform(0, 2 * math.pi)
        dist = rng.uniform(12, 22)
        c["cx"] = int(np.clip(c["cx"] + dist * math.cos(ang),
                               c["size"] // 2 + 10, W - c["size"] // 2 - 10))
        c["cy"] = int(np.clip(c["cy"] + dist * math.sin(ang),
                               c["size"] // 2 + 10, H - c["size"] // 2 - 10))
        return c, union_box(old_box, bbox(c))

    if etype == "defocus":
        blur_r = rng.uniform(2.5, 4.5)
        c["cell_img"] = c["cell_img"].filter(ImageFilter.GaussianBlur(blur_r))
        return c, bbox(c)

    return c, bbox(c)


def edit_visible(cells_before, cells_after, box, bg):
    a = render_scene(bg, cells_before)
    b = render_scene(bg, cells_after)
    arr_a = np.asarray(a, np.int16)
    arr_b = np.asarray(b, np.int16)
    x0, y0, x1, y1 = box
    region = np.abs(arr_a[y0:y1, x0:x1] - arr_b[y0:y1, x0:x1]).max(axis=2)
    return int((region > 12).sum()) >= MIN_VISIBLE_PX


def apply_edits(cells, rng, k, bg, bank):
    edited = [dict(c) for c in cells]
    for i in range(len(edited)):
        edited[i]["cell_img"] = cells[i]["cell_img"].copy()
    boxes, types, centers = [], [], []
    order = list(range(len(edited)))
    rng.shuffle(order)
    used = 0

    for i in order:
        if used >= k:
            break
        c = edited[i]
        if c is None:
            continue
        if c["type"] == "platelet":
            continue
        if any(math.dist((c["cx"], c["cy"]), ct) < MIN_EDIT_SEP for ct in centers):
            continue

        etype = pick_edit(rng)
        if etype == "addition":
            etype = "type_swap"

        new_c, box = apply_one_edit(c, etype, rng, bank)
        trial = list(edited)
        trial[i] = new_c
        if not edit_visible(edited, trial, box, bg):
            continue

        edited[i] = new_c
        boxes.append([int(v) for v in box])
        types.append(etype)
        centers.append((c["cx"], c["cy"]))
        used += 1

    while used < k:
        avail = [t for t in CELL_TYPES if t != "platelet" and t in bank and bank[t]]
        if not avail:
            break
        ct = rng.choice(avail)
        size = int(360 * rng.uniform(*CELL_DISPLAY_SCALE))
        margin = size // 2 + 15

        placed = False
        for _ in range(40):
            cx = rng.randint(margin, W - margin)
            cy = rng.randint(margin, H - margin)
            if all(math.dist((cx, cy), ct2) >= MIN_EDIT_SEP for ct2 in centers):
                placed = True
                break
        if not placed:
            continue

        new_cell = load_random_cell(bank, ct, rng, target_size=size)
        new_cell = new_cell.rotate(rng.uniform(0, 360), resample=Image.BICUBIC, expand=False)
        nc = {"cx": cx, "cy": cy, "type": ct, "size": size,
              "angle": 0, "cell_img": new_cell, "src_path": ""}
        box = bbox(nc)
        trial = edited + [nc]
        if not edit_visible(edited, trial, box, bg):
            continue

        edited = trial
        boxes.append([int(v) for v in box])
        types.append("addition")
        centers.append((cx, cy))
        used += 1

    return edited, boxes, types


def add_microscopy_artifacts(img, rng):
    dx = rng.uniform(-STAGE_DRIFT_PX, STAGE_DRIFT_PX)
    dy = rng.uniform(-STAGE_DRIFT_PX, STAGE_DRIFT_PX)
    ang = rng.uniform(-STAGE_ROT_DEG, STAGE_ROT_DEG)
    img = img.rotate(ang, resample=Image.BICUBIC, fillcolor=BG_BASE)
    img = img.transform(img.size, Image.AFFINE, (1, 0, dx, 0, 1, dy),
                        resample=Image.BICUBIC, fillcolor=BG_BASE)

    img = ImageEnhance.Brightness(img).enhance(1 + rng.uniform(-ILLUM_JIT, ILLUM_JIT))
    img = ImageEnhance.Contrast(img).enhance(1 + rng.uniform(-ILLUM_JIT * 0.8, ILLUM_JIT * 0.8))

    arr = np.asarray(img).astype(np.float32)
    nrng = np.random.default_rng(rng.getrandbits(32))
    sigma = rng.uniform(*NOISE_SIGMA)
    arr += nrng.normal(0, sigma, arr.shape)

    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    blur = rng.uniform(*DEFOCUS_BLUR)
    if blur > 0.05:
        img = img.filter(ImageFilter.GaussianBlur(blur))

    return img


def generate_split(bank, out_dir, n_pairs, prefix, log_every=25):
    img_dir = out_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    recs = []

    for n in range(n_pairs):
        pid = f"{prefix}_{n:05d}"
        rng = rng_for(pid)
        bg_state = random.Random(rng.getrandbits(64)).getstate()

        bg, cells = compose_scene(bank, rng, bg_state)
        k = rng.randint(MIN_EDITS, MAX_EDITS)
        edited, boxes, types = apply_edits(cells, rng, k, bg, bank)

        img_a = render_scene(bg, cells)
        img_b = render_scene(bg, edited)

        img_a = add_microscopy_artifacts(img_a, rng)
        img_b = add_microscopy_artifacts(img_b, rng)

        img_a.save(img_dir / f"{pid}_A.png")
        img_b.save(img_dir / f"{pid}_B.png")

        recs.append({
            "pair_id": pid,
            "image_a": f"images/{pid}_A.png",
            "image_b": f"images/{pid}_B.png",
            "n_differences": len(boxes),
            "differences": boxes,
            "edit_types": types,
        })

        if (n + 1) % log_every == 0:
            print(f"  [{prefix}] {n + 1}/{n_pairs}")

    return recs


def write_jsonl(path, rows):
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pbc", required=True, help="path to PBC_dataset_normal_DIB")
    ap.add_argument("--out", default="dataset_blood")
    ap.add_argument("--train", type=int, default=1000)
    ap.add_argument("--test", type=int, default=150)
    ap.add_argument("--max-cells-per-type", type=int, default=500)
    args = ap.parse_args()

    out = Path(args.out)
    bank_dir = out / "cell_bank"

    print(f"=== Blood Smear Cell Change Detection Dataset ===")
    print(f"PBC source  : {args.pbc}")
    print(f"Output      : {out}")
    print(f"Train/Test  : {args.train}/{args.test}")

    preprocess_cell_bank(args.pbc, bank_dir, max_per_type=args.max_cells_per_type)
    bank = load_cell_bank(bank_dir)

    missing = [ct for ct in CELL_TYPES if ct not in bank or not bank[ct]]
    if missing:
        print(f"warning: missing cell types: {missing}")
    if len(bank) < 4:
        raise ValueError("need at least 4 cell types in the bank")

    print(f"\ngenerating train split ({args.train} pairs)...")
    train = generate_split(bank, out / "train", args.train, "train")
    write_jsonl(out / "train" / "train.jsonl", train)

    print(f"\ngenerating test split ({args.test} pairs)...")
    test = generate_split(bank, out / "test", args.test, "test")

    public = [{k: r[k] for k in ("pair_id", "image_a", "image_b")} for r in test]
    write_jsonl(out / "test" / "test_public.jsonl", public)
    write_jsonl(out / "test" / "answer_key.jsonl",
                [{"pair_id": r["pair_id"], "n_differences": r["n_differences"],
                  "differences": r["differences"], "edit_types": r["edit_types"]}
                 for r in test])

    from collections import Counter
    et = Counter(t for r in train + test for t in r["edit_types"])
    manifest = {
        "seed": SEED,
        "image_size": [W, H],
        "source_dataset": "PBC_dataset_normal_DIB (Mendeley, CC BY-NC-ND 4.0)",
        "cell_types": CELL_TYPES,
        "edits_per_pair": [MIN_EDITS, MAX_EDITS],
        "train_pairs": len(train),
        "test_pairs": len(test),
        "edit_type_counts": dict(et),
        "edit_types_defined": {
            "type_swap": "cell replaced with a different cell type",
            "morph_swap": "cell replaced with a different crop of the same type",
            "size_change": "cell resized (growth or shrinkage)",
            "orientation": "cell rotated",
            "migration": "cell shifted position",
            "defocus": "cell blurred (focal plane change)",
            "removal": "cell removed (apoptosis)",
            "addition": "new cell added (division/infiltration)",
        },
        "nuisance": {
            "stage_drift_px": STAGE_DRIFT_PX,
            "stage_rot_deg": STAGE_ROT_DEG,
            "illumination_jitter": ILLUM_JIT,
            "noise_sigma": list(NOISE_SIGMA),
            "defocus_blur": list(DEFOCUS_BLUR),
        },
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))

    print(f"\ndone: {len(train)} train, {len(test)} test")
    print(f"edit types: {json.dumps(dict(et), indent=2)}")


if __name__ == "__main__":
    main()
