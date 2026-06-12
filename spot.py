"""HARD spot-the-difference dataset generator (v2).

Why it's hard:
  * Naive pixel-diff is dead: each image independently gets a small affine
    (shift + sub-degree rotation), brightness/contrast/gamma jitter,
    per-channel color-balance gain, gaussian noise, slight blur, and a JPEG
    round-trip. abs(A-B) lights up everywhere.
  * Edits are SUBTLE: near-confusable recolors (small RGB delta), small
    resizes/shifts, shape swaps between visually similar kinds, in-place
    rotations, outline toggles. Remove/add are rare and small.
  * Anti-aliased 2x supersampled rendering -> no crisp 1px edges to key on.
  * Heavy clutter (45 shapes) with overlap/occlusion + gradient background.
  * Every edit is VALIDATED: the pre-nuisance renders must actually differ
    inside the GT box by a minimum pixel count, so no unsolvable diffs from
    fully-occluded shapes.

Output layout:
  out_dir/
    train/images/*.png   train/train.jsonl        (with GT boxes + edit types)
    test/images/*.png    test/test_public.jsonl   (no answers)
                         test/answer_key.jsonl    (private GT)
    manifest.json
"""
from __future__ import annotations
import argparse, hashlib, io, json, math, random
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter

SEED = 30201639153582
W, H = 720, 720
SS = 2                          # supersample factor for anti-aliasing
N_SHAPES = 45
MIN_DIFFS, MAX_DIFFS = 4, 7
MIN_DIFF_SEP = 70               # min center distance between two edited shapes
MIN_VISIBLE_PX = 90             # an edit must change >= this many pixels (1x render)
BOX_PAD = 10

COLORS = [(210,70,70),(196,84,84),(70,130,200),(86,140,196),(80,170,95),
          (96,162,104),(225,180,60),(214,170,84),(150,95,190),(225,135,70),
          (90,185,185),(215,120,170),(120,120,120),(134,128,124),
          (190,160,110),(176,166,128)]      # palette full of near-confusables

SHAPES = ["circle","square","triangle","diamond","pentagon","ellipse"]
# reshape targets restricted to visually-similar kinds (keeps it subtle)
RESHAPE_MAP = {
    "circle":   ["ellipse","pentagon"],
    "ellipse":  ["circle"],
    "square":   ["diamond","pentagon"],
    "diamond":  ["square","triangle"],
    "triangle": ["diamond"],
    "pentagon": ["circle","square"],
}
ROTATABLE = {"square","triangle","diamond","pentagon","ellipse"}

EDIT_WEIGHTS = [           # weighted toward the subtle ones
    ("recolor", 0.24), ("resize", 0.16), ("shift", 0.16),
    ("reshape", 0.16), ("rotate", 0.12), ("outline", 0.08),
    ("remove", 0.04), ("add", 0.04),
]

# global nuisance (must NOT be reported)
SHIFT_PX      = 5
ROT_DEG       = 0.5
BRIGHT_JIT    = 0.07
CONTRAST_JIT  = 0.07
GAMMA_JIT     = 0.06
CHANNEL_JIT   = 0.04
NOISE_SIGMA   = (5.0, 8.0)
BLUR_RADIUS   = (0.0, 0.6)
JPEG_QUALITY  = (82, 92)
BG = (244, 244, 246)


def rng_for(pid: str) -> random.Random:
    h = hashlib.md5(f"{SEED}|{pid}".encode()).hexdigest()
    return random.Random(int(h[:16], 16))


def ngon_points(x, y, r, n, angle):
    return [(x + r*math.cos(angle + 2*math.pi*i/n - math.pi/2),
             y + r*math.sin(angle + 2*math.pi*i/n - math.pi/2)) for i in range(n)]


def ellipse_points(x, y, rx, ry, angle, n=48):
    ca, sa = math.cos(angle), math.sin(angle)
    pts = []
    for i in range(n):
        t = 2*math.pi*i/n
        px, py = rx*math.cos(t), ry*math.sin(t)
        pts.append((x + px*ca - py*sa, y + px*sa + py*ca))
    return pts


def draw_shape(d: ImageDraw.ImageDraw, s: dict, scale: int):
    x, y, r = s["x"]*scale, s["y"]*scale, s["r"]*scale
    c, k, a = tuple(s["col"]), s["kind"], s.get("angle", 0.0)
    outline = tuple(max(0, ch-55) for ch in c) if s.get("outline") else None
    ow = 2*scale if outline else 0
    if k == "circle":
        d.ellipse([x-r, y-r, x+r, y+r], fill=c, outline=outline, width=ow)
    elif k == "ellipse":
        d.polygon(ellipse_points(x, y, r, r*s.get("aspect", 0.65), a),
                  fill=c, outline=outline, width=ow)
    elif k == "square":
        d.polygon(ngon_points(x, y, r, 4, a + math.pi/4), fill=c, outline=outline, width=ow)
    elif k == "diamond":
        d.polygon(ngon_points(x, y, r, 4, a), fill=c, outline=outline, width=ow)
    elif k == "triangle":
        d.polygon(ngon_points(x, y, r, 3, a), fill=c, outline=outline, width=ow)
    else:  # pentagon
        d.polygon(ngon_points(x, y, r, 5, a), fill=c, outline=outline, width=ow)


def make_background(rng: random.Random, scale: int) -> Image.Image:
    """Deterministic subtle gradient + texture, identical for A and B."""
    w, h = W*scale, H*scale
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    gx, gy = rng.uniform(-1, 1), rng.uniform(-1, 1)
    grad = (gx*xx/w + gy*yy/h) * rng.uniform(4, 9)
    tex_rng = np.random.default_rng(rng.getrandbits(32))
    tex = tex_rng.normal(0, 2.0, (h//8, w//8, 1)).astype(np.float32)
    tex = np.asarray(Image.fromarray(np.clip(tex[..., 0]+128, 0, 255).astype(np.uint8))
                     .resize((w, h), Image.BILINEAR), np.float32) - 128
    base = np.array(BG, np.float32)[None, None, :]
    arr = np.clip(base + grad[..., None] + tex[..., None], 0, 255).astype(np.uint8)
    return Image.fromarray(arr)


def render(shapes, bg_rng_state, scale=SS) -> Image.Image:
    rng = random.Random(); rng.setstate(bg_rng_state)
    img = make_background(rng, scale)
    d = ImageDraw.Draw(img)
    for s in shapes:
        if s is not None:
            draw_shape(d, s, scale)
    if scale != 1:
        img = img.resize((W, H), Image.LANCZOS)
    return img


def make_scene(rng: random.Random):
    out = []
    for _ in range(N_SHAPES):
        r = rng.randint(13, 32)
        kind = rng.choice(SHAPES)
        out.append({
            "x": rng.randint(r+6, W-r-6), "y": rng.randint(r+6, H-r-6),
            "r": r, "col": list(rng.choice(COLORS)), "kind": kind,
            "angle": rng.uniform(0, 2*math.pi) if kind in ROTATABLE else 0.0,
            "aspect": rng.uniform(0.55, 0.78),
            "outline": rng.random() < 0.25,
        })
    return out


def bbox(s, pad=BOX_PAD):
    return [max(0, s["x"]-s["r"]-pad), max(0, s["y"]-s["r"]-pad),
            min(W, s["x"]+s["r"]+pad), min(H, s["y"]+s["r"]+pad)]


def union_box(b1, b2):
    return [min(b1[0], b2[0]), min(b1[1], b2[1]), max(b1[2], b2[2]), max(b1[3], b2[3])]


def subtle_recolor(col, rng):
    """Small but real RGB delta: per-channel jitter, total magnitude 30-70."""
    for _ in range(40):
        delta = [rng.randint(-30, 30) for _ in range(3)]
        if 30 <= sum(abs(v) for v in delta) <= 70:
            new = [int(np.clip(col[i]+delta[i], 25, 235)) for i in range(3)]
            if sum(abs(new[i]-col[i]) for i in range(3)) >= 28:
                return new
    return [int(np.clip(c + rng.choice([-32, 32]), 25, 235)) for c in col]


def pick_edit(rng):
    r = rng.random(); acc = 0.0
    for name, w in EDIT_WEIGHTS:
        acc += w
        if r <= acc:
            return name
    return EDIT_WEIGHTS[-1][0]


def apply_one_edit(s, etype, rng):
    """Mutates a copy of shape s; returns (new_shape_or_None, gt_box)."""
    s = dict(s); s["col"] = list(s["col"])
    if etype == "remove":
        return None, bbox(s)
    if etype == "recolor":
        s["col"] = subtle_recolor(s["col"], rng)
        return s, bbox(s)
    if etype == "resize":
        old = bbox(s)
        s["r"] = max(9, min(40, int(round(s["r"] * rng.choice([0.76, 1.3])))))
        return s, union_box(old, bbox(s))
    if etype == "shift":
        old = bbox(s)
        ang = rng.uniform(0, 2*math.pi); dist = rng.uniform(7, 14)
        s["x"] = int(np.clip(s["x"] + dist*math.cos(ang), s["r"]+6, W-s["r"]-6))
        s["y"] = int(np.clip(s["y"] + dist*math.sin(ang), s["r"]+6, H-s["r"]-6))
        return s, union_box(old, bbox(s))
    if etype == "reshape":
        s["kind"] = rng.choice(RESHAPE_MAP[s["kind"]])
        if s["kind"] in ROTATABLE and s.get("angle", 0) == 0:
            s["angle"] = rng.uniform(0, 2*math.pi)
        return s, bbox(s)
    if etype == "rotate":
        s["angle"] = s.get("angle", 0.0) + rng.choice([-1, 1]) * rng.uniform(0.5, 1.1)
        return s, bbox(s)
    if etype == "outline":
        s["outline"] = not s.get("outline", False)
        return s, bbox(s)
    raise ValueError(etype)


def edit_visible(shapes_before, shapes_after, box, bg_state):
    """Render both scenes at 1x (clean, no nuisance) and require a real diff."""
    a = np.asarray(render(shapes_before, bg_state, scale=1), np.int16)
    b = np.asarray(render(shapes_after, bg_state, scale=1), np.int16)
    x0, y0, x1, y1 = box
    region = np.abs(a[y0:y1, x0:x1] - b[y0:y1, x0:x1]).max(axis=2)
    return int((region > 18).sum()) >= MIN_VISIBLE_PX


def apply_edits(shapes, rng, k, bg_state):
    edited = [dict(s) for s in shapes]
    boxes, types, centers = [], [], []
    order = list(range(len(edited))); rng.shuffle(order)
    used = 0
    for i in order:
        if used >= k:
            break
        s = edited[i]
        if s is None:
            continue
        if any(math.dist((s["x"], s["y"]), c) < MIN_DIFF_SEP for c in centers):
            continue
        etype = pick_edit(rng)
        if etype == "rotate" and s["kind"] not in ROTATABLE:
            etype = "reshape"
        if etype == "add":
            etype = "recolor"     # 'add' handled separately below
        new_s, box = apply_one_edit(s, etype, rng)
        trial = list(edited); trial[i] = new_s
        if not edit_visible(edited, trial, box, bg_state):
            continue
        edited[i] = new_s
        boxes.append([int(v) for v in box]); types.append(etype)
        centers.append((s["x"], s["y"])); used += 1
    while used < k:               # top up with small added shapes if needed
        r = rng.randint(11, 17)
        ns = {"x": rng.randint(r+6, W-r-6), "y": rng.randint(r+6, H-r-6),
              "r": r, "col": list(rng.choice(COLORS)), "kind": rng.choice(SHAPES),
              "angle": rng.uniform(0, 2*math.pi), "aspect": rng.uniform(0.55, 0.78),
              "outline": rng.random() < 0.25}
        if any(math.dist((ns["x"], ns["y"]), c) < MIN_DIFF_SEP for c in centers):
            continue
        trial = edited + [ns]; box = bbox(ns)
        if not edit_visible(edited, trial, box, bg_state):
            continue
        edited = trial
        boxes.append([int(v) for v in box]); types.append("add")
        centers.append((ns["x"], ns["y"])); used += 1
    return edited, boxes, types


def add_nuisance(img: Image.Image, rng: random.Random) -> Image.Image:
    """Global photometric + geometric junk that must NOT be flagged."""
    # small affine: shift + sub-degree rotation
    dx, dy = rng.uniform(-SHIFT_PX, SHIFT_PX), rng.uniform(-SHIFT_PX, SHIFT_PX)
    ang = rng.uniform(-ROT_DEG, ROT_DEG)
    img = img.rotate(ang, resample=Image.BICUBIC, fillcolor=BG)
    img = img.transform(img.size, Image.AFFINE, (1, 0, dx, 0, 1, dy),
                        resample=Image.BICUBIC, fillcolor=BG)
    # photometric jitter
    img = ImageEnhance.Brightness(img).enhance(1 + rng.uniform(-BRIGHT_JIT, BRIGHT_JIT))
    img = ImageEnhance.Contrast(img).enhance(1 + rng.uniform(-CONTRAST_JIT, CONTRAST_JIT))
    arr = np.asarray(img).astype(np.float32)
    gamma = 1 + rng.uniform(-GAMMA_JIT, GAMMA_JIT)
    arr = 255.0 * np.power(arr/255.0, gamma)
    gains = np.array([1 + rng.uniform(-CHANNEL_JIT, CHANNEL_JIT) for _ in range(3)], np.float32)
    arr *= gains[None, None, :]
    # noise
    nrng = np.random.default_rng(rng.getrandbits(32))
    arr += nrng.normal(0, rng.uniform(*NOISE_SIGMA), arr.shape)
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    # slight blur
    rad = rng.uniform(*BLUR_RADIUS)
    if rad > 0.05:
        img = img.filter(ImageFilter.GaussianBlur(rad))
    # JPEG round-trip for compression artefacts
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=rng.randint(*JPEG_QUALITY))
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def generate_split(out_dir: Path, n_pairs: int, prefix: str, log_every=25):
    img_dir = out_dir / "images"; img_dir.mkdir(parents=True, exist_ok=True)
    recs = []
    for n in range(n_pairs):
        pid = f"{prefix}_{n:05d}"
        rng = rng_for(pid)
        bg_state = random.Random(rng.getrandbits(64)).getstate()
        base = make_scene(rng)
        k = rng.randint(MIN_DIFFS, MAX_DIFFS)
        edited, boxes, types = apply_edits(base, rng, k, bg_state)
        A = render(base, bg_state)
        B = render(edited, bg_state)
        A = add_nuisance(A, rng)
        B = add_nuisance(B, rng)
        A.save(img_dir / f"{pid}_A.png")
        B.save(img_dir / f"{pid}_B.png")
        recs.append({"pair_id": pid,
                     "image_a": f"images/{pid}_A.png",
                     "image_b": f"images/{pid}_B.png",
                     "n_differences": len(boxes),
                     "differences": boxes,
                     "edit_types": types})
        if (n+1) % log_every == 0:
            print(f"  [{prefix}] {n+1}/{n_pairs}")
    return recs


def write_jsonl(path: Path, rows):
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="dataset_hard_std")
    ap.add_argument("--train", type=int, default=200)
    ap.add_argument("--test", type=int, default=100)
    args = ap.parse_args()

    out = Path(args.out)
    print(f"Generating HARD spot-the-difference dataset -> {out}")

    train = generate_split(out / "train", args.train, "train")
    write_jsonl(out / "train" / "train.jsonl", train)

    test = generate_split(out / "test", args.test, "test")
    # public file: no answers; private answer key kept separate
    public = [{k: r[k] for k in ("pair_id", "image_a", "image_b")} for r in test]
    write_jsonl(out / "test" / "test_public.jsonl", public)
    write_jsonl(out / "test" / "answer_key.jsonl",
                [{"pair_id": r["pair_id"], "n_differences": r["n_differences"],
                  "differences": r["differences"], "edit_types": r["edit_types"]} for r in test])

    from collections import Counter
    et = Counter(t for r in train + test for t in r["edit_types"])
    manifest = {"seed": SEED, "image_size": [W, H], "n_shapes": N_SHAPES,
                "diffs_per_pair": [MIN_DIFFS, MAX_DIFFS],
                "train_pairs": len(train), "test_pairs": len(test),
                "edit_type_counts": dict(et),
                "nuisance": {"shift_px": SHIFT_PX, "rot_deg": ROT_DEG,
                             "brightness": BRIGHT_JIT, "contrast": CONTRAST_JIT,
                             "gamma": GAMMA_JIT, "channel_gain": CHANNEL_JIT,
                             "noise_sigma": list(NOISE_SIGMA),
                             "blur": list(BLUR_RADIUS), "jpeg_q": list(JPEG_QUALITY)},
                "note": "Boxes are [x0,y0,x1,y1] in pre-nuisance scene coords. "
                        "Global affine/photometric nuisance must not be reported."}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print("Done.", json.dumps({"train": len(train), "test": len(test),
                               "edit_types": dict(et)}, indent=2))


if __name__ == "__main__":
    main()