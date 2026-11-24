"""Tiny synthetic CrisisMMD-shaped dataset for smoke tests (no real data involved).

Layout written under ``root``:
  CrisisMMD_v2.0/crisismmd_datasplit_agreed_label/task_{informative,humanitarian}_text_img_agreed_lab_{split}.tsv
  CrisisMMD_v2.0/data_image/<event>/<date>/<image_id>.jpg   (32x32 class-tinted JPEGs)
  exclusions.txt                                             (teaching-team style exclusion list)

Deliberate edge cases: 18/19-digit tweet IDs, IDs with leading zeros, one tweet with two images,
a corrupt JPEG, a missing image, listed exclusions, a double quote in a tweet, a dev/test-only token.
"""
from __future__ import annotations

import random
from pathlib import Path

import numpy as np
from PIL import Image

HUM = ["affected_individuals", "infrastructure_and_utility_damage", "rescue_volunteering_or_donation_effort",
       "other_relevant_information", "not_humanitarian"]
WORDS = {
    "affected_individuals": ["injured", "dead", "victims", "missing", "family"],
    "infrastructure_and_utility_damage": ["bridge", "collapsed", "power", "roads", "destroyed"],
    "rescue_volunteering_or_donation_effort": ["donate", "volunteers", "rescue", "relief", "help"],
    "other_relevant_information": ["update", "storm", "warning", "forecast", "shelter"],
    "not_humanitarian": ["selfie", "lunch", "music", "game", "sunset"],
}
COMMON = ["the", "a", "in", "is", "now", "today", "people", "city"]
TINT = {"affected_individuals": (200, 40, 40), "infrastructure_and_utility_damage": (90, 90, 90),
        "rescue_volunteering_or_donation_effort": (40, 160, 60),
        "other_relevant_information": (40, 80, 200), "not_humanitarian": (230, 200, 60)}
# Per 10 rows: imbalanced but every class present.
PATTERN = ["not_humanitarian", "not_humanitarian", "not_humanitarian", "other_relevant_information",
           "other_relevant_information", "rescue_volunteering_or_donation_effort",
           "rescue_volunteering_or_donation_effort", "infrastructure_and_utility_damage",
           "infrastructure_and_utility_damage", "affected_individuals"]
SIZES_A = {"train": 60, "dev": 20, "test": 20}
SIZES_B = {"train": 50, "dev": 20, "test": 20}
COLS = ["event_name", "tweet_id", "image_id", "tweet_text", "image", "label", "label_text", "label_image",
        "label_text_image"]


def _tweet_id(gi: int) -> str:
    if gi % 7 == 0:
        return f"000{913000000000000 + gi * 7919:015d}"          # leading zeros (18 chars)
    if gi % 5 == 0:
        return f"{1000000000000000000 + gi * 104729:019d}"      # 19 digits (> float precision)
    return f"{917791044158185473 + gi * 15485863:018d}"


def make_synthetic(root: Path, seed: int = 0) -> dict:
    rng = random.Random(seed)
    nrng = np.random.default_rng(seed)
    base = Path(root) / "CrisisMMD_v2.0"
    split_dir = base / "crisismmd_datasplit_agreed_label"
    split_dir.mkdir(parents=True, exist_ok=True)
    info = {"rows": {}, "tweet_ids": set(), "image_ids": set(), "excluded": {}}
    gi = 0
    for split, n in SIZES_A.items():
        rows = []
        prev_tid = None
        for i in range(n):
            hum = PATTERN[(i + (3 if split != "train" else 0)) % len(PATTERN)]
            inf = "not_informative" if hum == "not_humanitarian" else "informative"
            # one tweet with two images: rows 10 and 11 of train share a tweet_id
            if split == "train" and i == 11:
                tid, suffix = prev_tid, 1
            else:
                tid, suffix = _tweet_id(gi), 0
            prev_tid = tid
            iid = f"{tid}_{suffix}"
            event = rng.choice(["hurricane_harvey", "california_wildfires", "mexico_earthquake"])
            # Cross-modal noise so unimodal models disagree: ~30% of texts / images carry another
            # class's signal (independently), giving fusion-helps / fusion-fails cases.
            text_cls = rng.choice(HUM) if rng.random() < 0.3 else hum
            img_cls = rng.choice(HUM) if rng.random() < 0.3 else hum
            words = rng.sample(WORDS[text_cls], 3) + rng.sample(COMMON, 2)
            rng.shuffle(words)
            text = f"RT @user{gi}: " + " ".join(words) + f" #{event.split('_')[0]} https://t.co/x{gi} {gi % 97} &amp;"
            if i == 2:
                text += ' "quoted"'
            if split != "train" and i == 1:
                text += " devonlytoken"
            rel = f"data_image/{event}/10_10_2017/{iid}.jpg"
            rows.append({"event_name": event, "tweet_id": tid, "image_id": iid, "tweet_text": text, "image": rel,
                         "inf": inf, "hum": hum})
            info["tweet_ids"].add(tid)
            info["image_ids"].add(iid)
            # image file
            img_path = base.joinpath(*rel.split("/"))
            img_path.parent.mkdir(parents=True, exist_ok=True)
            if split == "train" and i == 3:
                img_path.write_bytes(b"this is not a jpeg")
                info["excluded"][iid] = "invalid_image"
            elif split == "train" and i == 5:
                info["excluded"][iid] = "missing_image"
            else:
                arr = np.clip(np.array(TINT[img_cls])[None, None, :] + nrng.normal(0, 25, (32, 32, 3)), 0, 255)
                Image.fromarray(arr.astype(np.uint8)).save(img_path, quality=90)
            if (split == "train" and i == 7) or (split == "dev" and i == 4):
                info["excluded"][iid] = "exclusion_file"
            gi += 1
        info["rows"][split] = rows
        for stem, key, sizes in (("informative", "inf", SIZES_A), ("humanitarian", "hum", SIZES_B)):
            lines = ["\t".join(COLS)]
            for r in rows[: sizes[split]]:
                lab = r[key]
                lines.append("\t".join([r["event_name"], r["tweet_id"], r["image_id"], r["tweet_text"], r["image"],
                                        lab, lab, lab, "Positive"]))
            (split_dir / f"task_{stem}_text_img_agreed_lab_{split}.tsv").write_text("\n".join(lines) + "\n",
                                                                                   encoding="utf-8")
    excl = [k for k, v in info["excluded"].items() if v == "exclusion_file"]
    (Path(root) / "exclusions.txt").write_text("# teaching-team exclusions\n" + "\n".join(excl) + "\n",
                                               encoding="utf-8")
    info["data_root"] = base
    info["exclusion_file"] = Path(root) / "exclusions.txt"
    return info


def permute_test_labels(src_root: Path, dst_root: Path, seed: int = 123) -> None:
    """Copy the TSVs (not images) with test labels shuffled — used for the no-leakage check."""
    import shutil
    src = Path(src_root) / "CrisisMMD_v2.0" / "crisismmd_datasplit_agreed_label"
    dst = Path(dst_root) / "CrisisMMD_v2.0" / "crisismmd_datasplit_agreed_label"
    dst.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    for f in src.glob("*.tsv"):
        if "_test" not in f.name:
            shutil.copy2(f, dst / f.name)
            continue
        lines = f.read_text(encoding="utf-8").rstrip("\n").split("\n")
        header, body = lines[0], [l.split("\t") for l in lines[1:]]
        li = header.split("\t").index("label")
        labels = [r[li] for r in body]
        rng.shuffle(labels)
        for r, lab in zip(body, labels):
            r[li] = lab
        (dst / f.name).write_text("\n".join([header] + ["\t".join(r) for r in body]) + "\n", encoding="utf-8")
