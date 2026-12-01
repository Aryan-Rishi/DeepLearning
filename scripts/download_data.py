"""Download CrisisMMD v2.0 (official agreed-label splits + images) into data/CrisisMMD_v2.0.

    python scripts/download_data.py                       # -> data/CrisisMMD_v2.0
    python scripts/download_data.py --dest /some/dir      # any location (then --set paths.data_root=...)

The official host (crisisnlp.qcri.org) stopped resolving in late 2026, so each artefact has fallbacks,
tried in order:

  splits  1. official crisismmd_datasplit_agreed_label.zip
          2. Internet Archive (Wayback Machine) snapshot of that exact file, 2025-07-15
          -> verified against SPLITS_SHA256 (the official zip's hash); only task_*.tsv are extracted
  images  1. official CrisisMMD_v2.0.tar.gz (~1.9 GB)
          2. Wayback snapshot of that exact tarball, 2024-12-18 (size checked)
          3. Hugging Face mirror published by the dataset authors: QCRI/CrisisMMD, data_image/
          -> only data_image/** is extracted; afterwards every image referenced by the TSVs must exist,
             and any that do not are fetched one by one from the Hugging Face mirror.

Result:
  <dest>/crisismmd_datasplit_agreed_label/task_{informative,humanitarian}_text_img_agreed_lab_{train,dev,test}.tsv
  <dest>/data_image/<event>/<date>/<image_id>.jpg
  <dest>/download_manifest.json   (sources used, hashes, counts)

Licence: CrisisMMD is CC BY-NC-SA 4.0 (non-commercial; see CITATIONS_AND_LICENSES.md).
Standard library only, except the optional Hugging Face fallback (pip install huggingface_hub).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import sys
import tarfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SPLITS_DIR = "crisismmd_datasplit_agreed_label"
SPLITS_SHA256 = "32f2203bbf0545057be2c6d5c95636cfb5032aef58d0f57e04c5dfac246843ff"
SPLITS_URLS = [
    "https://crisisnlp.qcri.org/data/crisismmd/crisismmd_datasplit_agreed_label.zip",
    "https://web.archive.org/web/20250715040913id_/https://crisisnlp.qcri.org/data/crisismmd/"
    "crisismmd_datasplit_agreed_label.zip",
]
TAR_SIZE = 1_902_053_684
# SHA-256 of the archived official tarball as served on 2026-12-01 (a mismatch is logged, not fatal).
TAR_SHA256 = "351b9be6123a5d5074407d792bfdddc1f470d4909f65ddd429b584d24607d43f"
TAR_URLS = [
    "https://crisisnlp.qcri.org/data/crisismmd/CrisisMMD_v2.0.tar.gz",
    "https://web.archive.org/web/20241218122122id_/https://crisisnlp.qcri.org/data/crisismmd/CrisisMMD_v2.0.tar.gz",
]
HF_REPO = "QCRI/CrisisMMD"
EXPECTED_ROWS = {("informative", "train"): 9601, ("informative", "dev"): 1573, ("informative", "test"): 1534,
                 ("humanitarian", "train"): 6126, ("humanitarian", "dev"): 998, ("humanitarian", "test"): 955}
UA = {"User-Agent": "crisismmd-coursework-downloader/1.0"}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def fetch(url: str, dest: Path, expected_size: int | None = None, attempts: int = 6) -> Path:
    """Stream ``url`` to ``dest`` with resume (HTTP Range) and retries."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    for attempt in range(1, attempts + 1):
        have = part.stat().st_size if part.exists() else 0
        req = urllib.request.Request(url, headers={**UA, **({"Range": f"bytes={have}-"} if have else {})})
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                if have and r.status != 206:  # server ignored Range: start over
                    have = 0
                    part.unlink(missing_ok=True)
                total = (have + int(r.headers.get("Content-Length", 0))) or expected_size
                t0, last, done = time.time(), time.time(), have
                with open(part, "ab" if have else "wb") as f:
                    while chunk := r.read(1 << 20):
                        f.write(chunk)
                        done += len(chunk)
                        if time.time() - last > 30:
                            rate = (done - have) / max(time.time() - t0, 1e-6) / 1e6
                            log(f"  {done / 1e6:,.0f}/{(total or 0) / 1e6:,.0f} MB ({rate:.1f} MB/s)")
                            last = time.time()
            size = part.stat().st_size
            if expected_size and size != expected_size:
                raise IOError(f"size {size} != expected {expected_size}")
            part.replace(dest)
            return dest
        except (urllib.error.URLError, OSError, IOError) as e:
            log(f"  attempt {attempt}/{attempts} failed for {url}: {e}")
            if isinstance(e, urllib.error.HTTPError) and e.code in (403, 404, 410):
                break
            if any(s in str(e) for s in ("Name or service not known", "nodename nor servname", "No address associated")):
                break  # DNS failure: the host is gone, do not retry
            time.sleep(min(60, 5 * attempt))
    raise IOError(f"could not download {url}")


def fetch_parallel(url: str, dest: Path, size: int, parts: int = 32, workers: int = 12, attempts: int = 30) -> Path:
    """Download ``size`` bytes as ``parts`` concurrent HTTP Range requests, each resumable, then join.

    The Internet Archive throttles each connection (~0.2-1 MB/s) and refuses connections when too many
    are open at once, so ``workers`` (12) ranges run concurrently out of ``parts`` (32); a refused or
    dropped range waits and resumes from the bytes it already has.
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    chunk = -(-size // parts)
    spans = [(i * chunk, min(size, (i + 1) * chunk) - 1) for i in range(parts) if i * chunk < size]
    paths = [dest.with_name(f"{dest.name}.part{i:03d}") for i in range(len(spans))]
    got = [0] * len(spans)

    def get(i: int) -> None:
        start, end = spans[i]
        need = end - start + 1
        for attempt in range(1, attempts + 1):
            have = paths[i].stat().st_size if paths[i].exists() else 0
            got[i] = have
            if have >= need:
                return
            req = urllib.request.Request(url, headers={**UA, "Range": f"bytes={start + have}-{end}"})
            try:
                with urllib.request.urlopen(req, timeout=60) as r:
                    if r.status != 206:
                        raise IOError(f"server ignored Range (HTTP {r.status})")
                    with open(paths[i], "ab") as f:
                        while block := r.read(1 << 18):
                            f.write(block)
                            got[i] += len(block)
            except (urllib.error.URLError, OSError) as e:
                if attempt % 5 == 1:
                    log(f"  part {i} attempt {attempt}/{attempts}: {e} (retrying)")
                time.sleep(min(60, 5 * attempt))
        if not paths[i].exists() or paths[i].stat().st_size != need:
            raise IOError(f"part {i} incomplete")

    t0 = time.time()
    with ThreadPoolExecutor(min(workers, len(spans))) as ex:
        futs = [ex.submit(get, i) for i in range(len(spans))]
        while not all(f.done() for f in futs):
            time.sleep(1)
            if int(time.time() - t0) % 30 == 0:
                done = sum(got)
                log(f"  {done / 1e6:,.0f}/{size / 1e6:,.0f} MB ({done / 1e6 / max(time.time() - t0, 1e-6):.1f} MB/s, "
                    f"{min(workers, len(spans))} parallel ranges)")
                time.sleep(1)
        for f in futs:
            f.result()
    with open(dest, "wb") as out:
        for pth in paths:
            with open(pth, "rb") as src:
                shutil.copyfileobj(src, out, 1 << 22)
            pth.unlink()
    if dest.stat().st_size != size:
        raise IOError(f"joined size {dest.stat().st_size} != {size}")
    return dest


def supports_ranges(url: str) -> bool:
    try:
        req = urllib.request.Request(url, headers={**UA, "Range": "bytes=0-0"})
        with urllib.request.urlopen(req, timeout=60) as r:
            return r.status == 206
    except (urllib.error.URLError, OSError):
        return False


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


# ----------------------------------------------------------------------------- splits
def get_splits(dest: Path, tmp: Path) -> dict:
    out = dest / SPLITS_DIR
    if all((out / f"task_{s}_text_img_agreed_lab_{p}.tsv").exists() for s, p in EXPECTED_ROWS):
        log("Splits already present")
        return {"splits_source": "existing"}
    for url in SPLITS_URLS:
        log(f"Splits: trying {url}")
        try:
            z = fetch(url, tmp / "agreed.zip", attempts=3)
        except IOError:
            continue
        digest = sha256(z)
        if digest != SPLITS_SHA256:
            log(f"  SHA-256 mismatch ({digest}); trying next source")
            continue
        out.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(z) as zf:
            for name in zf.namelist():
                base = name.rsplit("/", 1)[-1]
                if base.startswith("task_") and base.endswith(".tsv") and "__MACOSX" not in name:
                    (out / base).write_bytes(zf.read(name))
        return {"splits_source": url, "splits_sha256": digest}
    raise SystemExit("Could not obtain the agreed-label splits from any source")


def referenced_images(dest: Path) -> set[str]:
    rels = set()
    for (stem, split), n in EXPECTED_ROWS.items():
        p = dest / SPLITS_DIR / f"task_{stem}_text_img_agreed_lab_{split}.tsv"
        with open(p, encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE))
        if len(rows) != n:
            log(f"WARNING {p.name}: {len(rows)} rows, brief expects {n}")
        rels |= {r["image"] for r in rows}
    return rels


# ----------------------------------------------------------------------------- images
def extract_images(tar_path: Path, dest: Path) -> int:
    n = 0
    with tarfile.open(tar_path, "r:gz") as tf:
        for m in tf:
            name = m.name.replace("\\", "/")
            if not m.isfile() or "data_image/" not in name:
                continue
            rel = name[name.index("data_image/"):]
            if ".." in rel.split("/"):
                continue
            target = dest / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            with tf.extractfile(m) as src, open(target, "wb") as dst:
                shutil.copyfileobj(src, dst)
            n += 1
    return n


def images_from_tarball(dest: Path, tmp: Path) -> str | None:
    for url in TAR_URLS:
        log(f"Images: trying {url}")
        try:
            if supports_ranges(url):
                tar = fetch_parallel(url, tmp / "CrisisMMD_v2.0.tar.gz", TAR_SIZE)
            else:
                tar = fetch(url, tmp / "CrisisMMD_v2.0.tar.gz", expected_size=TAR_SIZE)
        except IOError as e:
            log(f"  failed: {e}")
            continue
        digest = sha256(tar)
        log(f"  downloaded; sha256 {digest}{'' if digest == TAR_SHA256 else ' (differs from the 2026-12-01 hash!)'}; "
            "extracting data_image/ ...")
        n = extract_images(tar, dest)
        log(f"  extracted {n:,} images")
        tar.unlink(missing_ok=True)
        return url
    return None


def images_from_hf(dest: Path, rels: list[str] | None = None) -> str:
    try:
        from huggingface_hub import hf_hub_download, snapshot_download
    except ImportError as e:
        raise SystemExit("pip install huggingface_hub for the Hugging Face fallback") from e
    if rels is None:
        log(f"Images: downloading data_image/ from Hugging Face {HF_REPO}")
        snapshot_download(repo_id=HF_REPO, repo_type="dataset", allow_patterns=["data_image/*"],
                          local_dir=str(dest), max_workers=16)
    else:
        log(f"Images: fetching {len(rels)} missing images from Hugging Face {HF_REPO}")
        for rel in rels:
            hf_hub_download(repo_id=HF_REPO, repo_type="dataset", filename=rel, local_dir=str(dest))
    return f"https://huggingface.co/datasets/{HF_REPO}"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dest", default=str(ROOT / "data" / "CrisisMMD_v2.0"))
    ap.add_argument("--tmp", default=None, help="scratch dir for the archives (default: <dest>/../_downloads)")
    ap.add_argument("--images-from", choices=["auto", "tarball", "hf"], default="auto")
    ap.add_argument("--splits-only", action="store_true", help="fetch and verify the TSVs, skip the images")
    a = ap.parse_args(argv)
    dest = Path(a.dest).resolve()
    tmp = Path(a.tmp).resolve() if a.tmp else dest.parent / "_downloads"
    dest.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    info = get_splits(dest, tmp)
    rels = referenced_images(dest)
    if a.splits_only:
        log(f"Splits ready in {dest / SPLITS_DIR}; {len(rels):,} images referenced")
        return 0
    missing = sorted(r for r in rels if not (dest / r).is_file())
    log(f"{len(rels):,} images referenced by the TSVs; {len(missing):,} not on disk yet")
    if missing:
        src = None
        if a.images_from in ("auto", "tarball"):
            src = images_from_tarball(dest, tmp)
        if src is None:
            if a.images_from == "tarball":
                raise SystemExit("Tarball sources failed")
            src = images_from_hf(dest)
        info["images_source"] = src
        missing = sorted(r for r in rels if not (dest / r).is_file())
        if missing:
            images_from_hf(dest, missing)
            info["images_patched_from_hf"] = len(missing)
            missing = sorted(r for r in rels if not (dest / r).is_file())
    info.update({"n_images_referenced": len(rels), "n_images_missing": len(missing),
                 "finished": time.strftime("%Y-%m-%dT%H:%M:%S"), "elapsed_s": round(time.time() - t0, 1)})
    (dest / "download_manifest.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    shutil.rmtree(tmp, ignore_errors=True)
    log(f"Done: {json.dumps(info)}")
    if missing:
        log(f"WARNING: {len(missing)} referenced images are still missing (prepare will exclude them)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
