"""Download CrisisMMD v2.0 (official agreed-label splits + images) into data/CrisisMMD_v2.0.

    python scripts/download_data.py                       # into data/CrisisMMD_v2.0
    python scripts/download_data.py --dest /some/dir      # any location (then --set paths.data_root=...)

The official host (crisisnlp.qcri.org) stopped resolving in late 2026, so each artefact has fallbacks,
tried in order:

  splits  1. official crisismmd_datasplit_agreed_label.zip
          2. Internet Archive (Wayback Machine) snapshot of that exact file, 2025-07-15
          Either way the zip must match SPLITS_SHA256 (the official hash); only task_*.tsv are extracted.
  images  1. official CrisisMMD_v2.0.tar.gz (~1.9 GB)
          2. Wayback snapshot of that exact tarball, 2024-12-18 (size checked)
          3. Hugging Face mirror published by the dataset authors: QCRI/CrisisMMD, data_image/
          Only data_image/** is extracted. Any image the TSVs reference that is still missing is then
          fetched on its own from the Hugging Face mirror.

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
    """Stream `url` to `dest` with resume (HTTP Range) and retries."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")

    for attempt in range(1, attempts + 1):
        existing_size = part.stat().st_size if part.exists() else 0
        headers = {**UA}
        if existing_size:
            headers["Range"] = f"bytes={existing_size}-"

        request = urllib.request.Request(url, headers=headers)

        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                if existing_size and response.status != 206:  # server ignored Range: start over
                    existing_size = 0
                    part.unlink(missing_ok=True)

                total_size = (existing_size + int(response.headers.get("Content-Length", 0))) or expected_size
                started_at = time.time()
                last_progress_at = started_at
                downloaded_size = existing_size

                with open(part, "ab" if existing_size else "wb") as partial_file:
                    while chunk := response.read(1 << 20):
                        partial_file.write(chunk)
                        downloaded_size += len(chunk)

                        now = time.time()
                        if now - last_progress_at > 30:
                            elapsed = max(now - started_at, 1e-6)
                            rate = (downloaded_size - existing_size) / elapsed / 1e6
                            log(
                                f"  {downloaded_size / 1e6:,.0f}/{(total_size or 0) / 1e6:,.0f} MB "
                                f"({rate:.1f} MB/s)"
                            )
                            last_progress_at = now

            downloaded_size = part.stat().st_size

            if expected_size and downloaded_size != expected_size:
                raise IOError(f"size {downloaded_size} != expected {expected_size}")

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


def fetch_parallel(
    url: str,
    dest: Path,
    expected_size: int,
    part_count: int = 32,
    worker_count: int = 12,
    attempts: int = 30,
) -> Path:
    """Download `expected_size` bytes in concurrent, resumable HTTP Range requests, then join.

    The Internet Archive throttles each connection (~0.2-1 MB/s) and refuses connections when too many
    are open at once, so `worker_count` (12) ranges run concurrently out of `part_count` (32); a refused
    or dropped range waits and resumes from the bytes it already has.
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    range_size = -(-expected_size // part_count)
    byte_ranges = [
        (index * range_size, min(expected_size, (index + 1) * range_size) - 1)
        for index in range(part_count)
        if index * range_size < expected_size
    ]
    part_paths = [
        dest.with_name(f"{dest.name}.part{index:03d}")
        for index in range(len(byte_ranges))
    ]
    downloaded_sizes = [0] * len(byte_ranges)

    def download_range(range_index: int) -> None:
        range_start, range_end = byte_ranges[range_index]
        required_size = range_end - range_start + 1

        for attempt in range(1, attempts + 1):
            part_path = part_paths[range_index]
            existing_size = part_path.stat().st_size if part_path.exists() else 0
            downloaded_sizes[range_index] = existing_size
            if existing_size >= required_size:
                return

            request = urllib.request.Request(
                url,
                headers={**UA, "Range": f"bytes={range_start + existing_size}-{range_end}"},
            )

            try:
                with urllib.request.urlopen(request, timeout=60) as response:
                    if response.status != 206:
                        raise IOError(f"server ignored Range (HTTP {response.status})")

                    with open(part_path, "ab") as partial_file:
                        while block := response.read(1 << 18):
                            partial_file.write(block)
                            downloaded_sizes[range_index] += len(block)

            except (urllib.error.URLError, OSError) as e:
                if attempt % 5 == 1:
                    log(f"  part {range_index} attempt {attempt}/{attempts}: {e} (retrying)")
                time.sleep(min(60, 5 * attempt))

        if not part_path.exists() or part_path.stat().st_size != required_size:
            raise IOError(f"part {range_index} incomplete")

    started_at = time.time()
    active_workers = min(worker_count, len(byte_ranges))
    with ThreadPoolExecutor(active_workers) as executor:
        futures = [executor.submit(download_range, index) for index in range(len(byte_ranges))]
        while not all(future.done() for future in futures):
            time.sleep(1)
            elapsed = time.time() - started_at
            if int(elapsed) % 30 == 0:
                downloaded_size = sum(downloaded_sizes)
                rate = downloaded_size / 1e6 / max(elapsed, 1e-6)
                log(
                    f"  {downloaded_size / 1e6:,.0f}/{expected_size / 1e6:,.0f} MB "
                    f"({rate:.1f} MB/s, {active_workers} parallel ranges)"
                )
                time.sleep(1)

        for future in futures:
            future.result()

    with open(dest, "wb") as output_file:
        for part_path in part_paths:
            with open(part_path, "rb") as source_file:
                shutil.copyfileobj(source_file, output_file, 1 << 22)
            part_path.unlink()

    if dest.stat().st_size != expected_size:
        raise IOError(f"joined size {dest.stat().st_size} != {expected_size}")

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


# Splits
def get_splits(dest: Path, tmp: Path) -> dict:
    output_dir = dest / SPLITS_DIR
    if all(
        (output_dir / f"task_{task_name}_text_img_agreed_lab_{split_name}.tsv").exists()
        for task_name, split_name in EXPECTED_ROWS
    ):
        log("Splits already present")
        return {"splits_source": "existing"}

    for url in SPLITS_URLS:
        log(f"Splits: trying {url}")

        try:
            archive_path = fetch(url, tmp / "agreed.zip", attempts=3)
        except IOError:
            continue

        digest = sha256(archive_path)
        if digest != SPLITS_SHA256:
            log(f"  SHA-256 mismatch ({digest}); trying next source")
            continue

        output_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(archive_path) as archive:
            for archived_name in archive.namelist():
                filename = archived_name.rsplit("/", 1)[-1]
                is_split_file = filename.startswith("task_") and filename.endswith(".tsv")
                if is_split_file and "__MACOSX" not in archived_name:
                    (output_dir / filename).write_bytes(archive.read(archived_name))

        return {"splits_source": url, "splits_sha256": digest}

    raise SystemExit("Could not obtain the agreed-label splits from any source")


def referenced_images(dest: Path) -> set[str]:
    image_paths = set()
    for (task_name, split_name), expected_row_count in EXPECTED_ROWS.items():
        split_path = dest / SPLITS_DIR / f"task_{task_name}_text_img_agreed_lab_{split_name}.tsv"
        with open(split_path, encoding="utf-8", newline="") as split_file:
            rows = list(csv.DictReader(split_file, delimiter="\t", quoting=csv.QUOTE_NONE))

        if len(rows) != expected_row_count:
            log(
                f"WARNING {split_path.name}: {len(rows)} rows, "
                f"brief expects {expected_row_count}"
            )

        image_paths.update(row["image"] for row in rows)

    return image_paths


# Images
def extract_images(tar_path: Path, dest: Path) -> int:
    extracted_count = 0
    with tarfile.open(tar_path, "r:gz") as tar_archive:
        for member in tar_archive:
            member_name = member.name.replace("\\", "/")
            if not member.isfile() or "data_image/" not in member_name:
                continue

            relative_image_path = member_name[member_name.index("data_image/"):]
            if ".." in relative_image_path.split("/"):
                continue

            target_path = dest / relative_image_path
            target_path.parent.mkdir(parents=True, exist_ok=True)
            with tar_archive.extractfile(member) as source_file, open(target_path, "wb") as target_file:
                shutil.copyfileobj(source_file, target_file)
            extracted_count += 1

    return extracted_count


def images_from_tarball(dest: Path, tmp: Path) -> str | None:
    for url in TAR_URLS:
        log(f"Images: trying {url}")
        try:
            if supports_ranges(url):
                archive_path = fetch_parallel(url, tmp / "CrisisMMD_v2.0.tar.gz", TAR_SIZE)
            else:
                archive_path = fetch(url, tmp / "CrisisMMD_v2.0.tar.gz", expected_size=TAR_SIZE)
        except IOError as e:
            log(f"  failed: {e}")
            continue

        digest = sha256(archive_path)
        log(f"  downloaded; sha256 {digest}{'' if digest == TAR_SHA256 else ' (differs from the 2026-12-01 hash!)'}; "
            "extracting data_image/ ...")

        extracted_count = extract_images(archive_path, dest)
        log(f"  extracted {extracted_count:,} images")
        archive_path.unlink(missing_ok=True)

        return url

    return None


def images_from_hf(dest: Path, image_paths: list[str] | None = None) -> str:
    try:
        from huggingface_hub import hf_hub_download, snapshot_download
    except ImportError as e:
        raise SystemExit("pip install huggingface_hub for the Hugging Face fallback") from e

    if image_paths is None:
        log(f"Images: downloading data_image/ from Hugging Face {HF_REPO}")
        snapshot_download(
            repo_id=HF_REPO,
            repo_type="dataset",
            allow_patterns=["data_image/*"],
            local_dir=str(dest),
            max_workers=16,
        )
    else:
        log(f"Images: fetching {len(image_paths)} missing images from Hugging Face {HF_REPO}")
        for image_path in image_paths:
            hf_hub_download(
                repo_id=HF_REPO,
                repo_type="dataset",
                filename=image_path,
                local_dir=str(dest),
            )

    return f"https://huggingface.co/datasets/{HF_REPO}"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--dest", default=str(ROOT / "data" / "CrisisMMD_v2.0"))
    parser.add_argument("--tmp", default=None, help="scratch dir for the archives (default: <dest>/../_downloads)")
    parser.add_argument("--images-from", choices=["auto", "tarball", "hf"], default="auto")
    parser.add_argument("--splits-only", action="store_true", help="fetch and verify the TSVs, skip the images")
    args = parser.parse_args(argv)

    destination = Path(args.dest).resolve()
    temporary_dir = Path(args.tmp).resolve() if args.tmp else destination.parent / "_downloads"
    destination.mkdir(parents=True, exist_ok=True)

    started_at = time.time()
    manifest = get_splits(destination, temporary_dir)
    referenced_image_paths = referenced_images(destination)
    if args.splits_only:
        log(f"Splits ready in {destination / SPLITS_DIR}; {len(referenced_image_paths):,} images referenced")
        return 0

    missing_image_paths = sorted(
        path for path in referenced_image_paths if not (destination / path).is_file()
    )
    log(
        f"{len(referenced_image_paths):,} images referenced by the TSVs; "
        f"{len(missing_image_paths):,} not on disk yet"
    )
    if missing_image_paths:
        image_source = None
        if args.images_from in ("auto", "tarball"):
            image_source = images_from_tarball(destination, temporary_dir)

        if image_source is None:
            if args.images_from == "tarball":
                raise SystemExit("Tarball sources failed")

            image_source = images_from_hf(destination)

        manifest["images_source"] = image_source
        missing_image_paths = sorted(
            path for path in referenced_image_paths if not (destination / path).is_file()
        )
        if missing_image_paths:
            images_from_hf(destination, missing_image_paths)
            manifest["images_patched_from_hf"] = len(missing_image_paths)
            missing_image_paths = sorted(
                path for path in referenced_image_paths if not (destination / path).is_file()
            )

    manifest.update({
        "n_images_referenced": len(referenced_image_paths),
        "n_images_missing": len(missing_image_paths),
        "finished": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "elapsed_s": round(time.time() - started_at, 1),
    })
    (destination / "download_manifest.json").write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )
    shutil.rmtree(temporary_dir, ignore_errors=True)
    log(f"Done: {json.dumps(manifest)}")

    if missing_image_paths:
        log(
            f"WARNING: {len(missing_image_paths)} referenced images are still missing "
            "(prepare will exclude them)"
        )

    return 0


if __name__ == "__main__":
    sys.exit(main())
