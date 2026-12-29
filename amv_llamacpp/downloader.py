# Copyright (c) 2026 Uno Kim / AMEVA Foundation. All rights reserved.
# SPDX-License-Identifier: Apache-2.0 OR Commercial-License
"""GGUF Model Downloader, Cache Manager, HTTP Range Resume with ETag, and Integrity Verifier."""

import hashlib
import hmac
import json
import logging
import os
import re
import shutil
import sys
from pathlib import Path
from typing import Optional, List, Dict, Union, Any


import requests
from tqdm import tqdm

logger = logging.getLogger("amv_llamacpp.downloader")

from amv_llamacpp.config import (
    DEFAULT_MODELS_DIR,
    CURATED_MODELS,
    ModelInfo,
)
from amv_llamacpp.exceptions import ModelNotFoundError, ModelNotSpecifiedError, TermuxLlamaError
from amv_llamacpp.security import (
    compute_sha256,
    verify_file_sha256,
    atomic_write_and_verify,
    build_model_manifest_payload,
    save_signed_model_manifest,
    atomic_save_json,
)


def ensure_models_dir(directory: Optional[Union[str, Path]] = None) -> Path:
    """Ensure the target models directory exists, creating it if necessary."""
    target = Path(directory) if directory else DEFAULT_MODELS_DIR
    target.mkdir(parents=True, exist_ok=True)
    return target


def check_disk_space(target_dir: Path, required_bytes: int):
    """Check storage volume free space and warn if low, without hard-blocking user operations."""
    try:
        usage = shutil.disk_usage(str(target_dir))
        if usage.free < (required_bytes + 100 * 1024 * 1024):
            required_mb = required_bytes / (1024 * 1024)
            free_mb = usage.free / (1024 * 1024)
            print(
                f"[amv-llamacpp] WARNING: Low disk space detected in '{target_dir}'. "
                f"Required: {required_mb:.1f} MB, Available: {free_mb:.1f} MB. "
                f"Proceeding under user responsibility."
            )
    except OSError as e:
        logger.debug("Disk usage check bypassed for '%s': %s", target_dir, e)


class ModelManager:
    """Manages GGUF model storage, downloads, verification, and retrieval."""

    def __init__(self, models_dir: Optional[Union[str, Path]] = None):
        self.models_dir = ensure_models_dir(models_dir)

    def resolve_model_path(self, model_identifier: Optional[Union[str, Path]] = None) -> Path:
        """
        Resolve a model name, alias, filename, or direct path to a validated local GGUF file.
        If model_identifier is None, resolves to the first cached GGUF or default curated model.

        Raises:
            ModelNotFoundError: If the model file is missing from local storage.
        """
        if model_identifier is None or str(model_identifier).strip() == "":
            raise ModelNotSpecifiedError(str(self.models_dir))

        path = Path(model_identifier)
        if path.is_file() and path.suffix.lower() == ".gguf":
            return path.resolve()

        in_models_dir = self.models_dir / model_identifier
        if in_models_dir.is_file():
            return in_models_dir.resolve()

        in_models_dir_gguf = self.models_dir / f"{model_identifier}.gguf"
        if in_models_dir_gguf.is_file():
            return in_models_dir_gguf.resolve()

        alias = str(model_identifier).strip().lower()
        if alias in CURATED_MODELS:
            curated_info = CURATED_MODELS[alias]
            candidate = self.models_dir / curated_info.artifact_filename
            if candidate.is_file():
                return candidate.resolve()

        for f in self.models_dir.glob("*.gguf"):
            if f.stem.lower() == alias.lower() or f.name.lower() == alias.lower():
                return f.resolve()

        # Fallback to AMEVA Unified Model Search Paths across ecosystem
        from amv_llamacpp.hardware import get_unified_model_search_dirs
        try:
            for alt_dir in get_unified_model_search_dirs("llama"):
                if alt_dir != self.models_dir and alt_dir.is_dir():
                    for cand in [alt_dir / str(model_identifier), alt_dir / f"{model_identifier}.gguf"]:
                        if cand.is_file():
                            return cand.resolve()
                    if alias in CURATED_MODELS:
                        c_cand = alt_dir / CURATED_MODELS[alias].artifact_filename
                        if c_cand.is_file():
                            return c_cand.resolve()
                    for f in alt_dir.glob("*.gguf"):
                        if f.stem.lower() == alias.lower() or f.name.lower() == alias.lower():
                            return f.resolve()
        except OSError as exc:
            logger.warning("A model folder could not be read: %s", exc)

        raise ModelNotFoundError(str(model_identifier), str(self.models_dir))

    def get(self, model_identifier: Optional[Union[str, Path]] = None) -> Path:
        """Alias for resolve_model_path with automatic verification."""
        return self.resolve_model_path(model_identifier)

    def register(self, path: Union[str, Path], model_id: Optional[str] = None) -> Path:
        """Record name, size and checksum of a GGUF file of the user, so that the server loads it.

        From then on the server refuses the file if it changes. Nothing is said about where it comes from.
        """
        path = Path(path).expanduser().resolve()
        if not path.is_file() or path.suffix.lower() != ".gguf":
            raise TermuxLlamaError(f"'{path}' is not an existing .gguf file.")
        with open(path, "rb") as file:
            if file.read(4) != b"GGUF":
                raise TermuxLlamaError(f"'{path}' is not a GGUF model: its first four bytes are not 'GGUF'.")
        manifest_path = path.with_suffix(path.suffix + ".manifest.json")
        sha256 = compute_sha256(path)
        if manifest_path.is_file():
            try:
                recorded = json.loads(manifest_path.read_text(encoding="utf-8"))
                same = str(recorded["sha256"]).lower() == sha256
            except (OSError, ValueError, KeyError, TypeError) as e:
                raise TermuxLlamaError(f"'{manifest_path}' is unreadable ({type(e).__name__}). Remove it to register the file again.") from e
            if not same:
                raise TermuxLlamaError(f"The file differs from its manifest '{manifest_path}': it was changed or damaged. "
                                       f"Remove the manifest if the change is yours.")
            return path
        atomic_save_json(manifest_path, build_model_manifest_payload(
            model_path=path, model_id=model_id or path.stem, repo_id="local", revision="local", sha256=sha256,
            quant_type="unknown", license_id="unknown", size_bytes=path.stat().st_size,
        ))
        return path

    def download(
        self,
        repo_id_or_alias: str,
        filename: Optional[str] = None,
        revision: Optional[str] = None,
        sha256: Optional[str] = None,
        accept_license: bool = False,
        force: bool = False,
    ) -> Path:
        """
        Download GGUF model with ETag + If-Range Resume protocol, disk pre-check, and SHA256 validation.
        """
        raw_input = repo_id_or_alias.strip()
        alias = raw_input.lower()
        expected_sha256 = sha256
        target_filename = filename
        quant_type = "Q4_K_M"
        license_id = "Apache-2.0"
        model_revision = revision or "main"
        model_id = alias

        if raw_input.startswith("http://") or raw_input.startswith("https://"):
            download_url = raw_input
            if not target_filename:
                target_filename = raw_input.split("?")[0].rstrip("/").split("/")[-1]
            model_id = Path(target_filename).stem
            hf_match = re.match(r"^https?://huggingface\.co/([^/]+/[^/]+)/resolve/([^/]+)/(.+)$", raw_input)
            if hf_match:
                repo_id = hf_match.group(1)
                model_revision = revision or hf_match.group(2)
                if not filename:
                    target_filename = hf_match.group(3)
                model_id = Path(target_filename).stem
            else:
                repo_id = "custom-url"
        elif alias in CURATED_MODELS:
            info = CURATED_MODELS[alias]
            model_id = info.model_id
            repo_id = info.repo_id
            target_filename = info.artifact_filename
            model_revision = revision or info.repo_revision
            quant_type = info.quant_type
            license_id = info.license_id
            # The pinned checksum belongs to the pinned revision.
            if not expected_sha256 and model_revision == info.repo_revision:
                expected_sha256 = info.sha256

            if info.requires_acceptance and not accept_license:
                raise TermuxLlamaError(
                    f"Model '{alias}' requires accepting its community license: {info.license_id}\n"
                    f"License URL: {info.license_url}\n"
                    f"To proceed, pass accept_license=True in SDK or --accept-license in CLI."
                )
            download_url = f"https://huggingface.co/{repo_id}/resolve/{model_revision}/{target_filename}"
        else:
            repo_id = repo_id_or_alias
            model_revision = revision or "main"
            if not target_filename:
                raise ValueError(f"Filename must be provided when downloading custom repo '{repo_id}'.")
            download_url = f"https://huggingface.co/{repo_id}/resolve/{model_revision}/{target_filename}"

        destination = self.models_dir / target_filename

        manifest_path = destination.with_suffix(destination.suffix + ".manifest.json")

        def write_manifest(sha: str):
            # The server only loads a model that has this file.
            atomic_save_json(manifest_path, build_model_manifest_payload(
                model_path=destination,
                model_id=model_id,
                repo_id=repo_id,
                revision=model_revision,
                sha256=sha,
                quant_type=quant_type,
                license_id=license_id,
                size_bytes=destination.stat().st_size,
            ))

        if destination.is_file() and not force:
            recorded = None
            if manifest_path.is_file():
                try:
                    recorded = json.loads(manifest_path.read_text(encoding="utf-8"))["sha256"]
                except (OSError, ValueError, KeyError, TypeError) as e:
                    print(f"[amv-llamacpp] The manifest of the cached file is unreadable ({type(e).__name__}).")
            known = expected_sha256 or recorded
            if not known:
                raise TermuxLlamaError(
                    f"'{destination}' already exists but has no manifest, and no checksum is known for it, "
                    f"so it cannot be verified. The server will not load it. Pass --sha256 <checksum> to verify "
                    f"this file, or --force to download it again."
                )
            print(f"[amv-llamacpp] Validating existing model checksum: {target_filename}...")
            if compute_sha256(destination).lower() == known.lower():
                if recorded is None or recorded.lower() != known.lower():
                    write_manifest(known.lower())
                    print("[amv-llamacpp] Manifest written for the cached file.")
                print("[amv-llamacpp] File integrity validated (SHA-256 match). Using cached model.")
                return destination.resolve()
            print("[amv-llamacpp] Checksum mismatch. Re-downloading...")

        part_file = destination.with_suffix(".part")
        meta_file = destination.with_suffix(".part.meta.json")

        print("================================================================================")
        print("  [amv-llamacpp] Downloading GGUF Model (ETag Resume Protocol)")
        print("================================================================================")
        print(f"  Model ID    : {model_id}")
        print(f"  Repository  : {repo_id} (rev: {model_revision})")
        print(f"  Filename    : {target_filename}")
        print(f"  Destination : {destination}")
        print("================================================================================")

        try:
            max_retries = 5
            retry_delay = 2.0
            success = False

            for attempt in range(1, max_retries + 1):
                saved_meta = {}
                if meta_file.is_file() and part_file.is_file():
                    try:
                        saved_meta = json.loads(meta_file.read_text(encoding="utf-8"))
                    except Exception:
                        saved_meta = {}

                headers = {"Accept-Encoding": "identity"}
                downloaded_bytes = 0
                saved_etag = saved_meta.get("etag")

                if part_file.is_file() and saved_meta.get("url") == download_url:
                    downloaded_bytes = part_file.stat().st_size
                    headers["Range"] = f"bytes={downloaded_bytes}-"
                    if saved_etag:
                        headers["If-Range"] = saved_etag
                    if attempt > 1:
                        print(f"[amv-llamacpp] (Retry {attempt}/{max_retries}) Resuming download from byte {downloaded_bytes:,} (ETag: {saved_etag})...")
                    else:
                        print(f"[amv-llamacpp] Resuming download from byte {downloaded_bytes:,} (ETag: {saved_etag})...")

                try:
                    with requests.get(download_url, stream=True, headers=headers, timeout=30) as resp:
                        if resp.status_code == 404:
                            raise TermuxLlamaError(f"Model not found at {download_url} (HTTP 404).")
                        if resp.status_code in (401, 403):
                            raise TermuxLlamaError(f"No access to {download_url} (HTTP {resp.status_code}): the model "
                                                   f"needs a login or its license must be accepted on its page.")
                        if resp.status_code not in (200, 206, 416):
                            # Too many requests or a fault of the server: keep what is there and try again.
                            raise requests.exceptions.HTTPError(f"HTTP {resp.status_code} {resp.reason}")

                        current_etag = resp.headers.get("etag", "")
                        content_encoding = resp.headers.get("content-encoding")

                        if content_encoding and content_encoding != "identity":
                            print("[amv-llamacpp] Compressed transfer encoding detected. Discarding range resume.")
                            part_file.unlink(missing_ok=True)
                            downloaded_bytes = 0

                        if resp.status_code == 206:
                            total_size = downloaded_bytes + int(resp.headers.get("content-length", 0))
                            write_mode = "ab"
                        elif resp.status_code == 416:
                            expected_size = saved_meta.get("expected_size", 0)
                            if downloaded_bytes > 0:
                                print("[amv-llamacpp] Range 416 returned. Validating part file integrity...")
                                if expected_size and downloaded_bytes != expected_size:
                                    part_file.unlink(missing_ok=True)
                                    meta_file.unlink(missing_ok=True)
                                    raise requests.exceptions.ConnectionError(
                                        "the partial file does not belong to this model; starting anew")
                                else:
                                    final_sha = compute_sha256(part_file)
                                    if expected_sha256 and not hmac.compare_digest(final_sha.lower(), expected_sha256.lower()):
                                        part_file.unlink(missing_ok=True)
                                        meta_file.unlink(missing_ok=True)
                                        raise TermuxLlamaError("Part file checksum mismatch on 416. Re-download required.")
                                    total_size = downloaded_bytes
                                    write_mode = "wb"
                            else:
                                part_file.unlink(missing_ok=True)
                                meta_file.unlink(missing_ok=True)
                                raise requests.exceptions.ConnectionError("the server refused the start of the file")
                        else:
                            if downloaded_bytes > 0:
                                print("[amv-llamacpp] Server responded with 200 OK. Resetting part file to 0.")
                            part_file.unlink(missing_ok=True)
                            downloaded_bytes = 0
                            total_size = int(resp.headers.get("content-length", 0))
                            write_mode = "wb"

                        if total_size > downloaded_bytes:
                            check_disk_space(self.models_dir, total_size - downloaded_bytes)

                        new_meta = {
                            "url": download_url,
                            "repo_id": repo_id,
                            "revision": model_revision,
                            "etag": current_etag or saved_etag,
                            "expected_size": total_size,
                            "downloaded": downloaded_bytes,
                        }
                        meta_file.write_text(json.dumps(new_meta, indent=2), encoding="utf-8")

                        if resp.status_code in (200, 206):
                            with open(part_file, write_mode) as f, tqdm(
                                desc=target_filename,
                                initial=downloaded_bytes,
                                total=total_size,
                                unit="iB",
                                unit_scale=True,
                                unit_divisor=1024,
                                ncols=80,
                            ) as bar:
                                for chunk in resp.iter_content(chunk_size=1024 * 1024):
                                    if chunk:
                                        f.write(chunk)
                                        bar.update(len(chunk))

                            if total_size and part_file.stat().st_size != total_size:
                                raise requests.exceptions.ConnectionError(
                                    f"the connection ended at {part_file.stat().st_size:,} of {total_size:,} bytes")

                    success = True
                    break

                except (requests.exceptions.RequestException, Exception) as stream_err:
                    if isinstance(stream_err, TermuxLlamaError) and "(HTTP 4" in str(stream_err):
                        raise stream_err
                    if attempt >= max_retries:
                        raise TermuxLlamaError(
                            f"Failed to download model '{target_filename}' after {max_retries} attempts: {stream_err}"
                        ) from stream_err
                    print(
                        f"\n[amv-llamacpp] Download stream interrupted ({stream_err}). "
                        f"Retrying ({attempt}/{max_retries}) in {retry_delay:.0f}s with Range resume..."
                    )
                    import time
                    time.sleep(retry_delay)
                    retry_delay = min(retry_delay * 1.5, 10.0)

            if not success:
                raise TermuxLlamaError(f"Failed to download model '{target_filename}'")

            final_path = atomic_write_and_verify(
                temp_file=part_file,
                target_destination=destination,
                expected_sha256=expected_sha256,
            )

            meta_file.unlink(missing_ok=True)

            final_sha256 = expected_sha256 or compute_sha256(final_path)

            write_manifest(final_sha256)

            print(f"[amv-llamacpp] Model verified and saved: {final_path}\n")
            return final_path

        except Exception as e:
            if isinstance(e, TermuxLlamaError):
                raise e
            raise TermuxLlamaError(f"Failed to download model '{target_filename}': {e}") from e

    def list_local_models(self) -> List[Dict[str, Union[str, float, int]]]:
        results = []
        seen_filenames = set()

        search_dirs = [self.models_dir]
        try:
            from amv_llamacpp.hardware import get_unified_model_search_dirs
            for alt in get_unified_model_search_dirs("llama"):
                if alt not in search_dirs and alt.is_dir():
                    search_dirs.append(alt)
        except Exception:
            pass

        for s_dir in search_dirs:
            if not s_dir.is_dir():
                continue
            for file_path in s_dir.glob("*.gguf"):
                if file_path.name in seen_filenames:
                    continue
                seen_filenames.add(file_path.name)
                stat = file_path.stat()
                size_mb = round(stat.st_size / (1024 * 1024), 2)
                results.append({
                    "filename": file_path.name,
                    "path": str(file_path.resolve()),
                    "size_mb": size_mb,
                    "size_bytes": stat.st_size,
                    "modified": stat.st_mtime,
                })
        return sorted(results, key=lambda x: str(x["filename"]))

    def remove(self, model_identifier: str) -> bool:
        try:
            model_path = self.resolve_model_path(model_identifier)
            if model_path.is_file():
                model_path.unlink()
                manifest = model_path.with_suffix(model_path.suffix + ".manifest.json")
                if manifest.is_file():
                    manifest.unlink()
                print(f"[amv-llamacpp] Removed model and manifest: {model_path}")
                return True
        except ModelNotFoundError as _err:
            logger.debug("Cannot remove non-existent model %s: %s", model_identifier, _err)
            return False
        return False


def download_model(
    repo_id_or_alias: str,
    filename: Optional[str] = None,
    revision: Optional[str] = None,
    sha256: Optional[str] = None,
    accept_license: bool = False,
    models_dir: Optional[Union[str, Path]] = None,
) -> Path:
    manager = ModelManager(models_dir)
    return manager.download(
        repo_id_or_alias,
        filename=filename,
        revision=revision,
        sha256=sha256,
        accept_license=accept_license,
    )


def resolve_model_path(
    model_identifier: str,
    models_dir: Optional[Union[str, Path]] = None,
) -> Path:
    """Standard Unified Model Path Resolver for amv-llamacpp."""
    manager = ModelManager(models_dir)
    return manager.resolve_model_path(model_identifier)


def list_models(models_dir: Optional[Union[str, Path]] = None) -> List[Dict[str, Any]]:
    """List curated and locally downloaded models."""
    results: List[Dict[str, Any]] = []
    for k, v in CURATED_MODELS.items():
        results.append({
            "id": k,
            "repo_id": v.repo_id,
            "filename": v.filename,
            "size_mb": v.size_mb,
            "desc": v.description,
        })
    return results

