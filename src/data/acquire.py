"""Download retail datasets from Kaggle and upload to S3."""

from __future__ import annotations

import os
from pathlib import Path

import boto3
from dotenv import load_dotenv
from kaggle.api.kaggle_api_extended import KaggleApi

load_dotenv()

COMPETITION = "rossmann-store-sales"
DEFAULT_LOCAL_DIR = "data/raw"


def download_rossmann(local_dir: str = DEFAULT_LOCAL_DIR) -> list[str]:
    """Download Rossmann Store Sales dataset from Kaggle.

    Requires KAGGLE_USERNAME and KAGGLE_KEY environment variables.
    Returns list of downloaded file paths.
    """
    Path(local_dir).mkdir(parents=True, exist_ok=True)
    api = KaggleApi()
    api.authenticate()
    api.competition_download_files(COMPETITION, path=local_dir, unzip=True)
    return [os.path.join(local_dir, f) for f in os.listdir(local_dir) if f.endswith(".csv")]


def upload_to_s3(
    files: list[str],
    bucket: str,
    prefix: str = "raw/rossmann/",
) -> list[str]:
    """Upload local files to S3 bucket.

    Returns list of S3 keys uploaded.
    """
    s3 = boto3.client("s3")
    keys: list[str] = []
    for fp in files:
        key = prefix + os.path.basename(fp)
        s3.upload_file(fp, bucket, key)
        keys.append(key)
    return keys


def acquire_and_upload(
    bucket: str,
    local_dir: str = DEFAULT_LOCAL_DIR,
    prefix: str = "raw/rossmann/",
) -> list[str]:
    """Full pipeline: download from Kaggle and upload to S3."""
    files = download_rossmann(local_dir)
    keys = upload_to_s3(files, bucket, prefix)
    return keys


if __name__ == "__main__":
    bucket = os.getenv("S3_RAW_BUCKET", "retail-raw-dev")
    uploaded = acquire_and_upload(bucket)
    for key in uploaded:
        print(f"Uploaded: s3://{bucket}/{key}")
