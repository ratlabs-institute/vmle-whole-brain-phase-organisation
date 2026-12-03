"""
Generic S3 connection utilities for data acquisition.

Credentials are namespaced by a source prefix.
Credentials are loaded from the first configured source in this order:

1. Explicit function arguments.
2. Environment variables.
3. The project-level ``.env`` file.

Each source must provide all required settings; sources are not mixed.
"""

import os
from dataclasses import dataclass
from pathlib import Path

import boto3
import pandas as pd
from botocore.client import BaseClient

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_ENV_FILE = PROJECT_ROOT / ".env"

# ============================================================================
# Credentials
# ============================================================================
@dataclass(frozen=True)
class Credentials:
    """S3 connection settings with the secret excluded from representations."""

    access_key: str
    secret_key: str
    bucket: str
    region: str

    def __repr__(self) -> str:
        return (
            "Credentials("
            f"access_key={self.access_key[:4]}..., "
            f"bucket={self.bucket!r}, "
            f"region={self.region!r})"
        )


def _read_env_file(path: str | os.PathLike[str]) -> dict[str, str]:
    """
    Read settings from a minimal ``KEY=VALUE`` environment file.

    Blank lines, comments, and malformed lines are ignored.
    Surrounding single or double quotes are removed from values.

    Parameters
    ----------
    path : str or os.PathLike
        Path to the environment file.

    Returns
    -------
    dict[str, str]
        Setting names mapped to their values.

    Raises
    ------
    FileNotFoundError
        If the file does not exist.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f".env file not found: {path}")

    values = {}
    with open(path, encoding="utf-8") as env_file:
        for line in env_file:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue

            key, _, value = line.partition("=")
            values[key.strip()] = value.strip().strip("'\"")

    return values


def load_credentials(
    prefix: str,
    access_key: str | None = None,
    secret_key: str | None = None,
    bucket: str | None = None,
    region: str | None = None,
    env_file: str | os.PathLike[str] | None = None,
) -> Credentials:
    """
    Load credentials for one data source.

    Parameters
    ----------
    prefix : str
        Source namespace, such as ``HCP``.
    access_key, secret_key, bucket, region : str, optional
        Explicit settings. When used, all four must be provided.
    env_file : str or os.PathLike, optional
        Environment file. Defaults to ``<project root>/.env``.

    Returns
    -------
    Credentials
        Fully resolved S3 connection settings.

    Raises
    ------
    FileNotFoundError
        If credentials must be loaded from an environment file and that file does not exist.
    ValueError
        If the selected source does not provide all four required settings.
    """
    explicit_values = {
        "ACCESS_KEY": access_key,
        "SECRET_KEY": secret_key,
        "BUCKET": bucket,
        "REGION": region,
    }

    if any(value is not None for value in explicit_values.values()):
        values = explicit_values
        source = "explicit arguments"
    else:
        environment_values = {
            name: os.environ.get(f"{prefix}_{name}")
            for name in explicit_values
        }
        if any(environment_values.values()):
            values = environment_values
            source = "environment variables"
        else:
            env_path = Path(env_file) if env_file is not None else DEFAULT_ENV_FILE
            file_values = _read_env_file(env_path)
            values = {
                name: file_values.get(f"{prefix}_{name}")
                for name in explicit_values
            }
            source = str(env_path)

    missing = [name for name, value in values.items() if not value]
    if missing:
        variables = ", ".join(f"{prefix}_{name}" for name in missing)
        raise ValueError(f"Missing S3 settings in {source}: {variables}")

    return Credentials(
        access_key=values["ACCESS_KEY"],
        secret_key=values["SECRET_KEY"],
        bucket=values["BUCKET"],
        region=values["REGION"],
    )


# ============================================================================
# Client
# ============================================================================
def get_s3_client(credentials: Credentials) -> BaseClient:
    """
    Create a low-level S3 client.

    Parameters
    ----------
    credentials : Credentials
        Output from :func:`load_credentials`.

    Returns
    -------
    botocore.client.BaseClient
        Configured S3 client.
    """
    try:
        return boto3.client(
            "s3",
            aws_access_key_id=credentials.access_key,
            aws_secret_access_key=credentials.secret_key,
            region_name=credentials.region,
        )
    except Exception as error:
        raise RuntimeError("Failed to create S3 client.") from error


# ============================================================================
# Listing
# ============================================================================
@dataclass(frozen=True)
class S3Listing:
    """Folders and objects immediately beneath an S3 prefix."""

    folders: tuple[str, ...]
    objects: pd.DataFrame


def list_folder(
    client: BaseClient,
    bucket: str,
    prefix: str,
) -> S3Listing:
    """
    List an S3 folder across all result pages.

    Parameters
    ----------
    client : botocore.client.BaseClient
        S3 client.
    bucket : str
        S3 bucket name.
    prefix : str
        Key prefix to list.

    Returns
    -------
    S3Listing
        Folder names relative to ``prefix`` and a DataFrame containing the object keys, sizes, and modification times.

    Raises
    ------
    RuntimeError
        If the S3 listing operation fails.
    """
    folders: list[str] = []
    objects: list[dict[str, object]] = []

    try:
        paginator = client.get_paginator("list_objects_v2")
        for page in paginator.paginate(
            Bucket=bucket,
            Prefix=prefix,
            Delimiter="/",
        ):
            folders.extend(
                item["Prefix"][len(prefix):].rstrip("/")
                for item in page.get("CommonPrefixes", [])
            )
            objects.extend(
                {
                    "s3_key": item["Key"],
                    "size_bytes": item["Size"],
                    "last_modified": item["LastModified"],
                }
                for item in page.get("Contents", [])
            )

    except Exception as error:
        raise RuntimeError(
            f"Failed to list s3://{bucket}/{prefix}"
        ) from error

    object_table = pd.DataFrame(
        objects,
        columns=["s3_key", "size_bytes", "last_modified"],
    )
    return S3Listing(folders=tuple(folders), objects=object_table)
