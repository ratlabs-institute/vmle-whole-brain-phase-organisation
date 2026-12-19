"""S3 connection utilities: credentials, a client and folder listing.

Credentials are namespaced by a source prefix and come from one place only: explicit
arguments, else environment variables, else the project's `.env` file.
"""

import os
from dataclasses import dataclass
from pathlib import Path

import boto3
import pandas as pd
from botocore.client import BaseClient

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_ENV_FILE = PROJECT_ROOT / ".env"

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
    """Read `KEY=VALUE` lines, skipping blank, comment and malformed ones and unquoting values."""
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
    """Load the S3 credentials of one data source.

    `prefix` is the source's namespace, such as `HCP`. The settings come from the explicit
    arguments if any is given, else from environment variables, else from `env_file`
    (the project's `.env` by default). The chosen source must provide all four.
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


def get_s3_client(credentials: Credentials) -> BaseClient:
    """Create a low-level S3 client."""
    try:
        return boto3.client(
            "s3",
            aws_access_key_id=credentials.access_key,
            aws_secret_access_key=credentials.secret_key,
            region_name=credentials.region,
        )
    except Exception as error:
        raise RuntimeError("Failed to create S3 client.") from error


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
    """List an S3 folder across all result pages.

    Gives the folder names relative to `prefix`, and a table of the object keys, sizes
    and modification times.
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
