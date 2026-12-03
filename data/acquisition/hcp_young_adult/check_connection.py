"""
Check the HCP Young Adult S3 connection.

Loads the credentials, connects, and lists the top level of one subject's folder, or of the dataset root when no subject is given.

Usage
-----
    python check_connection.py [subject_id] [--prefix HCP_1200]
"""

import argparse

from pathlib import Path
import sys


COMMON_DIRECTORY = Path(__file__).resolve().parents[1] / "common"
sys.path.insert(0, str(COMMON_DIRECTORY))

from s3_connection import get_s3_client, list_folder, load_credentials


SOURCE_PREFIX = "HCP"
DATASET_PREFIX = "HCP_1200"


# ============================================================================
# Command line
# ============================================================================
def _parse_arguments(
    arguments: list[str] | None = None,
) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Check the HCP Young Adult S3 connection."
    )
    parser.add_argument(
        "subject",
        nargs="?",
        help="HCP subject ID, such as 100307; the default is the dataset root.",
    )
    parser.add_argument(
        "--prefix",
        default=DATASET_PREFIX,
        help="Top-level dataset prefix.",
    )
    options = parser.parse_args(arguments)

    if options.subject is not None and not options.subject.isdigit():
        parser.error(
            f"HCP subject ID must contain only digits: {options.subject!r}"
        )

    return options


def main(arguments: list[str] | None = None) -> None:
    """Run the HCP connection check."""
    options = _parse_arguments(arguments)
    credentials = load_credentials(SOURCE_PREFIX)
    print(f"Using {credentials}")
    client = get_s3_client(credentials)

    prefix = f"{options.prefix}/"
    if options.subject is not None:
        prefix += f"{options.subject}/"
    listing = list_folder(client, credentials.bucket, prefix)

    print(f"\ns3://{credentials.bucket}/{prefix}")
    for folder in listing.folders:
        print(f"  [dir]  {folder}")
    for item in listing.objects.itertuples(index=False):
        print(f"  [file] {item.s3_key[len(prefix):]}  ({item.size_bytes} bytes)")

    if not listing.folders and listing.objects.empty:
        print("  (nothing found: check the prefix, subject ID, or your access)")


if __name__ == "__main__":
    main()
