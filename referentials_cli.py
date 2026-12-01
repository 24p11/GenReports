"""GenReports command for installing GenPatientProfile referentials."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from genpatientprofile.referentials import (
    ReferentialDownloadError,
    download_referentials,
)

from core.config import load_config

DEFAULT_ZENODO_RECORD = "24686300"
DEFAULT_DESTINATION = "data/profile_generation/referentials"


def download_referentials_main(argv: list[str]) -> None:
    parser = argparse.ArgumentParser(
        prog="genreports download-referentials",
        description="Télécharger les référentiels profile_generation depuis Zenodo.",
    )
    parser.add_argument(
        "--config",
        default="config/servers.yaml",
        help="Configuration GenReports utilisée pour déterminer la destination.",
    )
    parser.add_argument(
        "--destination",
        default=None,
        help="Destination explicite, prioritaire sur la configuration.",
    )
    parser.add_argument(
        "--version",
        default=None,
        help="Version à installer (dernière version par défaut).",
    )
    parser.add_argument(
        "--zenodo-record",
        default=DEFAULT_ZENODO_RECORD,
        help="Identifiant, URL de record ou DOI Zenodo.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Remplacer un répertoire non vide.",
    )
    args = parser.parse_args(argv)

    destination = args.destination or DEFAULT_DESTINATION
    config_path = Path(args.config)
    if args.destination is None and config_path.is_file():
        config = load_config(config_path)
        try:
            destination = config["pipelines"]["profile_generation"]["data"][
                "referentials"
            ]
        except (KeyError, TypeError) as exc:
            parser.error(
                "pipelines.profile_generation.data.referentials est absent "
                f"de {config_path}"
            )
            raise AssertionError from exc

    try:
        version = download_referentials(
            destination,
            version=args.version,
            zenodo_record=args.zenodo_record,
            overwrite=args.overwrite,
        )
    except (FileExistsError, ReferentialDownloadError) as exc:
        print(f"Erreur : {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
    print(f"Référentiels {version} installés dans {destination}")
