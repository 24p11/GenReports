"""Small, reproducible prompt experiments used by the generation notebook.

Clinical scenarios and user prompts are frozen once. Variants only change the
explicit prompt files; each API run saves its exact inputs before submission.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import tempfile
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from typing import Any
from uuid import uuid4

import polars as pl

from genpatientprofile.sites.aphp import loader
from genpatientprofile.sites.aphp.pipeline import APHPPipeline
from genpatientprofile.sites.aphp.prompt import make_final_user_prompt
from genpatientprofile.sites.aphp.prompt_sets import resolve_prompt_set, template_path
from pipelines.profile_generation.report import (
    generate_profile_reports_mistral_batch,
    generate_profile_reports_mistral_batch_two_stage,
)


def _json(path: Path, value: dict) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def file_hash(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def _name(value: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", value):
        raise ValueError("Nom attendu : lettres, chiffres, tirets ou underscores.")
    return value


def prepare_experiment(
    directory: Path,
    source: Path,
    referentials: Path,
    *,
    n: int = 5,
    seed: int = 42,
    prompt_set: str = "old",
    expected_referentials_version: str = "2026.1",
    code_cards_bundle: Path | None = None,
    code_card_resolutions: Path | None = None,
) -> pl.DataFrame:
    """Create or reload a frozen sample. Changed inputs require a new directory."""
    directory, source, referentials = map(Path, (directory, source, referentials))
    if n < 1:
        raise ValueError("n doit être strictement positif.")
    version_file = referentials / "VERSION"
    ref_version = dict(
        line.split("=", 1)
        for line in version_file.read_text().splitlines()
        if "=" in line
    )
    if ref_version.get("version") != expected_referentials_version:
        raise ValueError(
            f"Référentiels Zenodo attendus : {expected_referentials_version}, trouvés : {ref_version}."
        )
    card_config = {}
    card_identity = {}
    if code_card_resolutions is not None and code_cards_bundle is None:
        raise ValueError("code_cards_bundle est requis avec code_card_resolutions.")
    if code_cards_bundle is not None:
        from genpatientprofile.sites.aphp.code_cards import CodeCardsRegistry

        if not hasattr(CodeCardsRegistry, "resolve"):
            raise RuntimeError(
                "Les nouvelles fiches nécessitent GenPatientProfile >= 0.1.2. Voir docs/code-cards.md."
            )
        bundle = Path(code_cards_bundle)
        resolution_path = (
            Path(code_card_resolutions)
            if code_card_resolutions
            else bundle / "code_card_resolutions.json"
        )
        exact, categories = (
            bundle / "cards_library",
            bundle / "cards_library_categories",
        )
        registry = CodeCardsRegistry.from_dirs(
            exact, categories, resolutions_path=resolution_path
        )
        if registry.resolution_table is None:
            raise ValueError(
                "Un export officiel du résolveur est requis pour un autre jeu de fiches."
            )
        card_config = {
            "cards_library": str(exact),
            "cards_library_categories": str(categories),
            "code_card_resolutions": str(resolution_path),
        }
        digest = hashlib.sha256()
        for path in sorted(p for p in bundle.rglob("*") if p.is_file()):
            digest.update(path.relative_to(bundle).as_posix().encode())
            digest.update(file_hash(path).encode())
        card_identity = {
            "code_cards": {
                "bundle": str(bundle.resolve()),
                "version": registry.version,
                "sha256": digest.hexdigest(),
                "resolutions": str(resolution_path.resolve()),
                "resolutions_sha256": file_hash(resolution_path),
            }
        }
    inputs = {
        "profiles": source,
        "secondary_icd": loader._resolve_pmsi_file(source.parent, "secondary_icd"),
        "procedures": loader._resolve_pmsi_file(source.parent, "procedures"),
    }
    # Fingerprint all reference files, including card contents, not only indexes.
    ref_digest = hashlib.sha256()
    for path in sorted(p for p in referentials.rglob("*") if p.is_file()):
        ref_digest.update(path.relative_to(referentials).as_posix().encode())
        ref_digest.update(file_hash(path).encode())
    identity = {
        "inputs": {
            key: {"path": str(path.resolve()), "sha256": file_hash(path)}
            for key, path in inputs.items()
        },
        **card_identity,
        "referentials": ref_version,
        "referentials_sha256": ref_digest.hexdigest(),
        "n": n,
        "seed": seed,
        "prompt_set": prompt_set,
        "genpatientprofile_version": version("GenPatientProfile"),
    }
    manifest_path = directory / "experiment.json"
    if directory.exists():
        if not manifest_path.is_file():
            raise ValueError("Dossier d'expérience incomplet : choisir un autre nom.")
        saved = json.loads(manifest_path.read_text())
        if saved["identity"] != identity:
            raise ValueError(
                "Les paramètres ou les données ont changé : choisir un nouvel EXPERIMENT_NAME."
            )
        for name, digest in saved["frozen_files"].items():
            if file_hash(directory / name) != digest:
                raise ValueError(f"Fichier figé modifié : {name}.")
        reference = resolve_prompt_set(prompt_dir=directory / "prompts" / "reference")
        if reference.content_hash != saved["reference_hash"]:
            raise ValueError(
                "Le jeu reference a été modifié. Modifier une variante, ou créer une nouvelle expérience."
            )
        return pl.read_parquet(directory / "baseline.parquet")

    directory.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".prepare-", dir=directory.parent) as temp:
        staging = Path(temp) / "experiment"
        staging.mkdir()
        reference_dir = staging / "prompts" / "reference"
        shutil.copytree(resolve_prompt_set(prompt_set=prompt_set).root, reference_dir)
        (reference_dir / "user_suffix.txt").write_text("", encoding="utf-8")
        pipeline = APHPPipeline(
            config={
                "data": {
                    "input": str(source.parent),
                    "referentials": str(referentials),
                    **card_config,
                }
            },
            prompt_dir=reference_dir,
        )
        pipeline.check_data()
        data = pipeline.load_data()
        # Explicit source selection: never depend on the most recent Parquet.
        profiles = pl.read_parquet(source)
        if "source_row_id" not in profiles.columns:
            profiles = profiles.with_row_index("source_row_id")
        if (
            profiles["source_row_id"].null_count()
            or profiles["source_row_id"].n_unique() != profiles.height
        ):
            raise ValueError("source_row_id doit identifier chaque ligne source.")
        profiles = loader._safe_rename(
            profiles.lazy(), loader._PROFILE_RENAME
        ).collect()
        required = {
            "drg_parent_code",
            "age2",
            "los",
            "admission_mode",
            "discharge_disposition",
        }
        missing = required - set(profiles.columns)
        if missing or any(
            profiles[c].null_count() for c in required & set(profiles.columns)
        ):
            raise ValueError(
                f"Utiliser un fichier préparé avec racine et agean complets. Colonnes absentes : {sorted(missing)}"
            )
        if n > profiles.height:
            raise ValueError(
                f"Seulement {profiles.height} profils disponibles pour n={n}."
            )
        data["profiles"] = profiles.lazy()
        clinical = pipeline.get_fictive(data, n_sejours=n, seed=seed)
        if clinical.height != n or clinical["generation_id"].n_unique() != n:
            raise ValueError(
                "Le tirage n'a pas produit le nombre attendu de scénarios distincts."
            )
        clinical.write_parquet(staging / "clinical.parquet")
        baseline = pipeline.get_scenario(clinical).with_columns(
            pl.lit(str((directory / "prompts" / "reference").resolve())).alias(
                "prompt_source"
            )
        )
        baseline.write_parquet(staging / "baseline.parquet")
        _json(
            staging / "experiment.json",
            {
                "identity": identity,
                "created_at": datetime.now(timezone.utc).isoformat(),
                "reference_hash": resolve_prompt_set(
                    prompt_dir=reference_dir
                ).content_hash,
                "frozen_files": {
                    name: file_hash(staging / name)
                    for name in ("clinical.parquet", "baseline.parquet")
                },
            },
        )
        staging.rename(directory)
    return baseline


def create_variant(
    directory: Path, name: str, *, from_variant: str = "reference"
) -> Path:
    """Copy a prompt set once; never overwrite existing user edits."""
    target = directory / "prompts" / _name(name)
    if not target.exists():
        shutil.copytree(directory / "prompts" / _name(from_variant), target)
    return target


def render_variant(
    baseline: pl.DataFrame, prompt_dir: Path, *, workflow: str = "one_stage"
) -> pl.DataFrame:
    """Reload edited system prompts and user overrides without regenerating patients."""
    selected = resolve_prompt_set(prompt_dir=prompt_dir, workflow=workflow)
    suffix_path = prompt_dir / "user_suffix.txt"
    suffix = (
        suffix_path.read_text(encoding="utf-8").strip() if suffix_path.exists() else ""
    )
    prefix_path = prompt_dir / "prefix.txt"
    rows = []
    for original in baseline.iter_rows(named=True):
        row = dict(original)
        override = prompt_dir / "users" / f"{_name(str(row['generation_id']))}.txt"
        user = (
            override.read_text(encoding="utf-8")
            if override.exists()
            else row["user_prompt"]
        )
        row["user_prompt"] = user.rstrip() + ("\n\n" + suffix if suffix else "")
        prefix = (
            prefix_path.read_text(encoding="utf-8").rstrip("\n")
            if prefix_path.exists()
            else row.get("prefix", "")
        )
        if workflow == "one_stage":
            row["system_prompt"] = template_path(
                selected, row["template_name"], "one_stage"
            ).read_text(encoding="utf-8")
            row["prefix"], row["prefix_len"] = prefix, len(prefix)
        else:
            for stage in ("summary", "final"):
                row[f"{stage}_system_prompt"] = template_path(
                    selected, row["template_name"], stage
                ).read_text(encoding="utf-8")
            row["summary_prefix"], row["final_prefix"] = "", prefix
        row.update(
            prompt_workflow=workflow,
            prompt_content_hash=selected.content_hash,
            prompt_source=str(prompt_dir.resolve()),
            prompt_set_name=selected.name,
            prompt_set_version=selected.version,
        )
        rows.append(row)
    result = pl.DataFrame(rows, infer_schema_length=None)
    _validate_requests(result, workflow)
    return result


def _validate_requests(df: pl.DataFrame, workflow: str) -> None:
    if workflow not in {"one_stage", "two_stage"}:
        raise ValueError("Workflow inconnu.")
    fields = ["generation_id", "user_prompt"] + (
        ["system_prompt"]
        if workflow == "one_stage"
        else ["summary_system_prompt", "final_system_prompt"]
    )
    if df.is_empty():
        raise ValueError("Aucun scénario sélectionné.")
    for field in fields:
        if (
            field not in df.columns
            or df[field].null_count()
            or not df[field].str.strip_chars().ne("").all()
        ):
            raise ValueError(f"Colonne absente ou vide : {field}.")
    if df["generation_id"].n_unique() != df.height:
        raise ValueError("generation_id doit être unique.")


def run_variant(
    directory: Path,
    requests: pl.DataFrame,
    prompt_dir: Path,
    client: Any,
    *,
    label: str,
    model: str,
    workflow: str = "one_stage",
    max_tokens: int = 16000,
    summary_max_tokens: int = 4000,
    batch_size: int = 20,
    poll_interval_seconds: int = 10,
) -> Path:
    """Run an explicit batch once; archive inputs and retain failures for inspection."""
    _name(label)
    _validate_requests(requests, workflow)
    if min(max_tokens, summary_max_tokens, batch_size, poll_interval_seconds) < 1:
        raise ValueError(
            "Les limites de tokens, taille de lot et intervalle doivent être positifs."
        )
    current = resolve_prompt_set(prompt_dir=prompt_dir, workflow=workflow)
    if set(requests["prompt_content_hash"].to_list()) != {current.content_hash}:
        raise ValueError(
            "Les fichiers ont changé depuis l'aperçu : réexécuter la cellule de chargement des prompts."
        )
    if set(requests["prompt_workflow"].to_list()) != {workflow}:
        raise ValueError("Le workflow a changé depuis l'aperçu.")
    baseline = pl.read_parquet(directory / "baseline.parquet")
    if not set(requests["generation_id"]).issubset(set(baseline["generation_id"])):
        raise ValueError("Les scénarios n'appartiennent pas à cette expérience.")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    run_dir = directory / "runs" / f"{stamp}_{label}_{uuid4().hex[:8]}"
    run_dir.mkdir(parents=True)
    shutil.copytree(prompt_dir, run_dir / "prompts")
    requests.write_parquet(run_dir / "requests.parquet")
    metadata = {
        "label": label,
        "workflow": workflow,
        "model": model,
        "max_tokens": max_tokens,
        "summary_max_tokens": summary_max_tokens,
        "batch_size": batch_size,
        "poll_interval_seconds": poll_interval_seconds,
        "n": requests.height,
        "prompt_content_hash": current.content_hash,
        "baseline_sha256": file_hash(directory / "baseline.parquet"),
        "requests_sha256": file_hash(run_dir / "requests.parquet"),
        "genpatientprofile_version": version("GenPatientProfile"),
        "genreports_version": version("GenReports"),
        "status": "started",
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    shutil.copyfile(directory / "experiment.json", run_dir / "experiment.json")
    _json(run_dir / "run.json", metadata)
    print(f"Run : {run_dir}", flush=True)
    try:
        common = dict(
            output_dir=run_dir,
            batch_size=batch_size,
            poll_interval_seconds=poll_interval_seconds,
        )
        if workflow == "one_stage":
            result = generate_profile_reports_mistral_batch(
                requests, client, model, max_tokens=max_tokens, **common
            )
        else:
            result = generate_profile_reports_mistral_batch_two_stage(
                requests,
                client,
                summary_model=model,
                report_model=model,
                summary_max_tokens=summary_max_tokens,
                report_max_tokens=max_tokens,
                **common,
            )
        # Keep raw output unchanged; capture actual second-stage user messages too.
        if workflow == "two_stage":
            users = dict(requests.select("generation_id", "user_prompt").iter_rows())
            result = result.with_columns(
                pl.Series(
                    "final_user_prompt",
                    [
                        (
                            make_final_user_prompt(
                                users[row["generation_id"]], row["summary"]
                            )
                            if row["summary"] and not row["summary_mistral_batch_error"]
                            else None
                        )
                        for row in result.iter_rows(named=True)
                    ],
                    dtype=pl.String,
                )
            )
        result.write_parquet(run_dir / "results.parquet")
        errors = [name for name in result.columns if name.endswith("batch_error")]
        has_errors = (
            any(result[name].fill_null("").ne("").any() for name in errors)
            or result["report"].fill_null("").eq("").any()
        )
        metadata["status"] = "completed_with_errors" if has_errors else "completed"
    except Exception as exc:
        metadata.update(status="failed_or_uncertain", exception_type=type(exc).__name__)
        _json(run_dir / "run.json", metadata)
        raise
    metadata["finished_at"] = datetime.now(timezone.utc).isoformat()
    _json(run_dir / "run.json", metadata)
    return run_dir


def compare_runs(left: Path, right: Path) -> pl.DataFrame:
    """Align reports by generation_id, rejecting comparisons across patient samples."""
    manifests = [json.loads((path / "run.json").read_text()) for path in (left, right)]
    if manifests[0]["baseline_sha256"] != manifests[1]["baseline_sha256"]:
        raise ValueError("Ces runs n'utilisent pas les mêmes scénarios figés.")
    frames = []
    for path, suffix in ((left, "A"), (right, "B")):
        df = pl.read_parquet(path / "results.parquet")
        columns = [
            name
            for name in (
                "generation_id",
                "report",
                "summary",
                "model",
                "total_tokens",
                "summary_total_tokens",
                "mistral_batch_error",
                "summary_mistral_batch_error",
            )
            if name in df.columns
        ]
        frames.append(
            df.select(columns).rename(
                {
                    name: f"{name}_{suffix}"
                    for name in columns
                    if name != "generation_id"
                }
            )
        )
    return frames[0].join(
        frames[1], on="generation_id", how="full", coalesce=True, validate="1:1"
    )


def report_text(raw: str | None) -> str:
    """Display the CR field of a JSON response when available; preserve other output."""
    text = raw or ""
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = re.sub(r"^```(?:json)?\s*|\s*```$", "", stripped)
    try:
        value = json.loads(stripped)
    except (ValueError, TypeError):
        return text
    return (
        value["CR"]
        if isinstance(value, dict) and isinstance(value.get("CR"), str)
        else text
    )
