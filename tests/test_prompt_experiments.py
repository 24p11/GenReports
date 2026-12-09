import json
from pathlib import Path

import polars as pl
import pytest

from pipelines.profile_generation.experiments import (
    compare_runs,
    create_variant,
    render_variant,
    report_text,
    run_variant,
)


@pytest.fixture
def experiment(tmp_path):
    root = tmp_path / "experiment"
    prompts = root / "prompts" / "reference"
    prompts.mkdir(parents=True)
    (prompts / "manifest.yaml").write_text(
        'name: test\nversion: "1"\nworkflows:\n  one_stage: true\n  two_stage: true\n'
    )
    for stage in ("one_stage", "summary", "final"):
        (prompts / stage).mkdir()
        (prompts / stage / "medical.txt").write_text(f"SYSTEM {stage}")
    (prompts / "user_suffix.txt").write_text("")
    baseline = pl.DataFrame(
        {
            "generation_id": ["patient-0", "patient-1"],
            "id_scenario": ["shared-source-id", "shared-source-id"],
            "source_row_id": [10, 11],
            "template_name": ["medical.txt", "medical.txt"],
            "scenario": ["CLINICAL 0", "CLINICAL 1"],
            "user_prompt": ["USER WITH CARDS 0", "USER WITH CARDS 1"],
            "prefix": ["PREFIX 0", "PREFIX 1"],
        }
    )
    baseline.write_parquet(root / "baseline.parquet")
    (root / "experiment.json").write_text('{"referentials": "2026.1"}')
    return root, baseline


class BatchClient:
    def __init__(self, fail=False, error_id=None):
        self.calls = []
        self.fail = fail
        self.error_id = error_id

    def batch_chat(self, model, requests, **kwargs):
        self.calls.append((model, requests, kwargs))
        if self.fail:
            raise RuntimeError("Network state uncertain")
        return [
            {
                "custom_id": req["custom_id"],
                "content": (
                    ""
                    if req["custom_id"] == self.error_id
                    else json.dumps({"CR": req["user_prompt"]})
                ),
                "error": (
                    {"message": "failed"} if req["custom_id"] == self.error_id else None
                ),
                "prompt_tokens": 10,
                "completion_tokens": 20,
                "total_tokens": 30,
            }
            for req in reversed(requests)
        ]


def test_edits_keep_patients_and_frozen_user_prompts(experiment):
    root, baseline = experiment
    variant = create_variant(root, "B")
    (variant / "one_stage/medical.txt").write_text("EDITED SYSTEM")
    (variant / "user_suffix.txt").write_text("EXTRA RULE")
    assert create_variant(root, "B") == variant
    result = render_variant(baseline, variant)
    assert result["generation_id"].to_list() == baseline["generation_id"].to_list()
    assert result["source_row_id"].to_list() == [10, 11]
    assert result["system_prompt"].to_list() == ["EDITED SYSTEM"] * 2
    assert result["user_prompt"].to_list() == [
        "USER WITH CARDS 0\n\nEXTRA RULE",
        "USER WITH CARDS 1\n\nEXTRA RULE",
    ]
    assert baseline["user_prompt"][0] == "USER WITH CARDS 0"


def test_individual_user_and_prefix_override(experiment):
    root, baseline = experiment
    variant = create_variant(root, "B")
    (variant / "users").mkdir()
    (variant / "users/patient-1.txt").write_text("CUSTOM PATIENT 1")
    (variant / "prefix.txt").write_text("COMMON PREFIX\n")
    result = render_variant(baseline, variant, workflow="two_stage")
    assert result["user_prompt"].to_list() == ["USER WITH CARDS 0", "CUSTOM PATIENT 1"]
    assert result["summary_prefix"].to_list() == ["", ""]
    assert result["final_prefix"].to_list() == ["COMMON PREFIX"] * 2
    assert result["summary_system_prompt"][0] == "SYSTEM summary"


def test_runs_capture_inputs_and_compare_by_generated_id(experiment):
    root, baseline = experiment
    variant = create_variant(root, "B")
    client = BatchClient()
    req_a = render_variant(baseline, variant)
    run_a = run_variant(
        root, req_a, variant, client, label="A", model="test-model", batch_size=1
    )
    (variant / "user_suffix.txt").write_text("VARIANT B")
    req_b = render_variant(baseline, variant)
    run_b = run_variant(
        root, req_b.reverse(), variant, client, label="B", model="test-model"
    )
    assert (run_a / "prompts/user_suffix.txt").read_text() == ""
    assert pl.read_parquet(run_a / "requests.parquet").equals(req_a)
    comparison = compare_runs(run_a, run_b).sort("generation_id")
    assert comparison.height == 2  # duplicated source id must not multiply rows
    assert report_text(comparison["report_A"][0]) == "USER WITH CARDS 0"
    assert report_text(comparison["report_B"][0]) == "USER WITH CARDS 0\n\nVARIANT B"
    assert json.loads((run_b / "run.json").read_text())["status"] == "completed"
    assert client.calls[0][1][0]["prefix"] == "PREFIX 0"


def test_stale_preview_is_rejected_before_any_call(experiment):
    root, baseline = experiment
    variant = create_variant(root, "B")
    requests = render_variant(baseline, variant)
    (variant / "one_stage/medical.txt").write_text("CHANGED AFTER PREVIEW")
    client = BatchClient()
    with pytest.raises(ValueError, match="depuis l'aperçu"):
        run_variant(root, requests, variant, client, label="B", model="test")
    assert not client.calls
    assert not (root / "runs").exists()


def test_failure_retains_request_snapshot_and_does_not_retry(experiment):
    root, baseline = experiment
    variant = create_variant(root, "B")
    client = BatchClient(fail=True)
    with pytest.raises(RuntimeError, match="uncertain"):
        run_variant(
            root,
            render_variant(baseline, variant),
            variant,
            client,
            label="B",
            model="test",
        )
    assert len(client.calls) == 1
    run = next((root / "runs").iterdir())
    assert json.loads((run / "run.json").read_text())["status"] == "failed_or_uncertain"
    assert pl.read_parquet(run / "requests.parquet").height == 2
    assert not (run / "results.parquet").exists()


def test_two_stage_archives_actual_final_user_and_summary_failure(experiment):
    root, baseline = experiment
    variant = create_variant(root, "B")
    client = BatchClient(error_id="1")
    run = run_variant(
        root,
        render_variant(baseline, variant, workflow="two_stage"),
        variant,
        client,
        label="B",
        model="test",
        workflow="two_stage",
    )
    result = pl.read_parquet(run / "results.parquet")
    assert len(client.calls) == 2
    assert len(client.calls[1][1]) == 1  # only successful summary continues
    assert result["final_user_prompt"][0] == client.calls[1][1][0]["user_prompt"]
    assert result["final_user_prompt"][1] is None
    assert (
        json.loads((run / "run.json").read_text())["status"] == "completed_with_errors"
    )


def test_comparison_rejects_different_patient_samples(experiment):
    root, baseline = experiment
    variant = create_variant(root, "B")
    requests = render_variant(baseline, variant)
    a = run_variant(root, requests, variant, BatchClient(), label="A", model="test")
    b = run_variant(root, requests, variant, BatchClient(), label="B", model="test")
    metadata = json.loads((b / "run.json").read_text())
    metadata["baseline_sha256"] = "different sample"
    (b / "run.json").write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="mêmes scénarios"):
        compare_runs(a, b)


@pytest.mark.parametrize("label", ["../escape", "/absolute", "with space", ""])
def test_variant_names_stay_inside_experiment(experiment, label):
    root, _ = experiment
    with pytest.raises(ValueError):
        create_variant(root, label)


def test_empty_system_is_rejected(experiment):
    root, baseline = experiment
    variant = create_variant(root, "B")
    (variant / "one_stage/medical.txt").write_text("  ")
    with pytest.raises(ValueError, match="system_prompt"):
        render_variant(baseline, variant)


@pytest.mark.parametrize(
    "text,expected",
    [
        ('{"CR": "Compte rendu"}', "Compte rendu"),
        ('```json\n{"CR":"Texte"}\n```', "Texte"),
        ("Réponse brute", "Réponse brute"),
        (None, ""),
    ],
)
def test_report_display(text, expected):
    assert report_text(text) == expected


@pytest.mark.parametrize("custom_cards", [False, True])
def test_prepare_selects_explicit_source_and_reuses_frozen_patients(
    tmp_path, monkeypatch, custom_cards
):
    from pipelines.profile_generation import experiments as lab
    from genpatientprofile.sites.aphp.code_cards import CodeCardsRegistry

    if custom_cards and not hasattr(CodeCardsRegistry, "resolve"):
        pytest.skip(
            "Integration des nouvelles fiches : GenPatientProfile >= 0.1.2 requis"
        )

    inputs = tmp_path / "inputs"
    inputs.mkdir()
    source = inputs / "scenarios_chosen.parquet"
    source_frame = pl.DataFrame(
        {
            "racine": ["01M01", "02M01"],
            "agean": [25, 50],
            "duree": [1, 2],
            "mode_entree": ["DOMICILE", "DOMICILE"],
            "mode_sortie": ["DOMICILE", "DOMICILE"],
        }
    )
    source_frame.write_parquet(source)
    source_frame.with_columns(pl.lit(99).alias("agean")).write_parquet(
        inputs / "scenarios_newer.parquet"
    )
    for name in ("bn_pmsi_related_diag_test.csv", "bn_pmsi_procedures_test.csv"):
        (inputs / name).write_text("column\nvalue\n")
    refs = tmp_path / "refs"
    refs.mkdir()
    (refs / "VERSION").write_text("version=2026.1\nrecord=24686300\n")
    calls = []
    options = {}
    if custom_cards:
        bundle = tmp_path / "bundle"
        exact = bundle / "cards_library"
        categories = bundle / "cards_library_categories"
        exact.mkdir(parents=True)
        categories.mkdir()
        (exact / "index.csv").write_text(
            "code,fichier,classe_generation\nI64,I64.md,emissible\n"
        )
        (exact / "I64.md").write_text("Fiche I64")
        (categories / "index.csv").write_text("code,fichier\n")
        (bundle / "codes.csv").write_text("code,code_atih\nI64,I64\n")
        resolution_file = tmp_path / "resolutions.json"
        resolution_file.write_text(
            json.dumps(
                {
                    "format_version": 1,
                    "library_version": "test",
                    "aliases": {},
                    "resolutions": {
                        "I64": {
                            "code": "I64",
                            "statut": "fiche",
                            "codable_mco": True,
                            "fiche": "I64.md",
                        }
                    },
                    "bundle_sha256": {
                        name: lab.file_hash(bundle / name)
                        for name in (
                            "codes.csv",
                            "cards_library/index.csv",
                            "cards_library_categories/index.csv",
                        )
                    },
                }
            )
        )
        options = {
            "code_cards_bundle": bundle,
            "code_card_resolutions": resolution_file,
        }

    class ClinicalPipeline:
        def __init__(self, **kwargs):
            if custom_cards:
                assert kwargs["config"]["data"]["code_card_resolutions"] == str(
                    resolution_file
                )
                assert kwargs["config"]["data"]["cards_library"] == str(exact)

        def check_data(self):
            pass

        def load_data(self):
            return {"profiles": pl.scan_parquet(inputs / "scenarios_newer.parquet")}

        def get_fictive(self, data, n_sejours, seed):
            calls.append(seed)
            df = data["profiles"].collect().head(n_sejours)
            assert df["age2"].to_list() == [25]
            return df.with_columns(pl.lit("fixed-uuid").alias("generation_id"))

        def get_scenario(self, clinical):
            return clinical.with_columns(
                pl.lit("frozen user with cards").alias("user_prompt")
            )

    monkeypatch.setattr(lab, "APHPPipeline", ClinicalPipeline)
    directory = tmp_path / "experiment"
    first = lab.prepare_experiment(directory, source, refs, n=1, seed=7, **options)
    second = lab.prepare_experiment(directory, source, refs, n=1, seed=7, **options)
    assert first.equals(second)
    assert calls == [7]
    assert first["source_row_id"].to_list() == [0]
    with pytest.raises(ValueError, match="paramètres ou les données"):
        lab.prepare_experiment(directory, source, refs, n=1, seed=8, **options)
    assert calls == [7]
    if custom_cards:
        identity = json.loads((directory / "experiment.json").read_text())["identity"]
        assert identity["code_cards"]["version"] == "test"
        assert identity["code_cards"]["resolutions_sha256"] == lab.file_hash(
            resolution_file
        )
        (exact / "I64.md").write_text("Fiche modifiée")
        with pytest.raises(ValueError, match="paramètres ou les données"):
            lab.prepare_experiment(directory, source, refs, n=1, seed=7, **options)
        (exact / "I64.md").write_text("Fiche I64")
    baseline_file = directory / "baseline.parquet"
    first.with_columns(pl.lit("tampered").alias("user_prompt")).write_parquet(
        baseline_file
    )
    with pytest.raises(ValueError, match="Fichier figé modifié"):
        lab.prepare_experiment(directory, source, refs, n=1, seed=7, **options)


def test_prepare_refuses_different_referential_release(tmp_path):
    from pipelines.profile_generation.experiments import prepare_experiment

    refs = tmp_path / "refs"
    refs.mkdir()
    (refs / "VERSION").write_text("version=2026.2\nrecord=other\n")
    with pytest.raises(ValueError, match="Référentiels Zenodo attendus"):
        prepare_experiment(
            tmp_path / "experiment", tmp_path / "not-needed.parquet", refs
        )


def test_custom_resolutions_need_a_bundle(tmp_path):
    refs = tmp_path / "refs"
    refs.mkdir()
    (refs / "VERSION").write_text("version=2026.1\n")
    from pipelines.profile_generation.experiments import prepare_experiment

    with pytest.raises(ValueError, match="code_cards_bundle est requis"):
        prepare_experiment(
            tmp_path / "exp",
            tmp_path / "source",
            refs,
            code_card_resolutions=tmp_path / "export.json",
        )
