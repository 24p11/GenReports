from pathlib import Path

import yaml

import referentials_cli


def test_download_uses_configured_destination(tmp_path, monkeypatch):
    config = tmp_path / "servers.yaml"
    destination = tmp_path / "configured"
    config.write_text(
        yaml.safe_dump(
            {
                "pipelines": {
                    "profile_generation": {
                        "data": {"referentials": str(destination)}
                    }
                }
            }
        )
    )
    calls = []
    monkeypatch.setattr(
        referentials_cli,
        "download_referentials",
        lambda path, version=None, zenodo_record=None, overwrite=False: calls.append(
            (Path(path), version, zenodo_record, overwrite)
        )
        or "2026.1",
    )
    referentials_cli.download_referentials_main(["--config", str(config)])
    assert calls == [(destination, None, "24686300", False)]


def test_download_explicit_destination_takes_precedence(tmp_path, monkeypatch):
    destination = tmp_path / "explicit"
    calls = []
    monkeypatch.setattr(
        referentials_cli,
        "download_referentials",
        lambda path, version=None, zenodo_record=None, overwrite=False: calls.append(
            (Path(path), version, zenodo_record, overwrite)
        )
        or "2026.1",
    )
    referentials_cli.download_referentials_main(
        [
            "--destination",
            str(destination),
            "--version",
            "2026.1",
            "--zenodo-record",
            "999",
            "--overwrite",
        ]
    )
    assert calls == [(destination, "2026.1", "999", True)]

def test_download_uses_default_destination_without_config(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    calls = []
    monkeypatch.setattr(
        referentials_cli,
        "download_referentials",
        lambda path, version=None, zenodo_record=None, overwrite=False: calls.append(
            (Path(path), version, zenodo_record, overwrite)
        )
        or "2026.1",
    )

    referentials_cli.download_referentials_main([])

    assert calls == [
        (Path("data/profile_generation/referentials"), None, "24686300", False)
    ]
