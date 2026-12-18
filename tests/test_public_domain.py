# SPDX-License-Identifier: Apache-2.0
"""CC0 / public-domain rights lane (Tony's decision 2026-12-18)."""

import hashlib
import importlib.util
import io
import json
from pathlib import Path

import pytest

from theama.data import public_domain as pd
from theama.data.av_latent_cache import MANIFEST_NAME

ROOT = Path(__file__).resolve().parents[1]


def _sha1(b: bytes) -> str:
    return hashlib.sha1(b).hexdigest()


def _commons_page(code="cc0", url="https://creativecommons.org/publicdomain/zero/1.0/deed.en",
                  restrictions="", nonfree="", mime="video/webm", data=b"vid", pageid=1):
    return {
        "pageid": pageid, "title": "File:Sea_waves.webm",
        "imageinfo": [{
            "url": f"https://upload.wikimedia.org/x/Sea_waves_{pageid}.webm",
            "descriptionurl": "https://commons.wikimedia.org/wiki/File:Sea_waves.webm",
            "size": len(data), "mime": mime, "sha1": _sha1(data),
            "extmetadata": {
                "License": {"value": code}, "LicenseShortName": {"value": code.upper()},
                "LicenseUrl": {"value": url}, "Restrictions": {"value": restrictions},
                "NonFree": {"value": nonfree}, "Artist": {"value": "<a href='#'>Someone</a>"},
                "ImageDescription": {"value": "Waves hit rocks. Filmed at dawn."},
            },
        }],
    }


# ---- licence parsing -----------------------------------------------------------


def test_license_urls_normalise_to_allowlist_only():
    assert pd.license_from_url("http://creativecommons.org/publicdomain/zero/1.0/") == "CC0-1.0"
    assert pd.license_from_url("https://www.creativecommons.org/publicdomain/mark/1.0/deed.de") == "PDM-1.0"
    for bad in ("https://creativecommons.org/licenses/by/4.0/", "", "publicdomain",
                "https://evil.example/creativecommons.org/publicdomain/zero/1.0/"):
        assert pd.license_from_url(bad) is None


def test_commons_accepts_cc0_and_pd():
    a, why = pd.parse_commons_page(_commons_page())
    assert why == "ok" and a.license == "CC0-1.0" and a.credit == "Someone"
    a, why = pd.parse_commons_page(_commons_page(code="pd", url=""))
    assert why == "ok" and a.license == "PD-commons"
    assert pd.caption_for(a) == "Sea waves. Waves hit rocks."


@pytest.mark.parametrize("kw,reason", [
    ({"code": "cc-by-sa-4.0", "url": "https://creativecommons.org/licenses/by-sa/4.0/"},
     "license_not_allowed"),
    ({"restrictions": "personality"}, "license_not_allowed"),
    ({"nonfree": "true"}, "license_not_allowed"),
    ({"code": "pd", "url": "https://creativecommons.org/publicdomain/zero/1.0/"},
     "license_not_allowed"),  # contradictory code vs url
    ({"mime": "image/png"}, "not_video"),
])
def test_commons_rejects(kw, reason):
    a, why = pd.parse_commons_page(_commons_page(**kw))
    assert a is None and why == reason


def _ia_meta(lic="http://creativecommons.org/publicdomain/mark/1.0/"):
    return {
        "metadata": {"identifier": "old_film", "title": "Old film", "licenseurl": lic,
                     "creator": ["Studio"]},
        "files": [
            {"name": "old film.mp4", "size": "300", "sha1": _sha1(b"a")},
            {"name": "old film.ogv", "size": "100", "sha1": _sha1(b"b")},
            {"name": "old film.jpg", "size": "1", "sha1": _sha1(b"c")},
        ],
    }


def test_ia_picks_smallest_video_and_checks_licence():
    a, why = pd.parse_ia_item(_ia_meta())
    assert why == "ok" and a.license == "PDM-1.0" and a.file_url.endswith("old%20film.ogv")
    assert pd.parse_ia_item(_ia_meta("http://creativecommons.org/licenses/by/3.0/"))[0] is None
    two = ["http://creativecommons.org/publicdomain/mark/1.0/",
           "http://creativecommons.org/licenses/by/3.0/"]
    assert pd.parse_ia_item(_ia_meta(two)) == (None, "license_ambiguous")


def test_search_commons_paginates_and_stops_at_limit():
    pages = [
        {"query": {"pages": {"1": _commons_page(pageid=1),
                             "2": _commons_page(code="cc-by-4.0", url="", pageid=2)}},
         "continue": {"gsroffset": 2, "continue": "-||"}},
        {"query": {"pages": {"3": _commons_page(pageid=3), "4": _commons_page(pageid=4)}}},
    ]
    calls = []

    def get_json(url):
        calls.append(url)
        return pages[len(calls) - 1]

    out = list(pd.search_commons("sea", 2, get_json))
    assert [r for _, r, _ in out] == ["ok", "license_not_allowed", "ok"]
    assert "gsroffset=2" in calls[1] and "filetype%3Avideo+sea" in calls[0]


# ---- download + manifest + verify -------------------------------------------------


class _Resp(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()


def _build_manifest(tmp_path, blobs=(b"clip-one", b"clip-two")):
    rows = []
    for i, data in enumerate(blobs):
        asset, _ = pd.parse_commons_page(_commons_page(data=data, pageid=i + 1))
        path = pd.download_asset(asset, tmp_path / "media", opener=lambda u, d=data: _Resp(d))
        rows.append(pd.manifest_row(asset, path.resolve(), tmp_path.resolve()))
    m = tmp_path / "manifest.jsonl"
    pd.write_jsonl(rows, m)
    return m, rows


def test_download_verifies_hash(tmp_path):
    asset, _ = pd.parse_commons_page(_commons_page(data=b"good"))
    with pytest.raises(pd.PublicDomainError, match="mismatch"):
        pd.download_asset(asset, tmp_path, opener=lambda u: _Resp(b"evil"))
    assert not list(tmp_path.iterdir())
    p = pd.download_asset(asset, tmp_path, opener=lambda u: _Resp(b"good"))
    assert pd.sha1_file(p) == asset.sha1


def test_manifest_loads_in_dataset_and_verifies(tmp_path):
    from theama.data.dataset import load_manifest

    m, rows = _build_manifest(tmp_path)
    assert not rows[0]["video"].startswith("/")  # relative to the manifest
    rep = load_manifest(m)
    assert len(rep.samples) == 2
    report = pd.verify_public_domain_manifest(m)
    assert report.rows == 2 and report.licenses == {"CC0-1.0": 2}


@pytest.mark.parametrize("mutate,msg", [
    (lambda r: r.update(license="CC-BY-4.0"), "not allowed"),
    (lambda r: r.update(license="PDM-1.0"), "evidence"),
    (lambda r: r.update(rights_lane="owned"), "rights_lane"),
    (lambda r: r.update(source="pexels"), "source"),
    (lambda r: r.update(license_evidence=json.dumps(
        {"code": "cc0", "url": "", "restrictions": "trademarked", "nonfree": False})), "evidence"),
    (lambda r: r.update(sha1="0" * 40), "sha1 mismatch"),
    (lambda r: r.update(video="media/missing.webm"), "missing"),
])
def test_verify_rejects_tampered_rows(tmp_path, mutate, msg):
    m, rows = _build_manifest(tmp_path)
    mutate(rows[1])
    pd.write_jsonl(rows, m)
    with pytest.raises(pd.PublicDomainError, match=msg):
        pd.verify_public_domain_manifest(m)


def test_verify_rejects_swapped_file_and_duplicates(tmp_path):
    m, rows = _build_manifest(tmp_path)
    (tmp_path / rows[0]["video"]).write_bytes(b"replaced later")
    with pytest.raises(pd.PublicDomainError, match="sha1 mismatch"):
        pd.verify_public_domain_manifest(m)
    m, rows = _build_manifest(tmp_path / "b")
    pd.write_jsonl([rows[0], rows[0]], m)
    with pytest.raises(pd.PublicDomainError, match="duplicate"):
        pd.verify_public_domain_manifest(m)
    (tmp_path / "empty.jsonl").write_text("")
    with pytest.raises(pd.PublicDomainError, match="empty"):
        pd.verify_public_domain_manifest(tmp_path / "empty.jsonl")


def _cache(tmp_path, video_paths):
    d = tmp_path / "av"
    d.mkdir(parents=True)
    rows = [{"index": i, "caption": "c", "source": "wikimedia-commons", "video": str(v),
             "audio": str(v), "video_latent": "v.pt", "audio_latent": "a.pt"}
            for i, v in enumerate(video_paths)]
    rows.append({"index": 99, "video": "/elsewhere.mp4", "audio": "/elsewhere.mp4",
                 "error": "decode failed"})  # failed rows are ignored
    pd.write_jsonl(rows, d / MANIFEST_NAME)
    return d


def test_cache_must_point_at_verified_files(tmp_path):
    m, rows = _build_manifest(tmp_path)
    report = pd.verify_public_domain_manifest(m)
    good = [tmp_path / r["video"] for r in rows]
    assert pd.verify_cache_bound_to_manifest(_cache(tmp_path, good), report) == 2
    other = tmp_path / "other.mp4"
    other.write_bytes(b"x")
    with pytest.raises(pd.PublicDomainError, match="not a verified"):
        pd.verify_cache_bound_to_manifest(_cache(tmp_path / "o", [good[0], other]), report)


# ---- trainer CLI gate -------------------------------------------------------------


def _cli():
    spec = importlib.util.spec_from_file_location(
        "train_theama_magi_pd", ROOT / "scripts" / "train_theama_magi.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_trainer_refuses_bad_public_domain_manifest_before_loading(tmp_path, monkeypatch):
    mod = _cli()
    import theama.data.joint_latent_loader as jl

    def boom(*a, **k):
        raise AssertionError("must not load or build before the rights check passes")

    monkeypatch.setattr(jl, "load_joint_latent_records", boom)
    monkeypatch.setattr(mod, "_build", boom)
    m, rows = _build_manifest(tmp_path)
    rows[0]["license"] = "CC-BY-4.0"
    pd.write_jsonl(rows, m)
    cache = _cache(tmp_path, [tmp_path / r["video"] for r in rows])
    with pytest.raises(SystemExit, match="public-domain lane refused"):
        mod.main(["--out", str(tmp_path / "r"), "--av-cache", str(cache), "--text-cache", "t",
                  "--public-domain-manifest", str(m)])
    assert not (tmp_path / "r").exists()
    with pytest.raises(SystemExit, match="same file"):
        mod.main(["--out", str(tmp_path / "r"), "--av-cache", str(cache), "--text-cache", "t",
                  "--public-domain-manifest", str(m), "--manifest", str(tmp_path / "x.jsonl")])


def test_trainer_passes_gate_with_verified_manifest_and_bound_cache(tmp_path, monkeypatch):
    mod = _cli()
    import theama.data.joint_latent_loader as jl

    class Reached(Exception):
        pass

    seen = {}

    def fake_load(av, text, texts=None):
        seen["texts"] = texts
        raise Reached

    monkeypatch.setattr(jl, "load_joint_latent_records", fake_load)
    m, rows = _build_manifest(tmp_path)
    cache = _cache(tmp_path, [tmp_path / r["video"] for r in rows])
    with pytest.raises(Reached):
        mod.main(["--out", str(tmp_path / "r"), "--av-cache", str(cache), "--text-cache", "t",
                  "--public-domain-manifest", str(m)])
    audit = json.loads((tmp_path / "r" / "rights_audit.json").read_text())
    assert audit["rights_lane"] == "public-domain-v1" and audit["bound_rows"] == 2
    assert len(seen["texts"]) == 2  # captions cross-checked against the PD manifest


def test_builder_cli_verify(tmp_path, capsys):
    spec = importlib.util.spec_from_file_location(
        "build_pd", ROOT / "scripts" / "build_public_domain_manifest.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    m, rows = _build_manifest(tmp_path)
    assert mod.main(["verify", "--manifest", str(m)]) == 0
    assert "PUBLIC_DOMAIN_MANIFEST_OK" in capsys.readouterr().out
    rows[0]["license_evidence"] = "{}"
    pd.write_jsonl(rows, m)
    assert mod.main(["verify", "--manifest", str(m)]) == 2
