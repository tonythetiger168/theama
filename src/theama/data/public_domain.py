# SPDX-License-Identifier: Apache-2.0
"""CC0 / public-domain video lane (Tony's decision, 2026-12-18).

Real-data training stays blocked until the full training-rights verifier
(PR #20) lands on main, with ONE exception: a manifest built here, where every
asset comes from Wikimedia Commons or the Internet Archive, carries a CC0-1.0,
PDM-1.0 or Commons public-domain licence read from the source's own metadata,
and is bound to its file by SHA-1. Anything else is refused.

Flow::

    candidates (source API metadata) -> license allowlist -> download
      -> SHA-1 + size check against the source's own hash -> manifest.jsonl
    manifest.jsonl -> verify_public_domain_manifest (re-checks licence evidence
      and re-hashes every file) -> av cache bound to the verified files
      (verify_cache_bound_to_manifest) -> Theama-MAGI trainer

Fail closed: a single bad row rejects the whole manifest. Rows with any
Commons ``Restrictions`` (personality rights, trademarks, ...) or ``NonFree``
flag are skipped at search time.

Not covered (say so in reports): the licence a source *states* can still be
wrong (mis-tagged uploads); the cache check binds rows to media files but does
not prove the latent tensors were produced from them (no immutable-cache
signature yet).
"""

from __future__ import annotations

import hashlib
import html
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass, field
from pathlib import Path

RIGHTS_LANE = "public-domain-v1"
SOURCES = ("wikimedia-commons", "internet-archive")
LICENSE_IDS = ("CC0-1.0", "PDM-1.0", "PD-commons")

_URL_TO_ID = {
    "creativecommons.org/publicdomain/zero/1.0": "CC0-1.0",
    "creativecommons.org/publicdomain/mark/1.0": "PDM-1.0",
}
# Commons extmetadata "License" machine codes accepted (no URL for plain "pd").
_COMMONS_CODE_TO_ID = {"cc0": "CC0-1.0", "pdm": "PDM-1.0", "pd": "PD-commons"}
VIDEO_EXTS = (".webm", ".ogv", ".mp4", ".mpeg4", ".mov")
USER_AGENT = "theama-public-domain-dataset/1.0 (research; contact via repository)"

COMMONS_API = "https://commons.wikimedia.org/w/api.php"
IA_SEARCH = "https://archive.org/advancedsearch.php"
IA_METADATA = "https://archive.org/metadata/"


class PublicDomainError(ValueError):
    """A row/asset failed the public-domain lane checks."""


class SourceAPIError(RuntimeError):
    """The source API refused or errored (rate limit, server error) after retries."""


# Internet Archive licences are whatever the uploader typed. Community upload
# buckets are where the 2026-12-19 run found CC0/PDM-tagged EA game footage
# and an MTV clip, so they are excluded outright.
IA_COMMUNITY_COLLECTIONS = frozenset({
    "opensource_movies", "opensource", "community", "communityvideo", "opensource_media",
    "test_collection",
    # 2026-12-30 run: YouTube/social-media mirrors and fringe-media buckets
    # carried Fox Business, Ruptly, Infowars and re-uploaded shows tagged PDM.
    "mirrortube", "social-media-video", "offcenter", "fringe",
})
# Heuristic denylist for obviously commercial material mis-tagged as CC0/PD
# (both sources). A match rejects the asset; it does not prove the rest clean.
COMMERCIAL_PATTERNS = re.compile(
    r"\b(mtv|nfl|nba|fifa|madden|ea sports|nintendo|playstation|xbox|ps[345]|gameplay|"
    r"let'?s play|walkthrough|trailer|official (music )?video|vevo|netflix|hbo|disney|"
    r"marvel|warner bros|universal pictures|paramount|sony pictures|full episode|"
    r"episode \d+|season \d+|full movie|dvdrip|bluray|webrip|hdtv|x264|"
    r"youtube|fox (news|business)|ruptly|infowars|cnn|msnbc|bbc news|rt news|"
    r"sky news|al jazeera)\b",
    re.IGNORECASE,
)


def commercial_match(*texts: str) -> str | None:
    for t in texts:
        m = COMMERCIAL_PATTERNS.search(t or "")
        if m:
            return m.group(0)
    return None


def ia_policy_reject(collections: list[str], title: str, credit: str = "",
                     subjects: str = "") -> str | None:
    cols = {str(c).lower() for c in collections}
    if not cols:
        return "ia_no_collection"
    if cols & IA_COMMUNITY_COLLECTIONS or any(c.startswith("fav-") for c in cols):
        return "ia_community_upload"
    if commercial_match(title, credit, subjects):
        return "looks_commercial"
    return None


@dataclass
class PDAsset:
    asset_id: str
    source: str
    page_url: str
    file_url: str
    license: str
    license_evidence: str
    sha1: str
    size: int
    title: str
    credit: str = ""
    description: str = ""
    mime: str = ""
    extra: dict = field(default_factory=dict)


# ---- licence evidence ---------------------------------------------------------


def normalize_license_url(url: str) -> str:
    u = url.strip().lower()
    u = re.sub(r"^https?://", "", u)
    u = re.sub(r"^www\.", "", u)
    u = re.sub(r"/(deed|legalcode)(\.[a-z_-]+)?/?$", "", u)
    return u.rstrip("/")


def license_from_url(url: str) -> str | None:
    return _URL_TO_ID.get(normalize_license_url(url)) if url else None


def license_from_evidence(source: str, evidence: str) -> str | None:
    """Recompute the licence id from the stored raw evidence string."""
    if source == "internet-archive":
        return license_from_url(evidence)
    if source == "wikimedia-commons":
        try:
            ev = json.loads(evidence)
        except (TypeError, json.JSONDecodeError):
            return None
        if ev.get("restrictions") or ev.get("nonfree"):
            return None
        by_url = license_from_url(ev.get("url", ""))
        by_code = _COMMONS_CODE_TO_ID.get(str(ev.get("code", "")).strip().lower())
        if by_url and by_code and by_url != by_code:
            return None  # contradictory metadata: refuse
        return by_url or by_code
    return None


def _meta(ext: dict, key: str) -> str:
    v = ext.get(key, {})
    v = v.get("value", "") if isinstance(v, dict) else v
    return str(v or "").strip()


def _strip_html(s: str) -> str:
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", s or ""))).strip()


# ---- source parsers -----------------------------------------------------------


def parse_commons_page(page: dict) -> tuple[PDAsset | None, str]:
    """Commons API page (prop=imageinfo with extmetadata) -> (asset, reason)."""
    infos = page.get("imageinfo") or []
    if not infos:
        return None, "no_imageinfo"
    info = infos[0]
    mime = str(info.get("mime", ""))
    if not mime.startswith("video/"):
        return None, "not_video"
    ext = info.get("extmetadata") or {}
    evidence = {
        "code": _meta(ext, "License"),
        "short": _meta(ext, "LicenseShortName"),
        "url": _meta(ext, "LicenseUrl"),
        "restrictions": _meta(ext, "Restrictions"),
        "nonfree": _meta(ext, "NonFree").lower() in ("true", "1", "yes"),
    }
    ev_str = json.dumps(evidence, sort_keys=True)
    lic = license_from_evidence("wikimedia-commons", ev_str)
    if lic is None:
        return None, "license_not_allowed"
    sha1 = str(info.get("sha1", "")).lower()
    if not re.fullmatch(r"[0-9a-f]{40}", sha1):
        return None, "no_sha1"
    title = str(page.get("title", "")).removeprefix("File:")
    if commercial_match(title, _meta(ext, "ObjectName"), _meta(ext, "Artist")):
        return None, "looks_commercial"
    return PDAsset(
        asset_id=f"commons:{page.get('pageid', title)}",
        source="wikimedia-commons",
        page_url=str(info.get("descriptionurl", "")),
        file_url=str(info.get("url", "")),
        license=lic,
        license_evidence=ev_str,
        sha1=sha1,
        size=int(info.get("size", 0)),
        title=_strip_html(_meta(ext, "ObjectName")) or Path(title).stem.replace("_", " "),
        credit=_strip_html(_meta(ext, "Artist") or _meta(ext, "Credit")),
        description=_strip_html(_meta(ext, "ImageDescription")),
        mime=mime,
    ), "ok"


def parse_ia_item(meta: dict) -> tuple[PDAsset | None, str]:
    """Internet Archive /metadata/<id> JSON -> one asset (smallest video file)."""
    md = meta.get("metadata") or {}
    ident = str(md.get("identifier", ""))
    lic_url = md.get("licenseurl", "")
    if isinstance(lic_url, list):
        if len(set(lic_url)) != 1:
            return None, "license_ambiguous"
        lic_url = lic_url[0]
    lic = license_from_url(str(lic_url))
    if lic is None:
        return None, "license_not_allowed"
    vids = [
        f for f in meta.get("files") or []
        if str(f.get("name", "")).lower().endswith(VIDEO_EXTS)
        and re.fullmatch(r"[0-9a-f]{40}", str(f.get("sha1", "")).lower())
    ]
    if not ident or not vids:
        return None, "no_video_file"
    f = min(vids, key=lambda x: int(x.get("size", 0) or 0))

    def _first(v):
        return str(v[0] if isinstance(v, list) and v else v or "")

    cols = md.get("collection") or []
    cols = [str(c) for c in (cols if isinstance(cols, list) else [cols])]
    subjects = md.get("subject") or ""
    subjects = " ".join(subjects) if isinstance(subjects, list) else str(subjects)
    why = ia_policy_reject(cols, _first(md.get("title")), _first(md.get("creator")), subjects)
    if why:
        return None, why
    name = str(f["name"])
    return PDAsset(
        asset_id=f"ia:{ident}/{name}",
        source="internet-archive",
        page_url=f"https://archive.org/details/{ident}",
        file_url=f"https://archive.org/download/{ident}/{urllib.parse.quote(name)}",
        license=lic,
        license_evidence=str(lic_url),
        sha1=str(f["sha1"]).lower(),
        size=int(f.get("size", 0) or 0),
        title=_strip_html(_first(md.get("title"))) or ident,
        credit=_strip_html(_first(md.get("creator"))),
        description=_strip_html(_first(md.get("description")))[:2000],
        mime=str(f.get("format", "")),
        extra={"collections": cols},
    ), "ok"


# ---- network (injectable for tests) -------------------------------------------


RETRY_STATUS = (429, 500, 502, 503, 504)


class _MediaWikiRetry(Exception):
    pass


def _retry_delay(attempt: int, retry_after: str | None, base: float) -> float:
    try:
        if retry_after is not None:
            return min(120.0, max(0.0, float(retry_after)))
    except ValueError:
        pass
    return min(120.0, base * (2 ** attempt))


def with_retries(fn: Callable[[], object], *, tries: int = 6, base: float = 2.0,
                 sleep: Callable[[float], None] = time.sleep):
    """Run ``fn``; back off on HTTP 429/5xx and MediaWiki ratelimit/maxlag errors."""
    for attempt in range(tries):
        try:
            return fn()
        except urllib.error.HTTPError as e:
            if e.code not in RETRY_STATUS or attempt == tries - 1:
                raise SourceAPIError(f"HTTP {e.code} after {attempt + 1} tries: {e.url}") from e
            ra = e.headers.get("Retry-After") if e.headers else None
            sleep(_retry_delay(attempt, ra, base))
        except _MediaWikiRetry as e:
            if attempt == tries - 1:
                raise SourceAPIError(f"API error {e} after {tries} tries") from e
            sleep(_retry_delay(attempt, None, base))
    raise AssertionError("unreachable")


# MediaWiki error codes that mean "try again later" (CirrusSearch answers
# cirrussearch-too-busy-error under load; seen on every query from RunPod
# on 2026-12-30).
RETRY_API_CODES = frozenset({"ratelimited", "maxlag", "readonly",
                             "cirrussearch-too-busy-error"})


def check_api_payload(data: dict) -> dict:
    """Raise on a MediaWiki ``error`` payload (HTTP 200 with an error body)."""
    err = data.get("error") if isinstance(data, dict) else None
    if err:
        code = str(err.get("code", "")) if isinstance(err, dict) else str(err)
        if code in RETRY_API_CODES:
            raise _MediaWikiRetry(code)
        raise SourceAPIError(f"API error: {code}")
    return data


def http_get_json(url: str, timeout: float = 60.0) -> dict:
    def once():
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return check_api_payload(json.loads(resp.read().decode("utf-8")))

    return with_retries(once)


def commons_search_url(query: str, limit: int = 50, cont: dict | None = None) -> str:
    params = {
        "action": "query", "format": "json", "generator": "search",
        "gsrsearch": f"filetype:video {query}".strip(), "gsrnamespace": 6,
        "gsrlimit": min(limit, 50), "prop": "imageinfo", "maxlag": 5,
        "iiprop": "url|size|mime|sha1|extmetadata",
        "iiextmetadatafilter": "License|LicenseShortName|LicenseUrl|Restrictions|NonFree|"
                               "Artist|Credit|ImageDescription|ObjectName",
    }
    params.update(cont or {})
    return f"{COMMONS_API}?{urllib.parse.urlencode(params)}"


def ia_search_url(query: str, rows: int = 50, page: int = 1) -> str:
    lic = " OR ".join(f'licenseurl:"http://{u}/"' for u in _URL_TO_ID)
    q = f"mediatype:movies AND ({lic})" + (f" AND ({query})" if query else "")
    params = [("q", q), ("fl[]", "identifier"), ("rows", rows), ("page", page),
              ("output", "json")]
    return f"{IA_SEARCH}?{urllib.parse.urlencode(params)}"


def search_commons(query: str, limit: int, get_json: Callable[[str], dict] = http_get_json):
    """Yield ``(asset|None, reason, raw_title)`` until ``limit`` assets accepted."""
    cont, accepted = None, 0
    while accepted < limit:
        data = get_json(commons_search_url(query, 50, cont))
        for page in (data.get("query", {}).get("pages") or {}).values():
            asset, reason = parse_commons_page(page)
            yield asset, reason, page.get("title", "")
            accepted += asset is not None
            if accepted >= limit:
                return
        cont = data.get("continue")
        if not cont:
            return


def search_ia(query: str, limit: int, get_json: Callable[[str], dict] = http_get_json):
    page, accepted = 1, 0
    while accepted < limit:
        docs = get_json(ia_search_url(query, 50, page)).get("response", {}).get("docs") or []
        if not docs:
            return
        for doc in docs:
            ident = doc.get("identifier")
            try:
                meta = get_json(IA_METADATA + urllib.parse.quote(ident))
            except SourceAPIError as e:
                yield None, f"metadata_error:{str(e)[:40]}", ident
                continue
            asset, reason = parse_ia_item(meta)
            yield asset, reason, ident
            accepted += asset is not None
            if accepted >= limit:
                return
        page += 1


# ---- download + manifest -------------------------------------------------------


def sha1_file(path: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def _default_opener(url: str):
    return urllib.request.urlopen(
        urllib.request.Request(url, headers={"User-Agent": USER_AGENT}), timeout=120
    )


def _probe_has_audio(path: Path) -> bool:
    from theama.data.decode import probe_media

    return probe_media(path).has_audio


def download_asset(asset: PDAsset, out_dir: str | Path, opener=_default_opener,
                   sleep: Callable[[float], None] = time.sleep,
                   require_audio: bool = False,
                   has_audio: Callable[[Path], bool] = _probe_has_audio) -> Path:
    """Download and verify size + SHA-1 against the source's own metadata.

    ``require_audio`` rejects (and deletes) files without an audio stream: the
    A/V encoder cannot use silent clips (5 of 18 on 2026-12-30).
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = Path(urllib.parse.urlparse(asset.file_url).path).suffix.lower() or ".bin"
    dest = out_dir / f"{asset.source}_{asset.sha1[:16]}{suffix}"
    if dest.exists() and sha1_file(dest) == asset.sha1:
        _check_audio(dest, asset, require_audio, has_audio)
        return dest
    tmp = dest.with_suffix(dest.suffix + ".part")

    def fetch():
        h = hashlib.sha1()
        size = 0
        with opener(asset.file_url) as resp, open(tmp, "wb") as fh:
            for block in iter(lambda: resp.read(1 << 20), b""):
                h.update(block)
                size += len(block)
                fh.write(block)
        return h, size

    h, size = with_retries(fetch, sleep=sleep)
    if h.hexdigest() != asset.sha1 or (asset.size and size != asset.size):
        tmp.unlink(missing_ok=True)
        raise PublicDomainError(f"hash/size mismatch for {asset.asset_id}")
    tmp.replace(dest)
    _check_audio(dest, asset, require_audio, has_audio)
    return dest


def _check_audio(dest: Path, asset: PDAsset, require: bool,
                 has_audio: Callable[[Path], bool]) -> None:
    if require and not has_audio(dest):
        dest.unlink(missing_ok=True)
        raise PublicDomainError(f"no audio stream in {asset.asset_id}")


def caption_for(asset: PDAsset) -> str:
    """Placeholder caption from source metadata (run the annotator for real ones)."""
    first = re.split(r"(?<=[.!?])\s", asset.description, maxsplit=1)[0] if asset.description else ""
    text = asset.title if not first or first.lower() == asset.title.lower() else f"{asset.title}. {first}"
    return text[:300] or asset.asset_id


def manifest_row(asset: PDAsset, path: Path, base_dir: Path) -> dict:
    rel = str(path.relative_to(base_dir)) if path.is_relative_to(base_dir) else str(path)
    return {
        "video": rel, "audio": rel, "caption": caption_for(asset), "source": asset.source,
        "rights_lane": RIGHTS_LANE, "license": asset.license,
        "license_evidence": asset.license_evidence, "sha1": asset.sha1,
        "asset_id": asset.asset_id, "page_url": asset.page_url, "file_url": asset.file_url,
        "credit": asset.credit, "title": asset.title,
        **({"collections": asset.extra["collections"]} if "collections" in asset.extra else {}),
    }


def write_jsonl(rows: Iterable[dict], path: str | Path) -> int:
    n = 0
    with open(path, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    return n


def asset_to_json(asset: PDAsset) -> dict:
    return asdict(asset)


# ---- verification (training gate) ----------------------------------------------


@dataclass
class PDVerifyReport:
    manifest: str
    rows: int
    files: dict[str, str]  # resolved path -> sha1
    licenses: dict[str, int]
    sources: dict[str, int]

    def summary(self) -> dict:
        return {"manifest": self.manifest, "rows": self.rows, "licenses": self.licenses,
                "sources": self.sources, "rights_lane": RIGHTS_LANE}


def verify_public_domain_manifest(manifest_path: str | Path) -> PDVerifyReport:
    """Re-check every row; raise :class:`PublicDomainError` on the first problem."""
    from theama.data.dataset import check_source

    manifest_path = Path(manifest_path)
    base = manifest_path.parent
    files: dict[str, str] = {}
    licenses: dict[str, int] = {}
    sources: dict[str, int] = {}
    seen: set[str] = set()
    lines = [ln for ln in manifest_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if not lines:
        raise PublicDomainError("empty manifest")
    for i, line in enumerate(lines, 1):
        try:
            row = json.loads(line)
        except json.JSONDecodeError as e:
            raise PublicDomainError(f"row {i}: not JSON") from e

        def bad(msg, _i=i):
            raise PublicDomainError(f"row {_i}: {msg}")

        if row.get("rights_lane") != RIGHTS_LANE:
            bad("rights_lane missing or not public-domain-v1")
        src = row.get("source")
        if src not in SOURCES:
            bad(f"source {src!r} not in {SOURCES}")
        check_source(src)
        lic = row.get("license")
        if lic not in LICENSE_IDS:
            bad(f"license {lic!r} not allowed")
        if license_from_evidence(src, row.get("license_evidence", "")) != lic:
            bad("licence evidence does not support the stated licence")
        if src == "internet-archive":
            cols = row.get("collections")
            if not isinstance(cols, list):
                bad("internet-archive row without collections (rebuild the manifest)")
            why = ia_policy_reject(cols, row.get("title", ""), row.get("credit", ""))
            if why:
                bad(f"internet-archive policy: {why}")
        hit = commercial_match(row.get("title", ""), row.get("caption", ""))
        if hit:
            bad(f"looks commercial ({hit!r})")
        sha1 = str(row.get("sha1", "")).lower()
        if not re.fullmatch(r"[0-9a-f]{40}", sha1):
            bad("missing sha1")
        if sha1 in seen:
            bad("duplicate asset")
        seen.add(sha1)
        for key in ("video", "audio"):
            p = Path(row.get(key, ""))
            p = (p if p.is_absolute() else base / p).resolve()
            if not p.is_file():
                bad(f"{key} file missing: {p}")
            if str(p) not in files:
                got = sha1_file(p)
                if got != sha1:
                    bad(f"{key} sha1 mismatch ({got} != {sha1})")
                files[str(p)] = got
            elif files[str(p)] != sha1:
                bad(f"{key} file reused with a different sha1")
        licenses[lic] = licenses.get(lic, 0) + 1
        sources[src] = sources.get(src, 0) + 1
    return PDVerifyReport(str(manifest_path), len(lines), files, licenses, sources)


def verify_cache_bound_to_manifest(av_cache_dir: str | Path, report: PDVerifyReport) -> int:
    """Every encoded row of the AV cache must point at verified public-domain files.

    Returns the number of bound rows. Raises if any encoded row points
    elsewhere or the cache has no encoded rows.
    """
    from theama.data.av_latent_cache import MANIFEST_NAME

    path = Path(av_cache_dir) / MANIFEST_NAME
    if not path.is_file():
        raise PublicDomainError(f"AV cache manifest missing: {path}")
    bound = 0
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if "video_latent" not in row or row.get("error"):
            continue
        for key in ("video", "audio"):
            p = str(Path(row.get(key, "")).resolve())
            if p not in report.files:
                raise PublicDomainError(
                    f"cache row {row.get('index')} {key} is not a verified public-domain file: {p}"
                )
        bound += 1
    if not bound:
        raise PublicDomainError("AV cache has no encoded rows")
    return bound
