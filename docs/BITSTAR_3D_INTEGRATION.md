# Shared 3D integration (opt-in development)

Optional external reconstruct/export boundary only, not a registered training/production model. Do not use third-party externally generated data for training or weaken the existing Apache/MIT license audit. Full pytest unavailable in current executor (pytest absent).

BitStar 3D service schema v1

Server contract: POST /v1/reconstruct, raw PNG/JPEG/WebP <= 16 MiB, Authorization bearer token and explicit X-Input-Rights: confirmed. Response application/zip containing scene.glb, scene.ply, manifest.json with hashes. No implicit fallback. Do not trust model rights solely from caller assertions; deployment and full dependency review are prerequisites. No paid requests, no production route, no committed secrets.

Run `python src/theama/avatar/export.py photo.png result.zip --confirm-input-rights` with BITSTAR_3D_URL and BITSTAR_3D_TOKEN set. Test: `python src/theama/avatar/test_bitstar_3d_client.py`.

GLB is visible-surface mesh, not a watertight or rigged object; PLY is Gaussian splat data. Shared reconstruction models and production security must pass separate release gates.
