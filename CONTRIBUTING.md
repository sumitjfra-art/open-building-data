# Contributing a building

1. Copy `templates/` files into `buildings/<building_id>/` using the folder tree in the README.
2. Fill `metadata.json`. Set `data_origin` honestly (`measured`, `modelled`, `synthetic`).
   For `measured`/`modelled` data, `source_url`, `source_license` and `attribution` are required.
3. Profiles: ISO 8601 UTC timestamps with `Z`, interval start, fixed step, no gaps, kW/kVAR.
   Use `.parquet` (same columns) when a CSV would exceed about 10 MB; track it with Git LFS.
4. Run locally, then open a pull request:
   ```bash
   pip install -r requirements.txt
   python scripts/validate_repo.py
   python scripts/merge_catalog.py
   python scripts/scope_sizing.py <building_id>
   ```
5. CI runs the same checks on every pull request.

Do not add data you have no right to share. Do not label synthetic data as measured.
