# Data

`standardized/` and this README are tracked in Git so the team shares one copy of the
converted data. `raw/`, `cache/` and `figures/` stay git-ignored. The repo must stay
**private**: Metrica (no license) and WCSF (internal-only) may not be redistributed publicly.

```text
raw/<dataset>/                      original files exactly as downloaded. Never edit,
                                    rename or reorganize them; code only reads from here
cache/<dataset>/                    Parquet caches written by src/loaders/ (safe to delete)
standardized/<dataset>/<game_id>/   output of src/converters/<dataset>.py, in the format
                                    defined in docs/DATA_FORMAT.md
```

Use lowercase names with underscores for `<dataset>`, e.g. `idsse`,
`pff_world_cup`, `metrica`, `hammarby`, `alfheim`. The same name is used for the
converter (`src/converters/<dataset>.py`) and the notes
(`docs/datasets/<dataset>.md`). Each dataset's notes say where to download it
and how its files should be laid out.
