"""Convert PFF World Cup raw files into the standardized game format (docs/DATA_FORMAT.md).

    python datasets/pff_world_cup/code/standardize.py

NOT IMPLEMENTED YET. Output goes to ``datasets/pff_world_cup/standardized/<game_id>/``.

Known conversions, from inspecting the data:
  * Positions: metres from the centre spot at 29.97 fps. Decide raw (updates
    ~15 Hz) vs smoothed (centred, uses future frames) before writing.
  * ``visibility`` VISIBLE / ESTIMATED -> ``quality_flag`` observed / estimated.
  * Duplicate frames are already dropped by the loader.
  * IDs: player IDs exist for only some games; otherwise use
    ``<game_id>_<home/away>_<jersey>``.
  * Ball: missing in many frames -> omit those rows. No in-play flag.
  * Metadata (teams, pitch, direction) is available for only some games;
    infer direction from kick-off positions where it is missing.
"""

if __name__ == "__main__":
    raise NotImplementedError("PFF standardization has not been written yet")
