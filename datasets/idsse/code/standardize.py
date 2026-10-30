"""Convert IDSSE raw files into the standardized game format (docs/DATA_FORMAT.md).

    python datasets/idsse/code/standardize.py

NOT IMPLEMENTED YET. Output goes to ``datasets/idsse/standardized/<game_id>/``.

Known conversions, from inspecting the data:
  * Positions: already metres from the centre spot at 25 Hz; keep as is.
    Speed ``S`` is km/h -> divide by 3.6.
  * Time: frame numbers -> seconds since the start of each period.
  * IDs: PersonId / TeamId -> ``idsse_<id>``.
  * Ball: every frame; ``BallStatus`` 1 = in play; ``BallPossession`` 1/2 = home/guest.
  * Events: corner origin (0-105, 0-68) -> centre origin; local time -> tracking clock.
    Drop events retracted by ``Delete`` entries.
"""

if __name__ == "__main__":
    raise NotImplementedError("IDSSE standardization has not been written yet")
