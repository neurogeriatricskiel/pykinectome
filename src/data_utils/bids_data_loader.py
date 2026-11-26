"""
bids_data_loader.py — BIDS-structured OMC data loader.
=======================================================

Default implementation of :class:`DataLoader` for BIDS-formatted optical
motion capture data. It navigates ``RAW_DATA_PATH/sub-<id>/motion/`` and loads
the motion TSV file matching the subject ID, task name, tracking system and
run condition.

For a different data structure, see ``data_loader_interface.py``.
"""

import pandas as pd

from src.data_utils.data_loader_interface import DataLoader


def parse_bids_entities(filename: str) -> dict:
    """``'sub-01_task-walk_run-on_tracksys-omc_motion.tsv'`` ->
    ``{'sub': '01', 'task': 'walk', 'run': 'on', 'tracksys': 'omc',
    'suffix': 'motion', 'extension': '.tsv'}``."""
    stem, _, ext = filename.partition('.')
    parts = stem.split('_')
    entities = {'suffix': parts[-1], 'extension': f'.{ext}' if ext else ''}
    for part in parts[:-1]:
        key, sep, value = part.partition('-')
        if sep:
            entities[key] = value
    return entities


class BIDSDataLoader(DataLoader):
    """Load motion capture data from a BIDS-formatted directory tree.

    Expected folder structure::

        raw_data_path/
        └── sub-<sub_id>/
            └── motion/
                └── sub-<sub_id>_task-<task>[_run-<run>]_tracksys-<sys>_motion.tsv

    File names are matched on their BIDS entities (exact values, not
    substrings). The ``run-<on|off>`` token is present only for participants
    with a medication condition.

    Parameters
    ----------
    raw_data_path : Path or str
        Path to the raw data directory (``RAW_DATA_PATH``).
    """

    def load_raw_data(self, sub_id: str, task_name: str,
                      tracksys: str, run: str | None) -> pd.DataFrame | None:
        """Load the motion TSV for one subject/task/tracksys/run.

        Looks in ``raw_data_path/sub-<sub_id>/motion/`` for a ``*_motion.tsv``
        file with entities ``sub``, ``task`` and ``tracksys`` equal to the
        requested values, and

        - ``run`` given: ``run-<run>``; if there is none, a file without a
          run entity;
        - ``run`` is None: no run entity; if there is none, the only file
          with a run entity (an error if there are several).

        Parameters
        ----------
        sub_id : str
            Subject identifier (e.g. ``'pp065'``).
        task_name : str
            Task name (e.g. ``'walkStroop'``).
        tracksys : str
            Tracking system (e.g. ``'omc'``).
        run : str or None
            Run condition (``'on'``, ``'off'``, or ``None``).

        Returns
        -------
        pd.DataFrame or None
            Raw motion data, or ``None`` if no matching file is found.
        """
        motion_dir = self.raw_data_path / f'sub-{sub_id}' / 'motion'

        if not motion_dir.exists():
            print(f"  Motion directory not found: {motion_dir}")
            return None

        candidates = []
        for file in sorted(motion_dir.iterdir()):
            ent = parse_bids_entities(file.name)
            if (ent.get('sub') == sub_id and ent.get('task') == task_name
                    and ent.get('tracksys') == tracksys and ent['suffix'] == 'motion'
                    and ent['extension'] == '.tsv'):
                candidates.append((ent.get('run'), file))

        if run:
            chosen = ([f for r, f in candidates if r == run]
                      or [f for r, f in candidates if r is None])
        else:
            chosen = [f for r, f in candidates if r is None]
            if not chosen:
                chosen = [f for r, f in candidates]
                if len(chosen) > 1:
                    print(f"  Several run-* files and no file without run for sub-{sub_id}, "
                          f"task-{task_name}: {[f.name for f in chosen]}. Skipping.")
                    return None

        if not chosen:
            print(f"  No motion file found for sub-{sub_id}, task-{task_name}, "
                  f"tracksys-{tracksys}, run-{run}")
            return None
        if len(chosen) > 1:
            print(f"  Several matching files for sub-{sub_id}, task-{task_name}: "
                  f"{[f.name for f in chosen]}. Skipping.")
            return None

        return pd.read_csv(chosen[0], sep='\t', header=0)
