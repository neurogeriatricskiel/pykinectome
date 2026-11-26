"""
data_loader_interface.py — Abstract base class for data loading.
================================================================

The pipeline loads raw motion data through a ``DataLoader``. The default is
``BIDSDataLoader`` (``bids_data_loader.py``). To use pykinectome with a
different data structure, subclass ``DataLoader``, implement
``load_raw_data``, and select your class in ``config.py``::

    from src.data_utils.my_loader import MyDataLoader
    DATA_LOADER_CLASS = MyDataLoader

Example (``src/data_utils/my_loader.py``)::

    import pandas as pd
    from src.data_utils.data_loader_interface import DataLoader

    class MyDataLoader(DataLoader):

        def load_raw_data(self, sub_id, task_name, tracksys, run):
            path = self.raw_data_path / sub_id / f"{task_name}.csv"
            if not path.exists():
                return None
            return pd.read_csv(path)

The contract
------------
``load_raw_data`` must return a ``pd.DataFrame`` (or ``None`` if no data
exist for the requested combination) where:

- rows are time samples at the sampling rate ``config.FS``;
- columns are marker positions named ``<marker>_POS_<x|y|z>``, in the unit
  ``config.POSITION_UNITS``, with z pointing up (vertical);
- the markers of ``MARKER_LIST`` (or the members of ``MARKER_CLUSTERS``),
  ``PELVIS_MARKERS`` and ``HEEL_MARKERS`` are present; with
  ``TRIM_MODE = "cone"`` also the walkway cones ``start_1``, ``start_2``,
  ``end_1``, ``end_2``;
- NaN marks missing/occluded samples.

The method receives ``sub_id``, ``task_name``, ``tracksys`` and ``run``
(``None`` for participants without a medication condition) so it can build
whatever file paths or queries your data format requires. If your data has no
concept of ``tracksys`` or ``run``, ignore those parameters.
"""

from abc import ABC, abstractmethod
from pathlib import Path

import pandas as pd


class DataLoader(ABC):
    """Abstract base class defining the data loading interface.

    Parameters
    ----------
    raw_data_path : Path or str
        Root directory of the raw data files (``config.RAW_DATA_PATH``).
    """

    def __init__(self, raw_data_path: Path):
        self.raw_data_path = Path(raw_data_path)

    @abstractmethod
    def load_raw_data(self, sub_id: str, task_name: str,
                      tracksys: str, run: str | None) -> pd.DataFrame | None:
        """Load raw motion capture data for one subject/task/run.

        Parameters
        ----------
        sub_id : str
            Subject identifier (e.g. ``'pp065'``).
        task_name : str
            Task name (e.g. ``'walkStroop'``).
        tracksys : str
            Tracking system identifier (e.g. ``'omc'``).
        run : str or None
            Run condition (``'on'``, ``'off'``, or ``None`` for controls).

        Returns
        -------
        pd.DataFrame or None
            Raw motion data with shape ``(n_frames, n_channels)``, or
            ``None`` if no data is available for this combination.
        """
        ...
