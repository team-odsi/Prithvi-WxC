import json
from pathlib import Path

import h5py
import numpy as np
import pytest

from PrithviWxC.dataloaders.merra2 import Merra2Dataset
from PrithviWxC.dataloaders.merra2_rollout import Merra2RolloutDataset

SURFACE_VARS = ["T2M"]
STATIC_SURFACE_VARS = ["FRACI"]
VERTICAL_VARS = ["T"]
LEVELS = [34.0]


def _write_merra2_day(directory: Path, date_str: str) -> None:
    """Create minimal daily MERRA-2 surface and pressure NetCDF/HDF5 files."""
    lats = np.array([-90.0, 0.0, 90.0], dtype=np.float32)
    lons = np.array([-180.0, 0.0], dtype=np.float32)

    sfc_path = directory / f"MERRA2_sfc_{date_str}.nc"
    with h5py.File(sfc_path, "w") as f:
        f.create_dataset("lat", data=lats)
        f.create_dataset("lon", data=lons)

    pres_path = directory / f"MERRA_pres_{date_str}.nc"
    with h5py.File(pres_path, "w") as f:
        f.create_dataset("lat", data=lats)
        f.create_dataset("lon", data=lons)
        f.create_dataset("lev", data=np.array(LEVELS, dtype=np.float32))


def _write_climatology_day(directory: Path, doy: int) -> None:
    """Create minimal 3-hourly climatology files for one day of year."""
    for hour in range(0, 24, 3):
        for kind in ("surface", "vertical"):
            path = directory / f"climate_{kind}_doy{doy:03d}_hour{hour:02d}.nc"
            with h5py.File(path, "w") as f:
                f.create_dataset(
                    "dummy", data=np.zeros((1,), dtype=np.float32)
                )


def _make_dataset(
    data_dir: Path, clim_dir: Path, time_range: tuple[str, str]
) -> Merra2Dataset:
    return Merra2Dataset(
        time_range=time_range,
        lead_times=[18],
        input_times=[-6],
        data_path_surface=data_dir,
        data_path_vertical=data_dir,
        climatology_path_surface=clim_dir,
        climatology_path_vertical=clim_dir,
        surface_vars=SURFACE_VARS,
        static_surface_vars=STATIC_SURFACE_VARS,
        vertical_vars=VERTICAL_VARS,
        levels=LEVELS,
        positional_encoding="fourier",
    )


def test_inference_issue_53_missing_day2_diagnostics(tmp_path: Path) -> None:
    data_dir = tmp_path / "merra-2"
    clim_dir = tmp_path / "climatology"
    data_dir.mkdir()
    clim_dir.mkdir()

    _write_merra2_day(data_dir, "20200101")
    _write_climatology_day(clim_dir, doy=1)

    time_range = ("2020-01-01T00:00:00", "2020-01-02T05:59:59")
    ds = _make_dataset(data_dir, clim_dir, time_range)

    assert len(ds) == 0
    diag = ds.diagnose_empty()
    assert "20200102" in diag
    assert "doy002" in diag


def test_inference_issue_53_with_day1_and_day2_data(tmp_path: Path) -> None:
    data_dir = tmp_path / "merra-2"
    clim_dir = tmp_path / "climatology"
    data_dir.mkdir()
    clim_dir.mkdir()

    _write_merra2_day(data_dir, "20200101")
    _write_merra2_day(data_dir, "20200102")
    _write_climatology_day(clim_dir, doy=1)
    _write_climatology_day(clim_dir, doy=2)

    time_range = ("2020-01-01T00:00:00", "2020-01-02T05:59:59")
    ds = _make_dataset(data_dir, clim_dir, time_range)

    assert len(ds) == 2


def test_missing_all_files_raises_value_error(tmp_path: Path) -> None:
    data_dir = tmp_path / "merra-2"
    clim_dir = tmp_path / "climatology"
    data_dir.mkdir()
    clim_dir.mkdir()

    with pytest.raises(ValueError, match="No matching MERRA-2"):
        _make_dataset(
            data_dir,
            clim_dir,
            ("2020-01-01T00:00:00", "2020-01-02T05:59:59"),
        )


def test_rollout_diagnose_empty(tmp_path: Path) -> None:
    data_dir = tmp_path / "merra-2"
    clim_dir = tmp_path / "climatology"
    data_dir.mkdir()
    clim_dir.mkdir()

    _write_merra2_day(data_dir, "20200101")
    _write_climatology_day(clim_dir, doy=1)

    ds = Merra2RolloutDataset(
        time_range=("2020-01-01T00:00:00", "2020-01-02T05:59:59"),
        input_time=-6,
        lead_time=18,
        data_path_surface=data_dir,
        data_path_vertical=data_dir,
        climatology_path_surface=clim_dir,
        climatology_path_vertical=clim_dir,
        surface_vars=SURFACE_VARS,
        static_surface_vars=STATIC_SURFACE_VARS,
        vertical_vars=VERTICAL_VARS,
        levels=LEVELS,
        positional_encoding="fourier",
    )

    assert len(ds) == 0
    diag = ds.diagnose_empty()
    assert "20200102" in diag
    assert "doy002" in diag


def test_narrow_time_range_diagnostics(tmp_path: Path) -> None:
    data_dir = tmp_path / "merra-2"
    clim_dir = tmp_path / "climatology"
    data_dir.mkdir()
    clim_dir.mkdir()

    _write_merra2_day(data_dir, "20200101")
    _write_climatology_day(clim_dir, doy=1)

    ds = _make_dataset(
        data_dir,
        clim_dir,
        ("2020-01-01T00:00:00", "2020-01-01T12:00:00"),
    )

    assert len(ds) == 0
    diag = ds.diagnose_empty()
    assert "No candidate (input, target) window fits" in diag


def test_inference_notebook_downloads_both_days() -> None:
    nb_path = (
        Path(__file__).resolve().parents[1]
        / "examples"
        / "PrithviWxC_inference.ipynb"
    )
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    source_text = "\n".join("".join(cell["source"]) for cell in nb["cells"])
    assert "MERRA2_sfc_2020010[12].nc" in source_text
    assert "MERRA_pres_2020010[12].nc" in source_text
    assert "climate_surface_doy00[12]*.nc" in source_text
    assert "climate_vertical_doy00[12]*.nc" in source_text
    assert "dataset.diagnose_empty()" in source_text
