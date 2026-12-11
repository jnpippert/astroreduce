"""End-to-end test of astroreduce.pipeline on a synthetic archive with known
overscan offset, bias pattern, dark current, flat-field vignetting and one
frame taken after a meridian flip."""

from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits

from astroreduce import archive as database, pipeline
from astropype.utilities import stage_files

from conftest import NX, NY, make_header

NIGHT = "20261202"
OVERSCAN = 100.0  # offset readable in columns 0:4
OS_COLS = 4
yy, xx = np.mgrid[0:NY, 0:NX].astype(np.float32)
BIAS = 5.0 + 0.05 * xx  # residual bias pattern
DARK = 20.0  # dark current of a 60 s frame
VIGNETTE = 1.0 - 0.2 * (((xx - NX / 2) / NX) ** 2 + ((yy - NY / 2) / NY) ** 2)
SKY = 1000.0
STAR = (10, 40)  # (y, x) of a bright pixel in the lights


def _frame(signal: np.ndarray) -> np.ndarray:
    data = (OVERSCAN + BIAS + signal).astype(np.float32)
    data[:, :OS_COLS] = OVERSCAN
    return data


def _write(root: Path, stamp: str, data: np.ndarray, track: str = None, **header) -> Path:
    path = root / NIGHT / f"qhy_{NIGHT}{stamp}.fits"
    path.parent.mkdir(parents=True, exist_ok=True)
    hdr = make_header(dateobs=f"2026-12-02T{stamp[:2]}:{stamp[2:4]}:{stamp[4:]}", **header)
    if track is not None:
        hdr["TRACK"] = track
    fits.PrimaryHDU(data=data, header=hdr).writeto(path)
    return path


@pytest.fixture
def run_setup(tmp_path):
    root = tmp_path / "archive"
    rng = np.random.default_rng(1)
    for i in range(5):
        _write(root, f"0600{i:02d}", _frame(rng.normal(0, 1, (NY, NX))), obj="bias_pipeline", filt="O", exptime=0, wcs=False)
    for i in range(5):
        _write(root, f"0700{i:02d}", _frame(DARK + rng.normal(0, 1, (NY, NX))), obj="dark_pipeline", filt="O", exptime=60, wcs=False)
    for i in range(5):
        level = 20000.0 * (1 + 0.1 * i)  # twilight gets brighter or darker between flats
        _write(root, f"1800{i:02d}", _frame(level * VIGNETTE), obj="sky", filt="r", exptime=2, wcs=False)
    light = SKY * np.ones((NY, NX), dtype=np.float32)
    light[STAR] = 5 * SKY
    lights = [
        _write(root, f"2000{i:02d}", _frame(DARK + light * VIGNETTE), track="1" if i == 2 else "0", obj="m15", filt="r", exptime=60)
        for i in range(3)
    ]
    db = tmp_path / "db" / "qhy_database.pkl"
    database.update(db, root)
    location = tmp_path / "runs"
    config = {
        "object": "m15",
        "filter": "r",
        "exptime": 60.0,
        "database": str(db),
        "lights": [str(f) for f in lights],
        "delete_tmp": True,
        "overscan": {"enabled": True, "rows": [None, None], "cols": [0, OS_COLS]},
        "crop": {"enabled": True, "rows": [None, None], "cols": [OS_COLS, None]},
        "bias": {"enabled": True, "method": "median", "kappa": None, "iterations": None},
        "dark": {"enabled": True, "method": "median", "kappa": None, "iterations": None},
        "flat": {"enabled": True, "method": "kappa", "kappa": 3.0, "iterations": 3, "date": None},
        "pipeline_dir": str(location / "m15_r_V1"),
    }
    Path(config["pipeline_dir"]).mkdir(parents=True)
    return config, lights


def test_pipeline_reduces_lights(run_setup):
    config, lights = run_setup
    steps = []
    result = pipeline.run(config, progress=lambda i, n, text: steps.append((i, n, text)))

    master_dir = Path(config["pipeline_dir"]).parent / "master"
    assert result["masterbias"] == master_dir / "qhy_masterbias.fits"
    assert result["masterdark"] == master_dir / "qhy_masterdark_60s.fits"
    assert result["masterflats"] == {NIGHT: master_dir / f"qhy_masterflat_r_{NIGHT}.fits"}
    assert steps[0][:2] == (0, 4) and steps[-1] == (4, 4, "Done")

    bias = fits.getdata(result["masterbias"])
    assert bias.shape == (NY, NX - OS_COLS)
    np.testing.assert_allclose(bias, BIAS[:, OS_COLS:], atol=1.0)  # overscan gone, pattern kept
    np.testing.assert_allclose(fits.getdata(result["masterdark"]), DARK, atol=2.0)  # bias removed from darks
    flat = fits.getdata(result["masterflats"][NIGHT])
    assert flat.max() == pytest.approx(1.0, abs=0.05)

    reduced = result["reduced"]
    assert [p.name for p in reduced] == [f"m15_r_qhy_{NIGHT}_{i:03d}.fits" for i in (1, 2, 3)]
    assert all(p.parent == Path(config["pipeline_dir"]) / "reduced" for p in reduced)
    for i, path in enumerate(reduced):
        data = fits.getdata(path)
        star = (STAR[0], STAR[1] - OS_COLS)
        if i == 2:  # meridian flip: rotated by 180 deg
            star = (NY - 1 - star[0], NX - OS_COLS - 1 - star[1])
        assert np.unravel_index(np.argmax(data), data.shape) == star
        sky = np.delete(data.ravel(), np.ravel_multi_index(star, data.shape))
        assert np.std(sky) / np.median(sky) < 0.01  # bias, dark and vignetting removed
    header, original = fits.getheader(reduced[2]), fits.getheader(lights[2])
    # the camera's CD matrix describes the turned-back frame: it stays, CRPIX moves with the pixels
    assert [header[k] for k in ("CD1_1", "CD1_2", "CD2_1", "CD2_2")] == [
        original[k] for k in ("CD1_1", "CD1_2", "CD2_1", "CD2_2")]
    assert header["CRPIX1"] == header["NAXIS1"] + 1 - (original["CRPIX1"] - (config["crop"]["cols"][0] or 0))
    assert header["CRPIX2"] == header["NAXIS2"] + 1 - (original["CRPIX2"] - (config["crop"]["rows"][0] or 0))
    assert any("rotated image by 180" in str(h) for h in header["HISTORY"])
    for path, light in zip(reduced, lights):  # every reduced frame names its archive original
        assert fits.getheader(path)["ORIGPATH"] == str(Path(light).absolute())
        assert fits.getheader(path)["ORIGFILE"] == Path(light).name

    # archive untouched, tmp cleaned up
    assert fits.getdata(lights[0])[0, 0] == OVERSCAN
    assert not (Path(config["pipeline_dir"]) / "tmp").exists()


def test_pipeline_reuses_masters_unless_settings_change(run_setup):
    config, _ = run_setup
    first = pipeline.run(config)
    stamps = {p: p.stat().st_mtime_ns for p in (first["masterbias"], first["masterdark"])}

    config2 = {**config, "pipeline_dir": config["pipeline_dir"] + "_2"}
    second = pipeline.run(config2)
    assert {p: p.stat().st_mtime_ns for p in stamps} == stamps

    config3 = {**config, "pipeline_dir": config["pipeline_dir"] + "_3", "crop": {"enabled": True, "rows": [2, None], "cols": [OS_COLS, None]}}
    third = pipeline.run(config3)
    assert fits.getdata(third["masterbias"]).shape == (NY - 2, NX - OS_COLS)
    assert fits.getdata(third["reduced"][0]).shape == (NY - 2, NX - OS_COLS)
    assert second["reduced"][0].exists()


def test_pipeline_skips_disabled_and_missing_calibrations(run_setup):
    config, _ = run_setup
    config = {**config, "exptime": 30.0, "bias": {"enabled": False}, "flat": {"enabled": True, "date": "20250101"}}
    result = pipeline.run(config)
    assert result["masterbias"] is None
    assert result["masterdark"] is None  # no 30 s darks
    assert result["masterflats"] == {}  # no flats that night
    assert len(result["reduced"]) == 3


def test_pipeline_keeps_tmp_files_when_asked(run_setup):
    config, _ = run_setup
    result = pipeline.run({**config, "delete_tmp": False})
    tmp = Path(config["pipeline_dir"]) / "tmp"
    assert (tmp / "lights").is_dir() and any((tmp / "lights").iterdir())
    assert len(result["reduced"]) == 3


def test_pipeline_rejects_empty_selection(run_setup):
    config, _ = run_setup
    with pytest.raises(pipeline.PipelineError):
        pipeline.run({**config, "lights": []})


def _camera_profile(tmp_path, gain) -> str:
    path = tmp_path / "camera.yaml"
    path.write_text(f"name: test camera\nfile_prefix: qhy\ngain: {gain}  # e-/ADU\n")
    return str(path)


def test_camera_gain(tmp_path):
    assert pipeline.camera_gain({}) is None
    assert pipeline.camera_gain({"camera_profile": None}) is None
    assert pipeline.camera_gain({"camera_profile": _camera_profile(tmp_path, "null")}) is None
    assert pipeline.camera_gain({"camera_profile": _camera_profile(tmp_path, 0.33)}) == 0.33
    with pytest.raises(pipeline.PipelineError, match="gain must be > 0"):
        pipeline.camera_gain({"camera_profile": _camera_profile(tmp_path, 0)})


def test_reduced_frames_carry_the_profile_gain(run_setup, tmp_path):
    config, lights = run_setup
    for light in lights:  # the camera writes its gain setting as GAIN
        fits.setval(light, "GAIN", value=56)
    result = pipeline.run({**config, "camera_profile": _camera_profile(tmp_path, 0.33)})
    for path in result["reduced"]:
        header = fits.getheader(path)
        assert header[pipeline.GAIN_KEY] == 0.33
        assert header["GAIN"] == 56  # the setting stays as the camera wrote it


def test_no_gain_without_a_profile_gain(run_setup):
    config, _ = run_setup
    result = pipeline.run(config)
    assert all(pipeline.GAIN_KEY not in fits.getheader(p) for p in result["reduced"])


def test_sextractor_and_swarp_read_the_gain_key():
    configs = Path(pipeline.__file__).with_name("astromatic")

    def value(conf, key):
        line = next(l for l in (configs / conf).read_text().splitlines() if l.split()[:1] == [key])
        return line.split()[1]
    assert value("sex.conf", "GAIN_KEY") == pipeline.GAIN_KEY
    assert value("swarp.conf", "GAIN_KEYWORD") == pipeline.GAIN_KEY


def test_qhy600m_profile_gain():
    from astroreduce.profile import load_profile

    profile = Path(__file__).parents[1] / "src" / "astroreduce" / "profiles" / "cameras" / "qhy600m_pro.yaml"
    assert load_profile(profile)["gain"] == 0.33  # High Gain 16BIT mode at GAIN = 56


def test_calibration_queries(run_setup):
    config, _ = run_setup
    df = database.load(Path(config["database"]))
    assert len(database.bias_frames(df)) == 5
    assert len(database.dark_frames(df, 60)) == 5
    assert database.dark_frames(df, 30) == []
    assert database.flat_nights(df, "r") == [NIGHT]
    files, night = database.flat_frames(df, "r", near="20261210")
    assert night == NIGHT and len(files) == 5
    assert database.flat_frames(df, "g", near=NIGHT) == ([], None)
    assert database.flat_frames(df, "r", near=NIGHT, median_range=(0, 100)) == ([], None)


def test_stage_files_names_and_numbers(tmp_path, run_setup):
    _, lights = run_setup
    staged = stage_files(list(reversed(lights)), tmp_path / "stage")
    assert [p.name for p in staged] == [f"m15_r_qhy_{NIGHT}_{i:03d}.fits" for i in (1, 2, 3)]


def test_pipeline_with_worker_processes(run_setup):
    config, _ = run_setup
    result = pipeline.run(config, nproc=2)
    assert len(result["reduced"]) == 3
    data = fits.getdata(result["reduced"][0])
    assert np.unravel_index(np.argmax(data), data.shape) == (STAR[0], STAR[1] - OS_COLS)


def test_script_runs_the_basic_reduction(run_setup):
    import subprocess

    import yaml

    config, _ = run_setup
    pipeline_dir = Path(config["pipeline_dir"])
    (pipeline_dir / "config.yaml").write_text(yaml.safe_dump(config))
    assert pipeline.PIPELINE_SH.stat().st_mode & 0o111
    out = subprocess.run(pipeline.command(pipeline_dir), capture_output=True, text=True, env={**__import__("os").environ, "TQDM_DISABLE": "1"})
    assert out.returncode == 0, out.stderr
    assert f"{pipeline.PROGRESS_MARK} 4 4 Done" in out.stdout
    assert "pipeline finished" in out.stdout
    assert len(list((pipeline_dir / "reduced").glob("*.fits"))) == 3
    assert not (pipeline_dir / "pipeline.log").exists()
    assert pipeline.log_path(pipeline_dir).name == "m15_r_V1.log"
    log = (pipeline_dir / f"{pipeline_dir.name}.log").read_text()
    assert log.count("basic reduction ->") == 1  # written once, by the script's tee
    assert "pipeline finished" in log and "pipeline.sh started: m15" in log
    assert not (pipeline_dir / "run_pipeline.sh").exists() and not (pipeline_dir / "astromatic").exists()


def test_script_stops_when_reduction_fails(run_setup):
    import subprocess

    import yaml

    config, _ = run_setup
    pipeline_dir = Path(config["pipeline_dir"])
    (pipeline_dir / "config.yaml").write_text(yaml.safe_dump({**config, "lights": []}))
    out = subprocess.run(pipeline.command(pipeline_dir / "config.yaml"), capture_output=True, text=True)
    assert out.returncode == 1
    assert "pipeline finished" not in out.stdout
    log = (pipeline_dir / f"{pipeline_dir.name}.log").read_text()
    assert "no light frames selected" in log and "pipeline finished" not in log


def test_cli_alone_writes_its_logfile(run_setup):
    import yaml

    config, _ = run_setup
    pipeline_dir = Path(config["pipeline_dir"])
    (pipeline_dir / "config.yaml").write_text(yaml.safe_dump({**config, "lights": []}))
    assert pipeline.main([str(pipeline_dir / "config.yaml")]) == 1
    assert "no light frames selected" in (pipeline_dir / f"{pipeline_dir.name}.log").read_text()


def test_kappa_sigma_is_the_default_combination(qtbot):
    from astroreduce.tools import BiasTab, DarkTab, FlatTab

    for cls in (BiasTab, DarkTab, FlatTab):
        tab = cls()
        qtbot.addWidget(tab)
        settings = tab.settings()
        assert settings["method"] == "kappa"
        assert settings["kappa"] == 3.0 and settings["iterations"] == 5
        assert tab.kappa_spin.isEnabled()
    assert pipeline._combine_settings({}) == {"method": "kappa", "kappa": 3.0, "iterations": 5}


def test_cores_option_is_remembered(qtbot, tmp_path):
    import os

    from PySide6.QtCore import QSettings

    from astroreduce.tools.run_panel import RunPanel

    QSettings.setDefaultFormat(QSettings.IniFormat)
    QSettings.setPath(QSettings.IniFormat, QSettings.UserScope, str(tmp_path / "settings"))
    panel = RunPanel()
    qtbot.addWidget(panel)
    assert panel.options()["nproc"] == pipeline.default_nproc()
    assert panel.nproc_spin.maximum() == (os.cpu_count() or 1)
    panel.nproc_spin.setValue(2)
    again = RunPanel()
    qtbot.addWidget(again)
    assert again.options()["nproc"] == 2


def test_combine_frames_reads_uint16_frames(tmp_path):
    from astropype.master import combine_frames

    files = []
    for i, level in enumerate((100, 110, 120)):
        path = tmp_path / f"b{i}.fits"
        fits.PrimaryHDU(np.full((20, 30), level, dtype=np.uint16)).writeto(path)
        assert fits.getheader(path)["BZERO"] == 32768
        files.append(path)
    np.testing.assert_array_equal(combine_frames(files, "median"), 110)
    np.testing.assert_allclose(combine_frames(files, "mean"), 110)


def test_file_prefix():
    from astroreduce.profile import file_prefix, load_profile

    assert file_prefix(None) == "qhy"  # no camera profile at all
    assert file_prefix({"file_prefix": "c5d"}) == "c5d"
    assert file_prefix({"file_prefix": "qhy_"}) == "qhy"  # written like the files: still qhy
    for bad in ({}, {"file_prefix": None}, {"file_prefix": "  "}, {"file_prefix": "q/hy"}):
        with pytest.raises(ValueError):
            file_prefix({"name": "test", **bad})
    profiles = Path(__file__).parents[1] / "src" / "astroreduce" / "profiles" / "cameras"
    assert file_prefix(load_profile(profiles / "qhy600m_pro.yaml")) == "qhy"
    assert file_prefix(load_profile(profiles / "canon_eos_5d.yaml")) == "c5d"


def test_masters_and_frames_carry_the_camera_prefix(run_setup, tmp_path):
    config, _ = run_setup
    profile = tmp_path / "c5d.yaml"
    profile.write_text("name: Canon EOS 5D\nfile_prefix: c5d\ngain: null\n")
    result = pipeline.run({**config, "camera_profile": str(profile)})
    master_dir = Path(config["pipeline_dir"]).parent / "master"
    assert result["masterbias"] == master_dir / "c5d_masterbias.fits"
    assert result["masterdark"] == master_dir / "c5d_masterdark_60s.fits"
    assert result["masterflats"] == {NIGHT: master_dir / f"c5d_masterflat_r_{NIGHT}.fits"}
    assert [p.name for p in result["reduced"]] == [f"m15_r_c5d_{NIGHT}_{i:03d}.fits" for i in (1, 2, 3)]


def test_profile_without_prefix_is_refused(run_setup, tmp_path):
    config, _ = run_setup
    profile = tmp_path / "noprefix.yaml"
    profile.write_text("name: nameless\ngain: 0.5\n")
    with pytest.raises(pipeline.PipelineError, match="no file_prefix"):
        pipeline.run({**config, "camera_profile": str(profile)})
