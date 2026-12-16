"""Resampling, Background and Coadd tabs: their order, settings and what the
run's config.yaml gets from them."""

import yaml

from test_masking import window  # noqa: F401 (fixture)


def test_tabs_in_pipeline_order(window):  # noqa: F811
    from astroreduce.tools import BackgroundTab, CoaddTab, FilesTab, QualityTab, ResamplingTab

    kinds = [type(t) for t in window.tool_tabs]
    assert kinds[-5:] == [QualityTab, FilesTab, ResamplingTab, BackgroundTab, CoaddTab]
    assert "combine" not in window.resampling_tab.settings()
    assert window.resampling_tab.settings()["method"] == "LANCZOS3"
    assert window.coadd_tab.settings() == {"combine": "MEDIAN"}
    assert window.background_tab.settings() == {"mode": "relative"} and not window.background_tab.is_active()
    # tests: SWarp steps off (conftest)
    assert not window.resampling_tab.is_active() and not window.coadd_tab.is_active()


def test_combine_type_is_remembered(window, qtbot):  # noqa: F811
    window.coadd_tab.combine_combo.setCurrentText("CLIPPED")
    window.coadd_tab.enabled_check.setChecked(True)
    window.background_tab.enabled_check.setChecked(True)
    from astroreduce.tools.background_tab import BackgroundTab
    from astroreduce.tools.coadd_tab import CoaddTab

    again = CoaddTab()
    qtbot.addWidget(again)
    assert again.settings() == {"combine": "CLIPPED"} and again.is_active()
    background = BackgroundTab()
    qtbot.addWidget(background)
    assert background.is_active()
    window.background_tab.mode_combo.setCurrentIndex(window.background_tab.mode_combo.findData("frame"))
    again = BackgroundTab()
    qtbot.addWidget(again)
    assert again.settings() == {"mode": "frame"} and "empty sky" in again.note.text()
    assert again.reference_row.isHidden()
    again.reference_edit.setText("/data/night1/background/reference.fits")
    assert again.settings() == {"mode": "frame"}  # a reference file only counts in the relative mode
    again.mode_combo.setCurrentIndex(again.mode_combo.findData("relative"))
    assert not again.reference_row.isHidden()
    assert again.settings() == {"mode": "relative", "reference": "/data/night1/background/reference.fits",
                                "reuse_mask": True}
    again.reuse_mask_check.setChecked(False)
    assert again.settings()["reuse_mask"] is False
    again.reference_edit.setText("")
    assert not again.reuse_mask_check.isEnabled() and again.settings() == {"mode": "relative"}
    again.reference_edit.setText("/data/night1/background/reference.fits")
    remembered = BackgroundTab()
    qtbot.addWidget(remembered)
    assert remembered.reference() == "/data/night1/background/reference.fits"


def _select(window, tmp_path):
    window.run_panel.pipeline_location = lambda: tmp_path
    window.selection_tab.selection = lambda: {"object": "M33", "filter": "r", "exptime": 60, "date": None,
                                              "nights": [], "lights": ["x.fits"]}


def test_coadd_needs_the_resampling(window, tmp_path):  # noqa: F811
    _select(window, tmp_path)
    window.coadd_tab.enabled_check.setChecked(True)
    window._on_run_clicked()
    assert "tick Resampling too" in window.statusBar().currentMessage()
    assert not list(tmp_path.glob("M33_*"))  # no run directory made


def test_config_has_the_three_steps(window, tmp_path, monkeypatch):  # noqa: F811
    _select(window, tmp_path)
    window.resampling_tab.enabled_check.setChecked(True)
    window.resampling_tab.ra_edit.setText("21:29:58")
    window.coadd_tab.enabled_check.setChecked(True)
    window.coadd_tab.combine_combo.setCurrentText("AVERAGE")
    started = []
    monkeypatch.setattr("astroreduce.main_window.PipelineProcess.start", lambda self: started.append(self))
    window._on_run_clicked()
    (run_dir,) = tmp_path.glob("M33_*")
    config = yaml.safe_load((run_dir / "config.yaml").read_text())
    assert config["resampling"]["enabled"] and config["resampling"]["ra"] == "21:29:58"
    assert "combine" not in config["resampling"]
    assert config["background"] == {"enabled": False, "mode": "relative"}
    assert config["coadd"] == {"enabled": True, "combine": "AVERAGE"}


def test_background_needs_the_resampling_and_maskfits(window, tmp_path):  # noqa: F811
    _select(window, tmp_path)
    window.background_tab.enabled_check.setChecked(True)
    window._on_run_clicked()
    assert "Background works on the resampled frames" in window.statusBar().currentMessage()
    window.resampling_tab.enabled_check.setChecked(True)
    window.mask_tab.maskfits = None
    window._on_run_clicked()
    assert "Background needs maskfits" in window.statusBar().currentMessage()
    window.mask_tab.maskfits = "maskfits"
    window.background_tab.mode_combo.setCurrentIndex(window.background_tab.mode_combo.findData("relative"))
    window.background_tab.reference_edit.setText(str(tmp_path / "missing.fits"))
    window._on_run_clicked()
    assert "Background reference not found" in window.statusBar().currentMessage()
    assert not list(tmp_path.glob("M33_*"))  # no run directory made
