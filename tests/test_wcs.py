"""WCS step: astromatic/wcs.sh (SExtractor + SCAMP), the header update in
astroreduce.astrometry and the reference-catalogue cache in astroreduce.refcat.

SExtractor and SCAMP are replaced by small fake scripts on the PATH and VizieR
by a local server, so these tests never need the
real tools or the network."""

import http.server
import json
import os
import re
import subprocess
import sys
import textwrap
import threading
from pathlib import Path

import numpy as np
import pytest
import yaml
from astropy.io import fits

from astroreduce import astrometry, refcat
from astroreduce.pipeline import PIPELINE_SH, command, shell_settings
from astropy.coordinates import SkyCoord

from conftest import NX, NY, write_frame

WCS_SH = astrometry.ASTROMATIC_DIR / "wcs.sh"
SOLVED_RA = 23.4612345


def write_ldac(path: Path, ra: float = 23.46, dec: float = 30.66, n: int = 50, spread: float = 0.02, seed: int = 0) -> Path:
    """A FITS_LDAC catalogue as SExtractor/SCAMP write them: 40 stars, 10 galaxies."""
    rng = np.random.default_rng(seed)
    star = np.arange(n) < 40
    cols = [
        fits.Column("X_WORLD", "1D", array=ra + rng.uniform(-spread, spread, n)),
        fits.Column("Y_WORLD", "1D", array=dec + rng.uniform(-spread, spread, n)),
        fits.Column("FWHM_WORLD", "1E", array=np.where(star, 2.0, 5.0) / 3600),
        fits.Column("ELLIPTICITY", "1E", array=np.where(star, 0.1, 0.5)),
        fits.Column("CLASS_STAR", "1E", array=np.where(star, 0.95, 0.1)),
    ]
    imhead = fits.BinTableHDU.from_columns([fits.Column("Field Header Card", "80A", array=["END"])], name="LDAC_IMHEAD")
    objects = fits.BinTableHDU.from_columns(cols, name="LDAC_OBJECTS")
    path.parent.mkdir(parents=True, exist_ok=True)
    fits.HDUList([fits.PrimaryHDU(), imhead, objects]).writeto(path, overwrite=True)
    return path


SCAMP_HEAD = """\
COMMENT   SCAMP v2.15.0 (c) Sorbonne Université/CNRS
EQUINOX =        2000.00000000 / Mean equinox
RADESYS = 'ICRS    '           / Astrometric system
CTYPE1  = 'RA---TAN'           / WCS projection type for this axis
CTYPE2  = 'DEC--TAN'           / WCS projection type for this axis
CRVAL1  =   {ra}               / World coordinate on this axis
CRVAL2  =   30.6600000000      / World coordinate on this axis
CRPIX1  =   30.0000000000      / Reference pixel on this axis
CRPIX2  =   20.0000000000      / Reference pixel on this axis
CD1_1   =  -7.36000000000E-05  / Linear projection matrix
CD1_2   =   0.00000000000E+00  / Linear projection matrix
CD2_1   =   0.00000000000E+00  / Linear projection matrix
CD2_2   =   7.36000000000E-05  / Linear projection matrix
PV1_1   =   1.00030000000      / Projection distortion parameter
ASTRRMS1=   1.50000000000E-05  / Astrom. dispersion RMS (intern., high S/N)
ASTRRMS2=   1.40000000000E-05  / Astrom. dispersion RMS (intern., high S/N)
END
"""


@pytest.fixture
def fake_tools(tmp_path):
    """Fake `sex`/`source-extractor` (copy a prepared catalogue) and `scamp`
    (write .head files, save a reference catalogue on SAVE_REFCATALOG Y, log
    its arguments). Returns (bin dir, scamp call log)."""
    bindir = tmp_path / "bin"
    bindir.mkdir()
    template = write_ldac(tmp_path / "template.ldac")
    sex = textwrap.dedent(f"""\
        #!/usr/bin/env bash
        echo "$@" >> {tmp_path}/sex_calls.log
        while [[ $# -gt 0 ]]; do
            [[ "$1" == -CATALOG_NAME ]] && cp {template} "$2"
            shift
        done
        """)
    head = SCAMP_HEAD.format(ra=SOLVED_RA)
    scamp = textwrap.dedent(f"""\
        #!/usr/bin/env bash
        echo "$@" >> {tmp_path}/scamp_calls.log
        [[ -n "${{FAKE_SCAMP_FAIL:-}}" ]] && {{ echo "> *Error*: No VizieR server"; exit 1; }}
        save=""; out=""
        while [[ $# -gt 0 ]]; do
            case "$1" in
                *.ldac) printf '%s' "$HEAD" > "${{1%.ldac}}.head" ;;
                -SAVE_REFCATALOG) save="$2" ;;
                -REFOUT_CATPATH) out="$2" ;;
            esac
            shift
        done
        if [[ "$save" == Y ]]; then cp {template} "$out/GAIA-EDR3_r=3.cat"; fi
        printf '\\x1b[1M> Making mosaic adjustments...\\n\\x1b[1A----- Astrometric stats\\n'
        """)
    (bindir / "sex").write_text(sex)
    (bindir / "source-extractor").write_text(sex)
    (bindir / "scamp").write_text(scamp)
    for tool in bindir.iterdir():
        tool.chmod(0o755)
    return bindir, tmp_path / "scamp_calls.log", head


# a VizieR csv answer with one Gaia star, as SCAMP's request gets it
VIZIER_CSV = (
    "#\n#   VizieR Astronomical Server test\n#\nRA_ICRS;DE_ICRS;Gmag\ndeg;deg;mag\n"
    "---------------;---------------;---------\n23.46;+30.66;15.1\n"
)


@pytest.fixture
def vizier():
    """A local VizieR stand-in on 127.0.0.1:<port>. Its answer is settable
    (status, body); it records whether requests had a User-Agent."""
    state = {"status": 200, "body": VIZIER_CSV, "agents": []}

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            state["agents"].append(self.headers.get("User-Agent"))
            body = state["body"].encode()
            self.send_response(state["status"])
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    state["host"] = f"127.0.0.1:{server.server_address[1]}"
    yield state
    server.shutdown()


def run_wcs(frames, workdir, refcat_dir, fake_tools, server, **env):
    bindir, _, head = fake_tools
    environment = {**os.environ, "PATH": f"{bindir}:{os.environ['PATH']}", "HEAD": head, **env}
    return subprocess.run(
        ["bash", str(WCS_SH), "--nthreads", "2", "--python", sys.executable, "--refcat-dir", str(refcat_dir),
         "--ref-server", server, *[str(f) for f in frames]],
        cwd=workdir, env=environment, capture_output=True, text=True, timeout=120,
    )


@pytest.fixture
def frames(tmp_path):
    work = tmp_path / "run"
    return [write_frame(work / "reduced" / f"m33_r_qhy_20261202_00{i}.fits", obj="M33") for i in (1, 2)]


def test_wcs_sh_scamp_downloads_once_then_uses_the_cache(frames, tmp_path, fake_tools, tmp_refcat_dir, vizier):
    work = frames[0].parent.parent
    first = run_wcs(frames, work, tmp_refcat_dir, fake_tools, vizier["host"])
    assert first.returncode == 0, first.stdout + first.stderr
    assert f"SCAMP downloads the reference stars from {vizier['host']}" in first.stdout
    assert vizier["agents"] == ["SCAMP/2.15.1"]  # checked as SCAMP asks: with its User-Agent
    assert "\x1b" not in first.stdout and "> Making mosaic" not in first.stdout  # SCAMP's redraw lines removed
    assert "----- Astrometric stats" in first.stdout
    assert "##PROGRESS 1 2 SExtractor" in first.stdout and "ATLAS" not in first.stdout

    # the frames got SCAMP's solution and the quality keywords
    for frame in frames:
        header = fits.getheader(frame)
        assert header["CRVAL1"] == pytest.approx(SOLVED_RA) and header["PV1_1"] == pytest.approx(1.0003)
        assert header["CD1_1"] == pytest.approx(-7.36e-5) and header["RADESYS"] == "ICRS"
        assert header["SEEING"] == pytest.approx(2.0) and header["EPSILON"] == pytest.approx(0.1)
        assert header["NSOURCES"] == 40
        assert "SCAMP" in str(header["HISTORY"])
    assert (work / "astrometry" / "quality.txt").read_text().count("m33_r_qhy") == 2

    # the downloaded reference catalogue is now in the cache
    (cached,) = sorted(tmp_refcat_dir.glob("*.ldac"))
    entry = json.loads(Path(f"{cached}.json").read_text())
    assert entry["catalog"] == "GAIA-DR3" and entry["scamp_name"] == "GAIA-EDR3_r=3.cat"
    assert entry["source"] == f"SCAMP via {vizier['host']}"

    second = run_wcs(frames, work, tmp_refcat_dir, fake_tools, vizier["host"])
    assert second.returncode == 0, second.stdout + second.stderr
    assert f"from the local cache: {cached}" in second.stdout
    calls = (tmp_path / "scamp_calls.log").read_text().splitlines()
    assert f"-REF_SERVER {vizier['host']} -SAVE_REFCATALOG Y" in calls[0] and "-ASTREF_CATALOG" not in calls[0]
    assert f"-ASTREF_CATALOG FILE -ASTREFCAT_NAME {cached}" in calls[1]
    assert len(list(tmp_refcat_dir.glob("*.ldac"))) == 1
    assert len(vizier["agents"]) == 1  # no network for the cached field


def test_wcs_sh_tries_the_next_server(frames, tmp_path, fake_tools, tmp_refcat_dir, vizier, monkeypatch):
    """The selected server does not answer -> SCAMP downloads from the next
    one in the list ($ASTROPYPE_VIZIER_SERVERS here instead of the mirrors)."""
    monkeypatch.setenv(refcat.SERVERS_ENV, f"127.0.0.1:9,{vizier['host']}")
    result = run_wcs(frames, frames[0].parent.parent, tmp_refcat_dir, fake_tools, "127.0.0.1:9")
    assert result.returncode == 0, result.stdout + result.stderr
    assert "127.0.0.1:9: " in result.stdout  # the failed check
    assert f"SCAMP downloads the reference stars from {vizier['host']}" in result.stdout
    (call,) = (tmp_path / "scamp_calls.log").read_text().splitlines()
    assert f"-REF_SERVER {vizier['host']}" in call
    (cached,) = tmp_refcat_dir.glob("*.ldac")
    assert json.loads(Path(f"{cached}.json").read_text())["source"] == f"SCAMP via {vizier['host']}"


def test_wcs_sh_fails_without_a_solution(frames, fake_tools, tmp_refcat_dir, vizier):
    result = run_wcs(frames, frames[0].parent.parent, tmp_refcat_dir, fake_tools, vizier["host"],
                     FAKE_SCAMP_FAIL="1")
    assert result.returncode == 1
    assert "No VizieR server" in result.stdout and "no VizieR server worked" in result.stdout
    assert "no frame got a WCS solution" in result.stderr
    assert not list(tmp_refcat_dir.glob("*")) if tmp_refcat_dir.exists() else True
    assert "SEEING" in fits.getheader(frames[0])  # quality is still measured
    assert fits.getheader(frames[0])["CRVAL1"] != pytest.approx(SOLVED_RA)


def test_wcs_sh_needs_the_tools(frames, tmp_path, tmp_refcat_dir):
    env = {**os.environ, "PATH": "/usr/bin:/bin", "HOME": str(tmp_path)}  # no sex/scamp anywhere
    result = subprocess.run(["bash", str(WCS_SH), str(frames[0])], env=env, capture_output=True, text=True)
    assert result.returncode == 1 and "not found" in result.stdout


def test_read_scamp_head_and_apply(tmp_path):
    head = tmp_path / "x.head"
    head.write_bytes(SCAMP_HEAD.format(ra=SOLVED_RA).encode("utf-8"))  # 'é' in the comment
    solution = astrometry.read_scamp_head(head)
    assert solution["CRVAL1"] == pytest.approx(SOLVED_RA)
    header = fits.getheader(write_frame(tmp_path / "f.fits"))
    header["PV2_5"] = 0.1  # an old distortion term SCAMP did not fit
    header["RADECSYS"] = "FK5"
    astrometry.apply_wcs(header, solution)
    assert "PV2_5" not in header and "RADECSYS" not in header
    assert header["CTYPE1"] == "RA---TAN" and header["PV1_1"] == pytest.approx(1.0003)
    assert "COMMENT" not in header


def test_old_wcs_is_removed_and_weight_maps_get_the_solution(tmp_path):
    frame = write_frame(tmp_path / "reduced" / "m33_r_qhy_20261202_001.fits")
    old = {"PV2_5": 0.1, "RADECSYS": "FK5", "A_ORDER": 2, "A_1_1": 1e-6, "B_0_2": 2e-6, "AP_ORDER": 2,
           "BP_1_0": 3e-6, "WCSNAME": "astrometry.net", "CTYPE1A": "RA---TAN", "PC1_1": 1.0,
           "FLXSCALE": 0.5, "PHOTLINK": True}  # another solver's WCS, an earlier SCAMP fit
    with fits.open(frame, mode="update") as hdul:
        hdul[0].header.update(old)
        header = hdul[0].header.copy()
    weight = frame.with_name(frame.stem + ".weight.fits")
    fits.writeto(weight, np.ones((NY, NX), dtype=np.uint8), header)  # the staged light's header
    catalogs = tmp_path / "astrometry"
    catalogs.mkdir()
    (catalogs / f"{frame.stem}.head").write_bytes(
        (SCAMP_HEAD.format(ra=SOLVED_RA).replace("END", "EXTNAME = '' / TABLE NAME\nEND")).encode())
    write_ldac(catalogs / f"{frame.stem}.ldac")
    for _ in range(2):  # a rerun leaves the same header
        assert astrometry.solve_headers([frame], catalogs)["solved"] == [frame]
    for path in (frame, weight):
        result = fits.getheader(path)
        assert not [k for k in old if k in result], path.name  # none of the old WCS left
        assert result["CRVAL1"] == pytest.approx(SOLVED_RA) and result[astrometry.SOLVED_KEY]
        assert "EXTNAME" not in result
        assert len([k for k in result if k == "CRVAL1"]) == 1
    assert "SEEING" in fits.getheader(frame) and "SEEING" not in fits.getheader(weight)
    assert fits.getdata(weight).dtype == np.uint8


def test_quality_of_a_catalogue(tmp_path):
    values = astrometry.quality(write_ldac(tmp_path / "c.ldac"))
    assert values == {"SEEING": pytest.approx(2.0), "EPSILON": pytest.approx(0.1), "NSOURCES": 40}


def test_refcat_coverage(tmp_path, frames):
    saved = tmp_path / "saved"
    write_ldac(saved / "GAIA-EDR3_r=3.cat", n=400, spread=0.2)  # stars up to ~16' around the 6' field
    cache = tmp_path / "cache"
    (stored,) = refcat.store(cache, saved, frames, "GAIA-EDR3")
    assert not list(saved.iterdir())  # moved, not copied
    assert refcat.find(cache, frames, "GAIA-EDR3") == stored
    assert refcat.find(cache, frames, "GAIA-DR2") is None  # another reference catalogue
    elsewhere = write_frame(tmp_path / "far.fits", ra=24.5, dec=31.0)
    assert refcat.find(cache, [elsewhere], "GAIA-EDR3") is None
    assert refcat.find(tmp_path / "missing", frames, "GAIA-EDR3") is None
    small = tmp_path / "small"
    write_ldac(small / "GAIA-EDR3_r=1.cat", spread=0.02)  # only ~1.7': does not cover the field
    refcat.store(tmp_path / "cache2", small, frames, "GAIA-EDR3")
    assert refcat.find(tmp_path / "cache2", frames, "GAIA-EDR3") is None


def test_scamp_setting():
    conf = astrometry.ASTROMATIC_DIR / "scamp.conf"
    assert refcat.scamp_setting(conf, "ASTREF_CATALOG") == "GAIA-DR3"  # the mirrors serve DR3, not EDR3
    assert refcat.scamp_setting(conf, "REF_SERVER") == "vizier.unistra.fr"
    assert refcat.scamp_setting(conf, "NOPE", "x") == "x"


def test_check_server(vizier, monkeypatch):
    assert refcat.check_server(vizier["host"]) == (True, f"{vizier['host']}: SCAMP can download GAIA-DR3 stars")
    assert vizier["agents"] == ["SCAMP/2.15.1"]
    vizier["status"] = 500
    assert refcat.check_server(vizier["host"]) == (False, f"{vizier['host']}: HTTP 500")
    vizier["status"], vizier["body"] = 200, "#\nRA_ICRS;DE_ICRS;Gmag\ndeg;deg;mag\n-------;-------;----\n"
    assert not refcat.check_server(vizier["host"])[0]  # EDR3 on the mirrors: no stars
    vizier["body"] = "#INFO\tError=The database is not currently reachable.\t\n"
    assert refcat.check_server(vizier["host"])[1].endswith("VizieR error: The database is not currently reachable.")
    vizier["body"] = "#\n---------------;---------\n322.49277;+12.157790\n"  # no column names (-out.meta=)
    assert refcat.check_server(vizier["host"])[0]
    assert not refcat.check_server("127.0.0.1:9", timeout=2)[0]  # nothing listening


def test_servers_to_try(monkeypatch):
    monkeypatch.delenv(refcat.SERVERS_ENV)
    assert refcat.servers_to_try() == list(refcat.MIRRORS.values())  # Strasbourg first
    assert refcat.servers_to_try("vizier.idia.ac.za") == [
        "vizier.idia.ac.za", "vizier.unistra.fr", "vizier.cfa.harvard.edu", "vizier.nao.ac.jp", "vizier.china-vo.org"]
    monkeypatch.setenv(refcat.SERVERS_ENV, "a.example, b.example")
    assert refcat.servers_to_try("b.example") == ["b.example", "a.example"]
    result = subprocess.run([sys.executable, "-m", "astroreduce.refcat", "servers", "--server", "x"],
                            capture_output=True, text=True)
    assert result.stdout.split() == ["x", "a.example", "b.example"]


def test_shell_settings(tmp_path, tmp_refcat_dir):
    off = shell_settings({"nproc": 3})
    assert "SOLVE_WCS=0" in off and "NPROC=3" in off and "COADD=0" in off and "COADD_ARGS=()" in off
    assert "RESAMPLE=0" in off and "RESAMPLE_ARGS=()" in off and "BACKGROUND=0" in off
    assert "REF_SERVER=vizier.unistra.fr" in off  # Strasbourg by default
    on = shell_settings({"nproc": 2, "wcs": {"enabled": True, "server": "vizier.idia.ac.za"}, "object": "m 15",
                         "filter": "g", "exptime": 120})
    assert "SOLVE_WCS=1" in on and f"REFCAT_DIR={tmp_refcat_dir}" in on and "REF_SERVER=vizier.idia.ac.za" in on
    assert "RUN_LABEL='m 15 g 120s'" in on
    assert "SOLVE_WCS=1" in shell_settings({"wcs": True})
    config = tmp_path / "config.yaml"
    config.write_text("nproc: 4\n")
    result = subprocess.run([sys.executable, "-m", "astroreduce.pipeline", str(config), "--shell-settings"],
                            capture_output=True, text=True)
    assert result.returncode == 0 and "NPROC=4" in result.stdout
    assert subprocess.run(["bash", "-n", str(PIPELINE_SH)]).returncode == 0
    assert command(tmp_path, python="py") == ["bash", str(PIPELINE_SH), str(tmp_path), "--python", "py"]


# ------------------------------------------------------------------- SWarp

RESAMPLE_SH = astrometry.ASTROMATIC_DIR / "resample.sh"
COADD_SH = astrometry.ASTROMATIC_DIR / "coadd.sh"


@pytest.fixture
def fake_swarp(tmp_path):
    """Fake `swarp`: logs its arguments (swarp_calls.log) and the output
    header <IMAGEOUT_NAME>.head it found (swarp_heads.log), then writes what
    SWarp would, in its working directory: with -HEADER_ONLY Y a header
    (80-character cards, END), with -COMBINE N <frame>.resamp(.weight).fits
    into -RESAMPLE_DIR (copies of the frame: real FITS, weight > 0),
    otherwise the -IMAGEOUT_NAME and -WEIGHTOUT_NAME files.
    FAKE_SWARP_FAIL: writes nothing."""
    bindir = tmp_path / "swarpbin"
    bindir.mkdir()
    (bindir / "swarp").write_text(textwrap.dedent(f"""\
        #!/usr/bin/env bash
        echo "$PWD :: $@" >> {tmp_path}/swarp_calls.log
        OUT=""; WOUT=""; HEADER_ONLY=N; COMBINE=Y; RDIR=.; INPUTS=()
        while [[ $# -gt 0 ]]; do
            case "$1" in
                -IMAGEOUT_NAME) OUT="$2"; shift 2 ;;
                -WEIGHTOUT_NAME) WOUT="$2"; shift 2 ;;
                -HEADER_ONLY) HEADER_ONLY="$2"; shift 2 ;;
                -COMBINE) COMBINE="$2"; shift 2 ;;
                -RESAMPLE_DIR) RDIR="$2"; shift 2 ;;
                -*) shift 2 ;;
                *) INPUTS+=("$1"); shift ;;
            esac
        done
        printf '\\x1b[1M> Resampling...\\n------- Output File %s:\\n' "$OUT"
        [[ -n "${{FAKE_SWARP_FAIL:-}}" ]] && exit 0
        [[ -f "${{OUT%.fits}}.head" ]] && {{ cat "${{OUT%.fits}}.head"; echo; }} >> {tmp_path}/swarp_heads.log
        if [[ "$HEADER_ONLY" == Y ]]; then  # the grid: the first frame's WCS, 10 px more on each side
            {sys.executable} -c "
        import sys
        from astropy.io import fits
        frame = fits.getheader(sys.argv[1])
        grid = fits.Header()
        grid['SIMPLE'], grid['BITPIX'], grid['NAXIS'] = True, -32, 2
        grid['NAXIS1'], grid['NAXIS2'] = frame['NAXIS1'] + 20, frame['NAXIS2'] + 20
        for key in ('CTYPE1', 'CTYPE2', 'CRVAL1', 'CRVAL2', 'CD1_1', 'CD1_2', 'CD2_1', 'CD2_2'):
            grid[key] = frame[key]
        grid['CRPIX1'], grid['CRPIX2'] = frame['CRPIX1'] + 10, frame['CRPIX2'] + 10
        open(sys.argv[2], 'w').write(grid.tostring())
        " "${{INPUTS[0]}}" "$OUT"
        elif [[ "$COMBINE" == N ]]; then
            for INPUT in "${{INPUTS[@]}}"; do
                NAME="$(basename "${{INPUT%.fits}}")"
                cp "$INPUT" "$RDIR/$NAME.resamp.fits"
                cp "$INPUT" "$RDIR/$NAME.resamp.weight.fits"
            done
        else  # the "stack": the first frame and its weight map (real FITS, on the grid)
            cp "${{INPUTS[0]}}" "$OUT"
            WIN="${{INPUTS[0]%.fits}}.weight.fits"
            if [[ -f "$WIN" ]]; then cp "$WIN" "$WOUT"; else cp "${{INPUTS[0]}}" "$WOUT"; fi
        fi
        """))
    (bindir / "swarp").chmod(0o755)
    return bindir, tmp_path / "swarp_calls.log"


def run_astromatic(script, args, cwd, fake_swarp, **env):
    bindir, _ = fake_swarp
    environment = {**os.environ, "PATH": f"{bindir}:{os.environ['PATH']}", "ASTROPYPE_PYTHON": sys.executable, **env}
    return subprocess.run(["bash", str(script), *args], cwd=cwd, env=environment, capture_output=True,
                          text=True, timeout=60)


def swarp_calls(fake_swarp) -> list:
    """(working directory, arguments) of every fake SWarp call."""
    return [tuple(line.split(" :: ")) for line in fake_swarp[1].read_text().splitlines()]


def test_resample_sh(frames, fake_swarp):
    work = frames[0].parent.parent
    (work / "resampled").mkdir()
    (work / "resampled" / "old.resamp.fits").write_text("an earlier run")
    result = run_astromatic(RESAMPLE_SH, ["--nthreads", "6", "--resampling", "LANCZOS2", "--center",
                                          "21:29:58,+12:10:01", "--size", "8000,6000",
                                          *[f"reduced/{f.name}" for f in frames]], work, fake_swarp)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "resampled: 2 of 2 frames" in result.stdout and "\x1b" not in result.stdout
    assert "> Resampling" not in result.stdout
    resampled = work / "resampled"
    assert sorted(f.name for f in resampled.iterdir()) == sorted(
        [f"{f.stem}.resamp.fits" for f in frames] + [f"{f.stem}.resamp.weight.fits" for f in frames] + ["grid.head"])
    grid = (resampled / "grid.head").read_text().splitlines()  # the header as 80-character lines up to END
    assert grid[3].startswith("NAXIS1  =") and grid[-1].strip() == "END" and all(len(line) == 80 for line in grid)
    # every resampled frame and weight map covers the whole grid, the frame 10 px in from its edges
    head = fits.Header.fromtextfile(str(resampled / "grid.head"))
    for frame in frames:
        for name in (f"{frame.stem}.resamp.fits", f"{frame.stem}.resamp.weight.fits"):
            data, header = fits.getdata(resampled / name, header=True)
            assert data.shape == (head["NAXIS2"], head["NAXIS1"]) and header["CRPIX1"] == head["CRPIX1"]
            np.testing.assert_array_equal(data[10:-10, 10:-10], fits.getdata(frame))
            assert not data[:10].any() and not data[:, -10:].any()
    assert "2 resampled frames on the full grid" in result.stdout
    (grid_call, resample_call) = swarp_calls(fake_swarp)
    for cwd, args in (grid_call, resample_call):
        assert Path(cwd).resolve() == resampled.resolve()
        assert all(str(frame.resolve()) in args for frame in frames)  # absolute, SWarp runs in resampled/
        assert "-NTHREADS 6" in args and "-RESAMPLING_TYPE LANCZOS2" in args and "-WRITE_XML N" in args
    assert "-HEADER_ONLY Y" in grid_call[1] and "-CENTER 21:29:58,+12:10:01" in grid_call[1]
    assert "-IMAGE_SIZE 8000,6000" in grid_call[1] and "-CENTER_TYPE MANUAL" in grid_call[1]
    assert "-COMBINE N" in resample_call[1] and "-DELETE_TMPFILES N" in resample_call[1]
    # the resampling read the grid as the header of its (unwritten) output image
    assert (fake_swarp[1].parent / "swarp_heads.log").read_text().strip() == (resampled / "grid.head").read_text().strip()


def test_resample_sh_defaults_and_failure(frames, fake_swarp):
    work = frames[0].parent.parent
    result = run_astromatic(RESAMPLE_SH, [*map(str, frames)], work, fake_swarp)
    assert result.returncode == 0, result.stdout + result.stderr
    grid_args = swarp_calls(fake_swarp)[0][1]
    assert "-CENTER_TYPE ALL" in grid_args and "-IMAGE_SIZE 0" in grid_args
    assert "-RESAMPLING_TYPE" not in grid_args  # swarp.conf decides
    failed = run_astromatic(RESAMPLE_SH, ["--outdir", "other", *map(str, frames)], work, fake_swarp,
                            FAKE_SWARP_FAIL="1")
    assert failed.returncode == 1 and "did not write the grid" in failed.stdout
    assert not (work / "other" / "grid.head").exists()
    assert run_astromatic(RESAMPLE_SH, [], work, fake_swarp).returncode == 1  # no frames


def test_coadd_sh(frames, fake_swarp):
    work = frames[0].parent.parent
    assert run_astromatic(RESAMPLE_SH, [*map(str, frames)], work, fake_swarp).returncode == 0
    result = run_astromatic(COADD_SH, ["--name", "run_V1", "--nthreads", "6", "--combine", "AVERAGE"], work,
                            fake_swarp)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "stack written" in result.stdout and "\x1b" not in result.stdout
    coadd = work / "coadd"
    assert sorted(f.name for f in coadd.iterdir()) == ["run_V1.fits", "run_V1.weight.fits"]  # run_V1.head removed
    cwd, args = swarp_calls(fake_swarp)[-1]
    assert Path(cwd).resolve() == coadd.resolve()
    resampled = sorted((work / "resampled").glob("*.resamp.fits"))
    assert len(resampled) == 2 and all(str(f.resolve()) in args for f in resampled)
    for option in ("-RESAMPLE N", "-SUBTRACT_BACK N", "-FSCALASTRO_TYPE NONE", "-COMBINE_TYPE AVERAGE",
                   "-NTHREADS 6", "-IMAGEOUT_NAME run_V1.fits", "-WEIGHT_TYPE MAP_WEIGHT"):
        assert option in args
    weights = ",".join(str(f.resolve()).replace(".resamp.fits", ".resamp.weight.fits") for f in resampled)
    assert f"-WEIGHT_IMAGE {weights}" in args
    heads = (fake_swarp[1].parent / "swarp_heads.log").read_text()
    assert heads.count("NAXIS1") == 2  # the resampling and the coadd both used the grid
    assert "-HEADER_ONLY" not in args and "-CENTER" not in args  # the grid decides


def test_coadd_sh_needs_the_resampling(frames, fake_swarp):
    work = frames[0].parent.parent
    result = run_astromatic(COADD_SH, [], work, fake_swarp)
    assert result.returncode == 1 and "run the resampling first" in result.stdout
    (work / "resampled").mkdir()
    (work / "resampled" / "a.resamp.fits").write_text("x")
    result = run_astromatic(COADD_SH, [], work, fake_swarp)
    assert result.returncode == 1 and "no grid" in result.stdout
    (work / "resampled" / "grid.head").write_text("END\n")
    result = run_astromatic(COADD_SH, ["--outdir", "other"], work, fake_swarp, FAKE_SWARP_FAIL="1")
    assert result.returncode == 1 and "SWarp did not write" in result.stdout
    assert not (work / "other" / "coadd.head").exists()
    assert "-WEIGHT_TYPE NONE" in swarp_calls(fake_swarp)[-1][1]  # a.resamp.weight.fits missing


def test_flux_scales_normalised_to_the_runs_median(tmp_path):
    """SCAMP's FLXSCALE (SOLVE_PHOTOM Y) is relative to MAGZERO_OUT (~0.017 for these frames): divided by
    the run's median (per PHOTINST) it is ~1 and the pixels stay in ADU; SCAMP's value goes to FLXSCRAW."""
    catalogs = tmp_path / "astrometry"
    catalogs.mkdir()
    frames, raw = [], {"001": 0.0165, "002": 0.0170, "003": 0.0160, "004": 0.0}  # 004: not solved
    for number, value in raw.items():
        frame = write_frame(tmp_path / "reduced" / f"m33_r_qhy_20261202_{number}.fits")
        (catalogs / f"{frame.stem}.head").write_text(
            SCAMP_HEAD.format(ra=SOLVED_RA).replace("ASTRRMS2", f"FLXSCALE= {value!r} / x\nPHOTINST= 1 / x\nASTRRMS2"))
        write_ldac(catalogs / f"{frame.stem}.ldac")
        frames.append(frame)
    for _ in range(2):  # a rerun gives the same
        astrometry.solve_headers(frames, catalogs)
    headers = [fits.getheader(f) for f in frames]
    assert [h["FLXSCALE"] for h in headers] == pytest.approx([1.0, 0.0170 / 0.0165, 0.0160 / 0.0165, 1.0])
    assert headers[1]["FLXSCRAW"] == pytest.approx(0.0170) and "FLXSCRAW" not in headers[3]
    table = (catalogs / "quality.txt").read_text().splitlines()
    assert table[0].split()[-1] == "FLXSCALE" and table[2].split()[-1] == "1.0303"

    # two filters in one set of solutions: each normalised to its own median
    solutions = {"g1": fits.Header({"FLXSCALE": 0.02, "PHOTINST": 1}), "g2": fits.Header({"FLXSCALE": 0.04, "PHOTINST": 1}),
                 "r1": fits.Header({"FLXSCALE": 0.5, "PHOTINST": 2})}
    assert astrometry.normalize_flux_scales(solutions) == pytest.approx({"g1": 2 / 3, "g2": 4 / 3, "r1": 1.0})


def test_scamp_solves_the_photometry():
    conf = (astrometry.ASTROMATIC_DIR / "scamp.conf").read_text()
    assert re.search(r"^SOLVE_PHOTOM\s+Y\b", conf, re.M)
    assert "FLXSCRAW" in (astrometry.ASTROMATIC_DIR / "resample.sh").read_text()  # kept in the resampled header


def test_list_solved(frames, tmp_path):
    head = tmp_path / "x.head"
    head.write_text(SCAMP_HEAD.format(ra=SOLVED_RA).replace("ASTRRMS2", "FLXSCALE=   0.0 / x\nASTRRMS2"))
    with fits.open(frames[0], mode="update") as hdul:
        astrometry.apply_wcs(hdul[0].header, astrometry.read_scamp_head(head))
    assert astrometry.is_solved(frames[0]) and not astrometry.is_solved(frames[1])
    assert fits.getheader(frames[0])["FLXSCALE"] == 1.0  # SCAMP's 'not computed' 0 would make SWarp warn
    result = subprocess.run([sys.executable, "-m", "astroreduce.astrometry", "--list-solved", *map(str, frames)],
                            capture_output=True, text=True)
    assert result.stdout.split() == [str(frames[0])]


def _solve_only_first(fake_tools):
    """SCAMP solves only the first frame: the fake writes .head files for the .ldac it gets; drop one."""
    bindir, _, head = fake_tools
    scamp = bindir / "scamp"
    scamp.write_text(scamp.read_text().replace(
        '*.ldac) printf \'%s\' "$HEAD" > "${1%.ldac}.head" ;;',
        '*_001.ldac) printf \'%s\' "$HEAD" > "${1%.ldac}.head" ;;'))


def run_pipeline_sh(work, tmp_path, fake_tools, fake_swarp, *options):
    bindir, _, head = fake_tools
    env = {**os.environ, "PATH": f"{fake_swarp[0]}:{bindir}:{os.environ['PATH']}", "HEAD": head}
    return subprocess.run([*command(work, python=sys.executable), "--no-reduction", *options], cwd=tmp_path,
                          env=env, capture_output=True, text=True, timeout=120)


def test_script_runs_wcs_resampling_background_and_coadd(frames, tmp_path, fake_tools, fake_swarp, tmp_refcat_dir,
                                                         vizier):
    """pipeline.sh after the reduction (--no-reduction): WCS on both frames,
    SCAMP solves only the first, SWarp resamples that one, the coadd stacks
    the resampled frame (the background step: test_background)."""
    work = frames[0].parent.parent
    config = {"nproc": 3, "delete_tmp": False,
              "wcs": {"enabled": True, "server": vizier["host"]},
              "resampling": {"enabled": True, "ra": "21:29:58", "dec": "+12:10:01", "width": 5000,
                             "method": "lanczos3"},
              "background": {"enabled": False},
              "coadd": {"enabled": True, "combine": "median"}}
    settings = shell_settings(config)
    assert "RESAMPLE=1" in settings and "BACKGROUND=0" in settings and "COADD=1" in settings
    assert "KEEP_RESAMPLED=1" in settings
    assert "RESAMPLE_ARGS=(--center 21:29:58,+12:10:01 --size 5000,5000 --resampling LANCZOS3)" in settings
    assert "COADD_ARGS=(--combine MEDIAN)" in settings
    (work / "config.yaml").write_text(yaml.safe_dump(config))
    _solve_only_first(fake_tools)
    result = run_pipeline_sh(work, tmp_path, fake_tools, fake_swarp)
    assert result.returncode == 0, result.stdout + result.stderr
    out = result.stdout
    assert "resampling the 1 of 2 frames SCAMP solved" in out and "pipeline finished" in out
    assert out.index("Resampling") < out.index("Coadd") and "Background ###" not in out
    grid_call, resample_call, coadd_call = swarp_calls(fake_swarp)
    assert frames[0].name in resample_call[1] and frames[1].name not in resample_call[1]
    assert "-NTHREADS 3" in resample_call[1] and "-IMAGE_SIZE 5000,5000" in grid_call[1]
    assert "-COMBINE_TYPE MEDIAN" in coadd_call[1] and "-NTHREADS 3" in coadd_call[1]
    assert f"{frames[0].stem}.resamp.fits" in coadd_call[1]
    assert (work / "coadd" / f"{work.name}.fits").exists()
    for name in (f"{work.name}.tif", f"{work.name}.weight.tif"):  # also as TIFFs, for Photoshop
        assert (work / "coadd" / name).exists() and f"TIFF written: coadd/{name}" in out
    assert (work / "resampled" / f"{frames[0].stem}.resamp.fits").exists()  # kept: Delete tmp files off
    assert (work / f"{work.name}.log").read_text().count("stack written") == 1

    # the existing resampled frames stacked again, another way
    config["coadd"]["combine"] = "average"
    (work / "config.yaml").write_text(yaml.safe_dump(config))
    result = run_pipeline_sh(work, tmp_path, fake_tools, fake_swarp, "--no-wcs", "--no-resample", "--no-background")
    assert result.returncode == 0, result.stdout + result.stderr
    assert "Resampling" not in result.stdout and "Background ###" not in result.stdout
    calls = swarp_calls(fake_swarp)
    assert len(calls) == 4 and "-COMBINE_TYPE AVERAGE" in calls[-1][1]


def test_script_deletes_resampled_frames_after_the_coadd(frames, tmp_path, fake_tools, fake_swarp, tmp_refcat_dir,
                                                         vizier):
    work = frames[0].parent.parent
    config = {"nproc": 1, "wcs": False, "resampling": True, "coadd": True}  # delete_tmp: on by default
    (work / "config.yaml").write_text(yaml.safe_dump(config))
    result = run_pipeline_sh(work, tmp_path, fake_tools, fake_swarp)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "WCS step off: resampling with the telescope's WCS" in result.stdout
    assert "resampled frames deleted" in result.stdout and not (work / "resampled").exists()
    assert (work / "coadd" / f"{work.name}.fits").exists()
    assert len(swarp_calls(fake_swarp)) == 3

    # resampling only: the resampled frames are the result, so they stay
    (work / "config.yaml").write_text(yaml.safe_dump({**config, "coadd": False}))
    result = run_pipeline_sh(work, tmp_path, fake_tools, fake_swarp)
    assert result.returncode == 0, result.stdout + result.stderr
    assert len(list((work / "resampled").glob("*.resamp.fits"))) == 2 and "Coadd" not in result.stdout

    # coadd without resampled frames: the run fails
    (work / "config.yaml").write_text(yaml.safe_dump({**config, "resampling": False}))
    import shutil

    shutil.rmtree(work / "resampled")
    result = run_pipeline_sh(work, tmp_path, fake_tools, fake_swarp)
    assert result.returncode != 0 and "run the resampling first" in result.stdout


def test_configs_from_before_the_split_still_stack():
    """Before 0.2 the Resampling tab also stacked, with its combine type."""
    old = shell_settings({"resampling": {"enabled": True, "method": "LANCZOS3", "combine": "CLIPPED"}})
    assert "RESAMPLE=1" in old and "COADD=1" in old and "BACKGROUND=0" in old
    assert "RESAMPLE_ARGS=(--resampling LANCZOS3)" in old and "COADD_ARGS=(--combine CLIPPED)" in old
    assert "COADD=0" in shell_settings({"resampling": {"enabled": False, "combine": "CLIPPED"}})
    assert "COADD=0" in shell_settings({"resampling": True, "coadd": False})


# --------------------------------------------------- hot-pixel weight maps


def _weight_map(frame: Path) -> Path:
    from astropype.hotpixel import weight_name

    path = weight_name(frame)
    fits.writeto(path, np.ones(fits.getdata(frame).shape, dtype=np.uint8))
    return path


def test_wcs_sh_uses_weight_maps(frames, tmp_path, fake_tools, tmp_refcat_dir, vizier):
    weight = _weight_map(frames[0])  # only the first frame has one
    result = run_wcs([*frames, weight], frames[0].parent.parent, tmp_refcat_dir, fake_tools, vizier["host"])
    assert result.returncode == 0, result.stdout + result.stderr
    calls = (tmp_path / "sex_calls.log").read_text().splitlines()
    assert len(calls) == 2  # the weight map given as a file is not a frame
    assert f"-WEIGHT_TYPE MAP_WEIGHT -WEIGHT_IMAGE {weight}" in calls[0]
    assert "-WEIGHT_TYPE NONE" in calls[1] and "WEIGHT_IMAGE" not in calls[1]
    assert f"weights: {weight.name}" in result.stdout


def test_resample_sh_uses_weight_maps_of_all_frames(frames, fake_swarp):
    work = frames[0].parent.parent
    weights = [_weight_map(frames[0])]
    result = run_astromatic(RESAMPLE_SH, [*map(str, frames)], work, fake_swarp)
    assert result.returncode == 0, result.stdout + result.stderr
    assert all("-WEIGHT_TYPE NONE" in args for _, args in swarp_calls(fake_swarp))  # not every frame has one
    assert "only 1 of 2 frames have a weight map" in result.stdout

    weights.append(_weight_map(frames[1]))
    result = run_astromatic(RESAMPLE_SH, [*map(str, frames), *map(str, weights)], work, fake_swarp)
    assert result.returncode == 0, result.stdout + result.stderr
    _, resample_call = swarp_calls(fake_swarp)[-1]
    expected = ",".join(str(w.resolve()) for w in weights)
    assert f"-WEIGHT_TYPE MAP_WEIGHT -WEIGHT_IMAGE {expected}" in resample_call
    assert resample_call.count(".weight.fits") == 3  # the two maps and the (unwritten) grid's WEIGHTOUT_NAME


def test_script_leaves_weight_maps_out_of_the_frames(frames, tmp_path, fake_tools, fake_swarp, tmp_refcat_dir, vizier):
    work = frames[0].parent.parent
    for frame in frames:
        _weight_map(frame)
    config = {"nproc": 1, "wcs": {"enabled": True, "server": vizier["host"]}, "resampling": {"enabled": True},
              "coadd": {"enabled": True}}
    (work / "config.yaml").write_text(yaml.safe_dump(config))
    bindir, _, head = fake_tools
    env = {**os.environ, "PATH": f"{fake_swarp[0]}:{bindir}:{os.environ['PATH']}", "HEAD": head}
    result = subprocess.run([*command(work, python=sys.executable), "--no-reduction"], cwd=tmp_path, env=env,
                            capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "resampling the 2 of 2 frames SCAMP solved" in result.stdout
    assert len((tmp_path / "sex_calls.log").read_text().splitlines()) == 2
    assert "-WEIGHT_TYPE MAP_WEIGHT" in fake_swarp[1].read_text()
