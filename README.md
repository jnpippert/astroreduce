# astroreduce

Desktop app (PySide6) for reducing astronomical images: an archive database,
calibration masters, hot-pixel and satellite masks, astrometry (SExtractor +
SCAMP) and stacking (SWarp). The reduction itself is done with
[astropype](https://github.com/jnpippert/astropype); satellites are masked in
[maskfits](https://github.com/jnpippert/maskfits).

## Installation

```bash
pip install astroreduce        # pulls astropype and maskfits from PyPI
```

SExtractor, SCAMP and SWarp are separate programs and must be on the PATH.

## Development

astroreduce, astropype and maskfits side by side, all editable in one
environment, so changes in any of them show up at once:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ../astropype -e ../maskfits -e ".[dev]"
pytest            # runs in parallel via pytest-xdist (-n auto)
pytest -n 0       # serial, for debugging
```

GUI tests run headless (`QT_QPA_PLATFORM=offscreen`) through pytest-qt.

## Usage

```bash
astroreduce
```

### Selection

The **Selection** step decides which light frames are loaded into the pipeline,
straight from the database: pick a target, then a filter and exposure time it
was observed with (each with frame count and total exposure), and tick the
nights to include. The run's `config.yaml` gets the target, filter, exposure
time, nights and the list of light files (`lights`). The queries behind it are
in `astroreduce.archive` (`observed_objects`, `observed_filters`,
`observed_exptimes`, `observed_nights`, `select_light_frames`).

### Running the pipeline

**Run Pipeline** creates `<location>/<object>_<filter>_<date>_V<n>/` with the
run's `config.yaml` and runs the one pipeline script on it,
`src/astroreduce/pipeline.sh`: basic reduction (Python), astrometry (SExtractor
+ SCAMP), resampling (SWarp), background, coadd (SWarp) - every setting comes
from `config.yaml`. Its
output scrolls in the log panel; the status bar shows the current step; the
stack (or the first reduced frame) opens in the preview when it is done.
Re-run a work directory from a terminal (the log's first lines give the exact
command):

```bash
bash src/astroreduce/pipeline.sh <work dir> --python .venv/bin/python
```

Options: `--nproc N`, `--no-reduction` (redo astrometry and stack on the
existing `reduced/`), `--no-mask`, `--no-wcs`, `--no-resample`,
`--no-background`, `--no-coadd`; `--help` lists them. E.g.
`--no-reduction --no-wcs --no-resample` stacks the kept `resampled/` frames
again (after changing the combine type in `config.yaml`).
Everything the script prints (every step, also the later external tools) is
appended to `<work dir>.log` in the work directory (e.g.
`m15_r_20261210_V1/m15_r_20261210_V1.log`), together with the app's
start and end messages. In the log panel, warnings are orange, errors red and
finished steps green.
The file browser lists every file; clicking a FITS image opens it, clicking a
text file (`.head`, `quality.txt`, the log, `config.yaml`, …) shows it.
Right-click in the file browser: **Inspect header** (of `.ldac` catalogues too), **Copy** / **Paste** (also
with the Finder), **Rename…**, **Delete…** (to the Trash); cmd/shift-click selects
several. Deleting or renaming archive frames updates the database to match.
Pipeline frames keep the path and name of their archive original in the header
(`ORIGPATH`, `ORIGFILE`); when you delete them, **Delete from archive** (unticked
by default) also moves those originals to the Trash and out of the database.

The file browser switches to the run's directory; its **Work** and **Master**
buttons jump back to it (the latest run, also after a restart) or to the
master-file directory. The pipeline location is remembered too.

**❚❚** next to Run pauses a running pipeline (everything the script started is
stopped) and **▶** continues it. The lamp at the top right shows the state:
STANDBY (teal), RUNNING (blinking green), PAUSED (amber).

**Cores** (next to the tmp options, remembered between sessions) sets how
many worker processes the reduction uses (`nproc` in `config.yaml`; from a
terminal `python -m astroreduce.pipeline config.yaml -p 8` overrides it). Each
worker holds a few full frames in memory, ~250 MB each for the QHY600.

The script's first step is the basic reduction, `python -m astroreduce.pipeline
config.yaml` (after autoreduce.py):

1. master bias from the database's bias frames (coldest first, up to 20)
2. master dark with the lights' exposure time, bias subtracted
3. master flat per light night from the closest night with sky flats in the
   filter (or the night set in the Flat tab), bias subtracted, scaled with 2D
   sky models and normalised; flats with a median outside 1000–60000 ADU
   (empty or saturated) are left out
4. lights: overscan, crop, − bias, − dark, ÷ flat, 180° rotation of frames
   taken after a meridian flip (`TRACK = 1`)

Archive frames are copied, never changed. Every frame gets the Overscan and
Crop regions of the camera profile; masters are combined with the method of
the Bias/Dark/Flat tab (default kappa-sigma clipping, κ = 3, 5 iterations;
or median, mean) and 3×3
median filtered. A step that is switched off or has no frames is skipped with
a warning. Masters go to `~/.astroreduce/master/` (change it in **Settings ▸
Preferences**; `qhy_masterbias.fits`,
`qhy_masterdark_<t>s.fits`, `qhy_masterflat_<filter>_<night>.fits`: every
master starts with the camera profile's `file_prefix`, the prefix of its
archive files, so several cameras can share the folder), next to the
database, and are reused by later runs (in any pipeline location) made with the same settings. The reduced lights end up in
`reduced/`, the log in `<work dir>.log`; intermediate files in `tmp/` are
removed unless **Delete tmp files** is off.

The second step, when the **WCS** tab is ticked (remembered), is the astrometric
solution, `astromatic/wcs.sh` (after qhyreduce's wcs.sh). SCAMP alone computes
the WCS:

1. SExtractor: a FITS_LDAC catalogue per reduced frame → `astrometry/<frame>.ldac`
2. SCAMP: one solution for all frames against Gaia DR3 → `astrometry/<frame>.head`
3. `python -m astroreduce.astrometry`: the solution replaces each frame's
   telescope WCS (with SCAMP's distortion terms), plus `SEEING` (median stellar
   FWHM, arcsec), `EPSILON` (median ellipticity) and `NSOURCES` (stars,
   CLASS_STAR > 0.8); a table of all frames goes to `astrometry/quality.txt`

The configs (`sex.conf`, `sex.param`, `default.nnw`, `scamp.conf`,
`swarp.conf`) exist once, in `src/astroreduce/astromatic/`: every run uses
them (no copies per run), so edit them there. The app's settings (cores,
VizieR server, resampling, ...) are passed as command-line options.
SCAMP's check plots (`scamp.conf` CHECKPLOT_*) go into `astrometry/` when
SCAMP is built with PLplot. The tools are found
on the PATH and in `~/.local/bin`, `/opt/homebrew/bin`.

**Reference stars** (Gaia DR3; same positions as EDR3, and the VizieR mirrors
only serve DR3), in this order:

1. the cache `~/.astroreduce/refcat/` (change it in **Settings ▸ Preferences**):
   a catalogue that covers the field → SCAMP reads the file, no network;
2. otherwise SCAMP downloads the stars itself: from the **VizieR server**
   chosen in the WCS tab (default Strasbourg), else from the next mirror that
   answers (CfA, IDIA, NAOJ, China-VO); the catalogue is kept in the cache.
   Each server gets a quick test request first (up to 60 s), so dead ones are
   skipped. Set `ASTROPYPE_VIZIER_SERVERS=host1,host2` to replace the mirror
   list (empty = only the chosen server).

SCAMP must be 2.15.1 or newer to use the mirrors: older versions send no
User-Agent, which IDIA rejects. The SCAMP in `~/.local/bin` is built from
source with PLplot, so its check plots (`fgroups_1.png`, `distort_1.png`,
`astr_referror2d_1.png`, ...) land in `astrometry/`.

**Check** in the WCS tab tells whether SCAMP can download stars from the chosen server. From a
terminal:

```bash
python -m astroreduce.refcat check --all
```

### Resampling, Background and Coadd (SWarp)

After the WCS step the frames go through three tabs, in this order:

1. **Resampling**: SWarp (`astromatic/resample.sh`) puts every frame SCAMP
   solved onto one common grid, without stacking:
   `resampled/<frame>.resamp.fits` plus `<frame>.resamp.weight.fits`, and the
   grid itself as `resampled/grid.head`. Like a single-frame coadd, every
   resampled frame covers the whole grid (centre and size below): all have
   the same size and WCS, so a star sits on the same pixel in every frame
   (outside a frame's own footprint: value 0, weight 0). Frames SCAMP could not solve are left
   out (with the WCS step off, all frames are resampled with the telescope's
   WCS).
   - **RA / Dec**: centre of the grid; empty = the centre of all frames.
   - **Image Size**: in pixels; `auto` = everything the frames cover.
   - **Resampling Method**: LANCZOS3 (default), LANCZOS2/4, BILINEAR, NEAREST.
2. **Background**: the background of every resampled frame is fitted and
   subtracted (`astroreduce.background`, needs maskfits), in one of two
   **Modes**:

   **Relative to a reference** (default), also for a target that fills the
   frame, where no frame has empty sky to fit:
   - The **reference** is the median stack of all resampled frames, by SWarp
     onto the grid (`astromatic/coadd.sh --combine MEDIAN`):
     `background/reference.fits` and its weight map. It is kept after the
     run, also with Delete tmp files.
   - Or **Reference**: a file, e.g. another night's
     `background/reference.fits`. All nights fitted against one reference
     match each other. It must be on the same grid (same RA / Dec, Image Size
     and pixel scale in Resampling), which is checked. It is linked into the
     run as `background/external_reference.fits`. With **Reuse its source
     mask** (default) the reference night's `source_mask.fits` next to it is
     taken over and maskfits does not open; without one there it opens as
     usual.
   - maskfits opens on the reference: mask the sources, quick export, close.
     This mask only sets the **reference background**: one polynomial
     fitted to the reference's unmasked pixels, once for all frames.
   - The **background window** fits each frame against the reference:
     `frame = scale x reference + offset`, the offset a polynomial, fitted to
     64 x 64 px block medians of all covered pixels
     (no source mask). The target is in the frame and in the reference
     alike, so it cancels, and its range of brightness pins down the scale
     (transparency). The fit starts from a robust (least absolute
     deviations) fit, so blocks that differ from the reference (a satellite
     trail on the target) cannot tilt or rescale it before the clipping.
     The panels show the light, the background that will be
     subtracted (offset + scale x reference background) and the residual of
     the fit (light - scale x reference - offset), which is noise wherever the
     fit holds, on the target too. **Show Clipped Blocks** (M) masks the
     blocks the clipping rejected (satellites, variable stars, ...).
   - Subtracted: offset + scale x reference background (`BKGMODE =
     'relative'`, `BKGSCALE` in the header). Every frame then holds scale x
     (target + what the reference background leaves): the backgrounds match.
     Only the absolute level stays as good as the reference background, which
     matters when even the reference has no empty sky.

   **Per frame**, for fields with plenty of empty sky:
   - maskfits opens on the first resampled frame: mask its sources yourself
     (draw, or maskfits' automask), **quick export** (Ctrl+S), close maskfits.
     The mask goes to `background/source_mask.fits` and applies to every
     frame, as they all cover the same grid.
   - Then the **background window** shows one frame after the other, turned
     by 90° when it is taller than wide so the panels use the screen: the
     light at the top, its background model below and the residual (light -
     model) at the bottom, all three in the same colormap (coolwarm). The
     model is a polynomial fitted to the medians of 64 x 64 px blocks of the
     unmasked pixels with 3-sigma clipping. **Show Mask** (M) shows or hides
     the source mask.

   The polynomial (in both modes, for the frames and the reference
   background) is **Constant**, **Linear gradient** or **Degree 2** to **5**
   (all terms x^i y^j with i + j up to the degree, for curved backgrounds;
   with only a few blocks, e.g. the edges around a big target, a high degree
   bends freely, so check the residual). A linear gradient can point any way:
   the window shows its strength per 1000 px and its direction (0° = the
   frame's +x, counterclockwise, and where that points on the turned
   screen); for higher degrees the slope at the centre. The header gets
   `BKGGRAD` and `BKGANGLE`.

   In both modes, **Accept** (Return) loads the next frame and **Back**
   (Backspace) the one before. The models go into `background/models.yaml`
   after every frame; closing the window early leaves the remaining frames
   as they are. The models are subtracted from `resampled/*.resamp.fits` in
   place (`BKGSUB = T` and the coefficients `BKGC0..` in the header, so a
   rerun never subtracts twice). Run configs from before 0.3 (no mode) fit
   per frame.

   Without the window: `python -m astroreduce.background fit --auto --order 1
   [--reference background/reference.fits --ref-order 0] --models
   background/models.yaml resampled/*.resamp.fits` (the reference from
   `python -m astroreduce.background reference --out background/reference.fits
   resampled/*.resamp.fits`).
3. **Coadd**: SWarp (`astromatic/coadd.sh`) stacks the resampled frames onto
   exactly that grid (no second resampling, no background subtraction) into
   `coadd/<work dir>.fits` plus its weight map `coadd/<work dir>.weight.fits`.
   When the run finishes, the stack opens. Needs **Resampling** ticked too.
   - **Combine**: MEDIAN (default), AVERAGE, WEIGHTED, CLIPPED, MIN, MAX, SUM.

Both SWarp steps use `astromatic/swarp.conf`; resampling and coadd in two
steps give the same stack as one SWarp run. SWarp and SCAMP use the **Cores**
setting; SExtractor runs on one thread (more only bring the ATLAS warning, not
speed). After the coadd the resampled frames are deleted unless *Delete tmp
files* is off; without the Coadd step they always stay (they are the
result).

### Hot Pixel menu

Hot pixels sit at fixed places on the sensor, so they stay in every dark and
in the master dark. Subtracting the master dark removes only their mean
signal; their extra noise and flicker remain, so they are masked instead.

- **Create Mask…** lists the darks in the database. The longest darks are
  selected by default, because hot pixels stand out most in them. The selected
  darks are combined into a temporary master (median by default, so a cosmic
  ray in one dark is not taken for a hot pixel). A pixel more than **kappa**
  robust sigma above the median of its **box** × box neighbourhood is hot.
  **Cold pixels** (that far below) can be masked too. The mask is saved in
  `<master dir>/<prefix>_hotpixel.fits` (`qhy_hotpixel.fits`; a new mask
  replaces the old one) and, with *Use this mask in the pipeline* ticked,
  becomes the current mask. Made with `python -m astropype.hotpixel`, which
  also runs on its own.
- **Set Mask…** picks an existing mask; **No Mask** clears it;
  **Show Current Mask** opens it in the viewer.

A run uses the current mask when *Hot Pixel Mask* is ticked in the **Mask**
tab (see below). The mask has the full raw size (no overscan, no crop) and is 1 for good
pixels and 0 for hot pixels. The pipeline copies it as
`<frame>.weight.fits` next to every light right after renaming, then crops
and rotates (TRACK = 1) it together with the light, giving
`reduced/<frame>.weight.fits`. SExtractor (`-WEIGHT_TYPE MAP_WEIGHT`) and
SWarp use these weight maps, so masked pixels never enter the catalogues or
the stack, while the pixel values of the frames stay untouched.

The mask header records the darks, exposure time, temperature, readout
mode, gain setting, kappa and the number of masked pixels. A mask fits only
the temperature and gain setting it was made with.

### Mask tab

What goes into the weight maps `reduced/<frame>.weight.fits` that SExtractor
and SWarp use (tab off: no weight maps):

- **Hot Pixel Mask**: the Hot Pixel menu's mask (its name is shown below
  the box), copied for every light right after renaming, as above. A run
  with this ticked but no mask is refused.
- **Mask Satellites**: after the reduction, the pipeline opens
  [maskfits](https://github.com/jnpippert/maskfits) in satellite mode on all
  reduced frames and waits. Draw over satellite trails (or anything else to
  leave out) and **quick export** (Ctrl+S) the mask of each such frame, then
  close maskfits. Each exported mask (`mask_<frame>.fits`, 1 = keep,
  0 = masked) is multiplied onto its frame's weight map and moved to
  `masks/`; frames without a mask keep their weight map. Without *Hot Pixel
  Mask* the weight maps start as 1 everywhere. maskfits is looked up on the
  PATH and in the usual install places (shown in the tab). The run then goes
  on with the WCS, resampling and coadd. `pipeline.sh --no-mask` skips maskfits on a
  rerun.
- **Saturated Pixels**: pixels of a raw light at or above the saturation
  **Level** get weight 0 in its first weight map, so they never enter the
  catalogues or the stack (their true value is unknown). The level defaults
  to `saturation` (raw ADU) in the camera profile - 65534 for the QHY600M Pro,
  which clips one below the 16-bit maximum - and can be changed in the tab
  for a run. The weight map's header records it (`SATLEVEL`) and how many
  pixels reached it (`NSATUR`). Stars saturated in every frame get weight 0
  in all of them: in the stack their cores are then empty (value 0, weight
  0) instead of clipped.

### Image preview

- Scroll to zoom, drag to pan, **double-click** to reset zoom and pan. The target
  (`OBJECT`) is shown at the right of the bar above the image.
- Images open with the **Auto** stretch (as in N.I.N.A.): black point at median − 2.8 × 1.4826 MAD,
  white point at the maximum, and a midtones transfer function that puts the sky
  background at 20 % grey (Cuts ▸ Auto (`A`), Scale ▸ Auto). With other cuts the Auto
  stretch still keeps the background at 20 %.
- **Smooth** (Gaussian σ in px, NaN-safe) and **Bin** (N×N block mean) in the
  row above the image change only the display; they stay on while you browse
  to the next frame, and the pixel read-out keeps showing original pixel
  coordinates.
- **Color** menu: Grayscale, Viridis, Inferno, Coolwarm (the diverging
  blue-grey-red map of the background window, e.g. for residuals and
  background-subtracted frames), Midas Rainbow (banded, shows
  isophotes) and IsoPy (22–27 mag/arcsec² from the header's ZP and pixel
  scale, with an optional BG keyword), plus **Invert Colormap** (`I`). Leaving
  IsoPy restores your previous cuts. All but Coolwarm are ported from maskfits.

### Database menu

- **Update** (Ctrl+U) — scans the archive (`YYYYMMDD/qhy_*.fits`) for new nights and adds
  them to the database, including each frame's sky footprint (centre + 4 corners).
  Runs in the background; existing databases get footprints back-filled. The
  median of the whole frame is measured for every frame. **All-zero frames** (failed
  readouts) are never added: they are deleted from the archive, also ones already
  in the database. Afterwards
  the union outline of each target (overall and per filter) is traced and saved next
  to the database as `<database>_fields.pkl`, so the sky map never redoes it.
- **Inspect** (Ctrl+I) — filterable table of all frames plus a per-target summary.
  Double-click a frame to open it in the viewer. **Delete…** (or Del, or right-click)
  removes the selected frames from the database; tick **Delete from archive** to
  also move the files to the Trash. Deleted frames are not added again by Update.
- **Plot** (Ctrl+P) — Mollweide all-sky map of observed targets coloured by total exposure,
  one footprint outline per target (the union of its frames), with an exposure-depth
  map of the selected field built from the stored footprints.
  **Sky survey** puts a real sky image underneath (HiPS surveys from the CDS
  hips2fits service, as Stellarium/Aladin use them: DSS2 colour, Mellinger, 2MASS):
  an all-sky image for wide views and a sharp cutout of the visible region when
  zoomed in, so you can see how much of an object your footprints cover. Images are
  downloaded once, in the background, and kept in `~/.astroreduce/hips`; without
  a network connection the map works as before.
- **Locations…** — archive directory and database file (remembered between sessions).
