"""Right-side tools panel: each reduction-step tool lives in its own module
here as a CollapsibleSection subclass. To add a new tab, write a new module
with such a subclass and add it to AVAILABLE_TABS below.
"""

from .background_tab import BackgroundTab
from .base import CollapsibleSection
from .bias_tab import BiasTab
from .coadd_tab import CoaddTab
from .combination_tab import CombinationTab
from .crop_tab import CropTab
from .dark_tab import DarkTab
from .files_tab import FilesTab
from .flat_tab import FlatTab
from .mask_tab import MaskTab
from .overscan_tab import OverscanTab
from .profiles_tab import ProfilesTab
from .quality_tab import QualityTab
from .region_tab import RegionTab
from .resampling_tab import ResamplingTab
from .run_panel import RunPanel
from .selection_tab import SelectionTab
from .wcs_tab import WCSTab

AVAILABLE_TABS = [
    ProfilesTab,
    SelectionTab,
    OverscanTab,
    CropTab,
    BiasTab,
    DarkTab,
    FlatTab,
    MaskTab,
    WCSTab,
    QualityTab,
    FilesTab,
    ResamplingTab,
    BackgroundTab,
    CoaddTab,
]

__all__ = [
    "CollapsibleSection",
    "CombinationTab",
    "RegionTab",
    "ProfilesTab",
    "SelectionTab",
    "OverscanTab",
    "CropTab",
    "BiasTab",
    "DarkTab",
    "FlatTab",
    "MaskTab",
    "WCSTab",
    "QualityTab",
    "FilesTab",
    "ResamplingTab",
    "BackgroundTab",
    "CoaddTab",
    "RunPanel",
    "AVAILABLE_TABS",
]
