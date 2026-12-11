"""Overscan region tab: pre-filled from the loaded camera profile's
'overscan' region, editable by the user."""

from .region_tab import RegionTab


class OverscanTab(RegionTab):
    def __init__(self, parent=None):
        super().__init__("Overscan", parent=parent)
