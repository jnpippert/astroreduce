"""Crop region tab: pre-filled from the loaded camera profile's 'crop'
region, editable by the user."""

from .region_tab import RegionTab


class CropTab(RegionTab):
    def __init__(self, parent=None):
        super().__init__("Crop", parent=parent)
