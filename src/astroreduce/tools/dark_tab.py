from .combination_tab import CombinationTab


class DarkTab(CombinationTab):
    def __init__(self, parent=None):
        super().__init__("Dark", parent=parent, default_method="kappa")
