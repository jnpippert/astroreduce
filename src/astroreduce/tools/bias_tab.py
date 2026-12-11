from .combination_tab import CombinationTab


class BiasTab(CombinationTab):
    def __init__(self, parent=None):
        super().__init__("Bias", parent=parent, default_method="kappa")
