import pandas as pd


class BaseStrategy:
    def __init__(self, **params):
        self.params = params

    def generate_signals(self, bars: pd.DataFrame) -> pd.DataFrame:
        raise NotImplementedError
