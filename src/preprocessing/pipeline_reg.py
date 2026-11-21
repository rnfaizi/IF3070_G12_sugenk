"""Pipeline preprocessing untuk dataset regresi (rating pemain).

Pemilik: E.
Aturan: fit() hanya pada data train; transform() dipakai untuk train dan test.
"""
import pandas as pd


class RegressionPipeline:
    def fit(self, df: pd.DataFrame) -> "RegressionPipeline":
        raise NotImplementedError

    def transform(self, df: pd.DataFrame):
        raise NotImplementedError
