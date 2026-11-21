"""Pipeline preprocessing untuk dataset klasifikasi (phishing).

Pemilik: A.
Aturan: fit() hanya pada data train; transform() dipakai untuk train dan test.
"""
import pandas as pd


class ClassificationPipeline:
    def fit(self, df: pd.DataFrame) -> "ClassificationPipeline":
        raise NotImplementedError

    def transform(self, df: pd.DataFrame):
        raise NotImplementedError
