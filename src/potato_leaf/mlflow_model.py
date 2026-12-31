"""The released model in the format of MLflow, which runs this file when it loads the model.

The model takes a table whose column `image` holds the bytes of one photograph per row. It returns the fields
of `Prediction`, with the label that each other classifier gives. It predicts through the same `Predictor` as
the service, which compares the files with their checksums and repeats the stored test answer before it
accepts a photograph.
"""

import io
from dataclasses import asdict

import mlflow
import pandas as pd

from potato_leaf.predict import Predictor, open_photo


class PotatoLeaf(mlflow.pyfunc.PythonModel):
    def load_context(self, context):
        self.predictor = Predictor(context.artifacts["bundle"])

    def predict(self, context, model_input: pd.DataFrame, params=None):
        rows = [asdict(self.predictor([open_photo(io.BytesIO(photo))])[0]) for photo in model_input["image"]]
        for row in rows:
            row |= row.pop("probabilities")
            row |= {f"label_{kind}": max(p, key=p.get) for kind, p in row.pop("others").items()}
        return pd.DataFrame(rows)


mlflow.models.set_model(PotatoLeaf())
