"""The released model in the format of MLflow, which runs this file when it loads the model.

The model takes a table whose column `image` holds the bytes of one photograph per row. It returns the answer of
the service, with the label that each other classifier gives. It predicts through the same `Predictor` as
the service, which compares the files with their checksums and repeats the stored test answer before it
accepts a photograph.
"""

import io

import mlflow
import pandas as pd

from potato_leaf.predict import Predictor, open_photo, public


class PotatoLeaf(mlflow.pyfunc.PythonModel):
    def load_context(self, context):
        self.predictor = Predictor(context.artifacts["bundle"])

    def predict(self, context, model_input: pd.DataFrame, params=None):
        rows = [public(self.predictor([open_photo(io.BytesIO(photo))])[0]) for photo in model_input["image"]]
        unknown = dict.fromkeys(self.predictor.classes, float("nan"))
        for row in rows:  # as in the service, a withheld diagnosis names no class and no probability
            del row["withheld"]
            row |= row.pop("probabilities") or unknown
            others = row.pop("others") or dict.fromkeys(self.predictor.others)
            row |= {f"label_{kind}": p and max(p, key=p.get) for kind, p in others.items()}
        return pd.DataFrame(rows)


mlflow.models.set_model(PotatoLeaf())
