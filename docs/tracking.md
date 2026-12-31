# Experiments and released models in MLflow

`python -m potato_leaf.track` writes what the pipeline has measured and what the registry has decided into MLflow, where recipes can be compared side by side and a released model can be loaded by name. MLflow decides nothing. The [release rules](promotion.md) act on the evidence files and the registry, and MLflow repeats the outcome, so a mistake or an outage there never changes what is served. `tests/test_track.py` checks the statements on this page.

## What is recorded

| In MLflow | Content |
|---|---|
| Run | one measured training recipe, with its settings, its identifier and the commit of the code |
| Dataset of the run | the photographs, with the address and commit they come from and the checksum of the manifest |
| Metrics of the run | every quantity of the release rules, and the 95% intervals of accuracy and recall under each condition |
| File of the run | `evidence.npz`, the score of every held-out leaf, from which each release decision can be repeated |
| Model version | a released model with its signature, an example, the exact packages and a copy of the code |
| Tag `state` | served, earlier or withdrawn, as in the registry |
| Alias `served` | the version of the model that is served now |
| Tag `history` of the model | the checksum of the last line of the registry's history |

A run is recorded only if its settings produce the identifier that the evidence carries. Numbers of one recipe can therefore not end up beside the settings of another. The ten recipes are the linear layer, the SVM, the MLP and the random forest on the network, the last three on the measured descriptors, and three variations of the training photographs and the penalty.

## What holds

The command can be repeated at any time. A run is found again by a checksum of its evidence and a model by its identifier, so a repetition adds nothing. After each run of the command the alias names the model that the registry serves, also after a rollback, and also when somebody had moved the alias by hand. The command then downloads the served version and compares its files with the registry. `--check` does only this comparison, and exit code 2 says that the two disagree. The command also refuses a history that no longer contains the last line which MLflow has seen.

The model in MLflow predicts through the same code as the service, starts with the same checksum comparison and test answer, and gives the same probabilities. Its table also has the label that each of the other classifiers gives.

```python
import mlflow, pandas as pd

model = mlflow.pyfunc.load_model("models:/potato-leaf@served")
model.predict(pd.DataFrame({"image": [open("leaf.jpg", "rb").read()]}))
```

## Where it runs

Without a server the records go to `mlflow.db` in the project folder, and `mlflow server --backend-store-uri sqlite:///mlflow.db` shows them. A server that lasts comes with the project, for Docker Compose and for Kubernetes.

```bash
docker compose up -d --build mlflow
export MLFLOW_TRACKING_URI=http://localhost:5000
python -m potato_leaf.track
```

The server has no login. Compose opens it on the local machine only. On Kubernetes no pod may reach it, and `kubectl port-forward -n potato-leaf deployment/potato-leaf-mlflow 5000` opens it for whoever holds the cluster's credentials. Its records are on a volume and survive a replaced pod, which `tests/check_kubernetes.py` tries. The usage statistics that MLflow sends to its authors are switched off, both in the server and in the command.
