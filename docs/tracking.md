# Experiment tracking with MLflow

The command `python -m potato_leaf.track` records the evaluated recipes and the decisions of the registry in MLflow, where recipes can be compared and a released model can be loaded by name. MLflow has no influence on the deployment. The [promotion rules](promotion.md) are applied to the evidence files and the registry, and MLflow stores a copy of the outcome, so an error or an outage of MLflow does not affect the served model. `tests/test_track.py` verifies the statements on this page.

## Recorded information

| MLflow entity | Content |
|---|---|
| Run | one evaluated training recipe with its settings, its identifier and the commit of the code |
| Dataset of the run | the photographs, with their source, commit and the checksum of the manifest |
| Metrics of the run | all quantities of the promotion rules, and 95% confidence intervals of accuracy and recall under each condition |
| Artifact of the run | `evidence.npz`, the scores of all held-out leaves, from which each promotion decision can be reproduced |
| Model version | a released model with its signature, an input example, the exact package versions and a copy of the code |
| Tag `state` | served, earlier or withdrawn, as in the registry |
| Alias `served` | the model version that is currently served |
| Tag `history` of the model | the checksum of the last record of the registry history |

A run is recorded only if its settings reproduce the identifier in the evidence, so results cannot be associated with the settings of another recipe. The ten recipes comprise the linear classifier, the support vector machine, the multilayer perceptron and the random forest on the MobileNetV3 representation, the last three on the image descriptors, and three variations of the augmentation and the penalty.

## Consistency

The command is idempotent. Runs are identified by a checksum of their evidence and models by their identifier, so a repetition adds no records. After each execution, the alias refers to the model that the registry serves, including after a rollback or a manual change of the alias. The command then downloads the served version and compares its files with the registry. The option `--check` performs only this comparison and terminates with exit code 2 if the two disagree. The command also refuses a history that no longer contains the last record known to MLflow.

The model in MLflow uses the same inference code as the service, performs the same verification at startup and returns the same probabilities. Its output also contains the predictions of the other classifiers.

```python
import mlflow, pandas as pd

model = mlflow.pyfunc.load_model("models:/potato-leaf@served")
model.predict(pd.DataFrame({"image": [open("leaf.jpg", "rb").read()]}))
```

## Study on domain shift

The command `python -m potato_leaf.shift.track` records the 30 methods of the [study on domain shift](research/protocol.md) in the separate experiment `potato-leaf-domain-shift`. Each run contains the network, the training images, the alignment and the classifier as parameters, the primary and secondary metrics on every partition, the checksum of the manifest and the identifier of the features. A repetition adds no records.

## Deployment

Without a server, the records are stored in `mlflow.db` in the project directory, and `mlflow server --backend-store-uri sqlite:///mlflow.db` displays them. A persistent server is included for Docker Compose and Kubernetes.

```bash
docker compose up -d --build mlflow
export MLFLOW_TRACKING_URI=http://localhost:5000
python -m potato_leaf.track
```

The server does not authenticate its users. Docker Compose exposes it on the local machine only. In Kubernetes it is not accessible to other pods, and `kubectl port-forward -n potato-leaf deployment/potato-leaf-mlflow 5000` provides access to users with cluster credentials. The records are stored on a volume and persist when the pod is replaced, which `tests/check_kubernetes.py` verifies. The transmission of usage statistics by MLflow is disabled in the server and in the command.
