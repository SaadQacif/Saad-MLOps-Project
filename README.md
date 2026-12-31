# Potato leaf disease classifier

This project classifies a photograph of a potato leaf as early blight, late blight or healthy, and treats the model as one part of a system that has to be reliable. One command rebuilds everything from public photographs. A statistical rule decides whether a new model may replace the served one, and the service notices when it receives photographs that the model does not know.

On new leaves photographed like the training ones, the model is right for 98.3% of photographs (95% interval 97.6 to 98.9). On 222 photographs collected from the web it is right for 56.3% (49.6 to 62.6), so it is not ready for the field. The service knows the difference. It marks 99.6% of the web photographs as unfamiliar and the web application then shows no diagnosis, while only 0.8% of new leaves photographed in the usual way are marked.

![Accuracy on new leaves, under changes, and on web photographs](results/accuracy.png)

## Read it in order

Five notebooks lead from the photographs to the running service, with their results shown. [The photographs](notebooks/01_data.ipynb) shows how the data were collected and which shortcuts they offer. [Feature extraction](notebooks/02_features.ipynb) measures the leaf and its lesions. [The model](notebooks/03_model.ipynb) trains and tests the network. [Releasing a model](notebooks/04_release.ipynb) shows the rule that guards the service. [Deployment and monitoring](notebooks/05_deployment_and_monitoring.ipynb) starts the service and lets it meet a change.

The [technical report](docs/report.md) has the results in one place and says what has not been measured. The [model card](docs/model_card.md) and the [data sheet](docs/data_sheet.md) state what the model and the photographs can and cannot support. The definitions of the [descriptors](docs/features.md), the [rules for a release](docs/promotion.md), the [proofs](docs/statistics.md) behind them, the [records in MLflow](docs/tracking.md) and the [guide for operators](docs/operations.md) have pages of their own.

## What makes the numbers trustworthy

**The leaf is the unit.** Each of the 538 leaves was photographed four times. All splits keep a leaf on one side. With photographs of the same leaves on both sides the same model scores 99.0%, and when whole stretches of the shooting sequence are held out it scores 97.3%.

**The background is a trap.** Eight pixels on the border of the photograph, without the leaf, are enough to be right for 85.0% of the photographs. A network trained on the original photographs falls from 98.7% to 86.3% when the background changes. The served model was trained on changed backgrounds and keeps 96.7% on others.

**A simple model is the yardstick.** Thirty-six descriptors with a definition, such as the number of lesions and the size of the largest, reach 98.5% on original photographs, level with the network. They need a plain sheet to find the leaf and fall to 78.3% on new backgrounds, which is why the network is served.

| Model | New leaves (%) | New background (%) | Healthy leaves recognised (%) |
|---|---|---|---|
| Network, trained on four versions (served) | 98.3 (97.6 to 98.9) | 96.7 (95.8 to 97.6) | 95.9 (92.2 to 99.0) |
| Network, trained on original photographs only | 98.7 (98.1 to 99.3) | 86.3 (84.6 to 88.0) | 94.9 (90.0 to 98.8) |
| Measured descriptors and a support vector machine | 98.5 (97.8 to 99.1) | 78.3 (76.6 to 80.0) | 97.8 (94.7 to 100.0) |
| Eight border pixels and a random forest | 85.0 (83.5 to 86.4) | not measured | 10.4 (6.3 to 15.0) |

The intervals for healthy leaves are wide because there are only 38 of them.

## Releasing and watching, with guarantees

Both tasks use one idea, a test that bets against a hypothesis. For the differences $`x_i \in [-1, 1]`$ between a new and the served model on $`n`$ held-out leaves, and a loss $`m`$ that would be too large, the money

```math
W = \prod_{i=1}^{n} \Bigl( 1 + \frac{b}{1 - m} (x_i + m) \Bigr), \qquad 0 < b < 1,
```

has expectation at most one if the new model really loses $`m`$ or more, so it reaches 20 with probability at most 5%, for any number of leaves. A new model is released only if it passes such a test for every class and every condition, and also improves on average. In simulation, the usual rule of releasing whatever is more accurate lets through 90% of the models that lose 20 points of the recall of healthy leaves. These rules let through none in 2,000 runs.

![How often each rule releases a new model](results/release.png)

The monitor bets on small familiarity values. As long as nothing changes, at least 10,000 photographs pass on average between false alarms, although every photograph is tested. It notices a stream of web photographs after a median of 4, and a stream with a quarter of them after 16.

![Photographs until the alarm](results/monitor.png)

## Run it

The pipeline needs Python 3.12 or newer and git. On four processor cores and without a GPU it takes about ten minutes.

```bash
pip install uv
uv sync --all-extras
source .venv/bin/activate                  # on Windows: .venv\Scripts\activate
dvc repro                                  # download, train, evaluate
python -m potato_leaf.release propose      # release the model if it passes
pytest                                     # tests, including the notebooks
```

Then start the released model:

```bash
docker compose up --build
curl -F "image=@leaf.jpg" http://localhost:8000/predict
```

The service answers on port 8000 and the web application on port 8501. Prometheus watches the service and shows its alerts on port 9090. `docker compose up -d --build mlflow` starts an MLflow server on port 5000, and `python -m potato_leaf.track` fills it with every measured recipe and every released model. `kubectl apply -k k8s` runs the same four parts on Kubernetes.

## How it holds up

With two processor cores the service answers a photograph of 256 pixels in 12 ms and about 161 of them per second, or 31 photographs of 12 megapixels per second. With 200 clients at once it stays below 450 MB of memory, and its health check answers within 30 ms. In a Kubernetes cluster under constant requests, a new version, a damaged model and a rollback lost no request. The damaged model never served one, because its checksum did not match. Killing a pod without warning lost 0 of 387 requests, and up to 3 of 300 in other runs, since requests in flight go down with the pod. Prometheus stayed quiet until photographs from the web arrived and raised the alert 13 seconds after them. MLflow kept its records when its pod was replaced.

## Where things are

The code is in `src/potato_leaf`, one module per step, and `dvc.yaml` holds the order of the steps. `params.yaml` holds every setting. `results` holds every number quoted here, and a test compares the pages with it. CI rebuilds everything from the public photographs, compares the results with the committed ones, and runs the released model in containers and in a Kubernetes cluster. `notebooks/plantvillage_potato_to_drive.ipynb` saves the photographs to Google Drive from Colab.

## Licence

The code is under the MIT licence. PlantVillage is published under [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/), and its authors extend that licence to models trained on it, so a trained bundle falls under CC BY-SA 3.0. PlantDoc is under CC BY 4.0. The references are in the [data sheet](docs/data_sheet.md).
