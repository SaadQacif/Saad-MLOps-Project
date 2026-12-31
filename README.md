# Potato leaf disease classifier

This project classifies a photograph of a potato leaf as early blight, late blight or healthy, and treats the model as one part of a system that has to be reliable. One command rebuilds everything from public photographs. A statistical rule decides whether a new model may replace the served one, and the service notices when it receives photographs that the model does not know.

[![The app says early blight for a photographed leaf, with the answers of all four classifiers](docs/app.jpg)](https://saadqacif.github.io/Saad-MLOps-Project/)

**[Try it in your browser](https://saadqacif.github.io/Saad-MLOps-Project/).** The app runs the released model on your own device, so your photographs stay there. It answers for a photograph, shows which parts the answer rests on, compares the four classifiers and runs the monitor. GitHub publishes it after every check of the project has passed.

On new leaves photographed like the training ones, the model is right for 98.3% of photographs (95% interval 97.6 to 98.9). On 222 photographs collected from the web it is right for 56.3% (49.6 to 62.6), so it is not ready for the field. The service knows the difference. It marks 99.3% of the web photographs as unfamiliar and the web application then shows no diagnosis, while only 0.6% of new leaves photographed in the usual way are marked.

![Accuracy on new leaves, under changes, and on web photographs](results/accuracy.png)

## Read it in order

Five notebooks lead from the photographs to the running service, with their results shown. [The photographs](notebooks/01_data.ipynb) shows how the data were collected and which shortcuts they offer. [Feature extraction](notebooks/02_features.ipynb) measures the leaf and its lesions. [The model](notebooks/03_model.ipynb) trains MobileNet with a linear layer, an SVM, an MLP and a random forest, and compares them. [Releasing a model](notebooks/04_release.ipynb) shows the rule that guards the service. [Deployment and monitoring](notebooks/05_deployment_and_monitoring.ipynb) starts the service and lets it meet a change.

The [technical report](docs/report.md) has the results in one place and says what has not been measured. The [model card](docs/model_card.md) and the [data sheet](docs/data_sheet.md) state what the model and the photographs can and cannot support. The definitions of the [descriptors](docs/features.md), the [rules for a release](docs/promotion.md), the [proofs](docs/statistics.md) behind them, the [records in MLflow](docs/tracking.md) and the [guide for operators](docs/operations.md) have pages of their own.

## What makes the numbers trustworthy

**The leaf is the unit.** Each of the 538 leaves was photographed four times. All splits keep a leaf on one side. With photographs of the same leaves on both sides the same model scores 99.0%, and when whole stretches of the shooting sequence are held out it scores 97.3%.

**The background is a trap.** Eight pixels on the border of the photograph, without the leaf, are enough to be right for 85.0% of the photographs. A network trained on the original photographs falls from 98.7% to 86.3% when the background changes. The served model was trained on changed backgrounds and keeps 96.7% on others.

**Several models answer the same question.** MobileNet turns a photograph into 1,280 numbers, and four classifiers learn to read them: a linear layer, a support vector machine, a multilayer perceptron and a random forest. The last three also learn from 36 measured descriptors with a definition, such as the number of lesions and the size of the largest. All are tested on the same unseen leaves.

| Model | New leaves (%) | New background (%) | Healthy leaves recognised (%) | From the web (%) |
|---|---|---|---|---|
| MobileNet with a linear layer (served) | 98.3 (97.6 to 98.9) | 96.7 (95.8 to 97.6) | 95.9 (92.2 to 99.0) | 56.3 (49.6 to 62.6) |
| MobileNet with an SVM | 98.0 (97.2 to 98.8) | 95.2 (94.0 to 96.3) | 97.5 (94.9 to 99.7) | 59.5 (53.2 to 65.8) |
| MobileNet with an MLP | 98.0 (97.3 to 98.7) | 95.9 (94.9 to 96.8) | 94.9 (89.9 to 98.8) | 56.8 (50.0 to 63.5) |
| MobileNet with a random forest | 96.4 (95.3 to 97.3) | 92.8 (91.5 to 94.0) | 87.8 (79.2 to 95.3) | 59.9 (53.6 to 66.7) |
| Descriptors with an SVM | 97.9 (97.1 to 98.6) | 74.3 (72.4 to 76.2) | 99.3 (98.3 to 100.0) | not measured |
| Descriptors with an MLP | 97.0 (95.9 to 98.0) | 78.1 (76.4 to 79.8) | 98.7 (96.5 to 100.0) | not measured |
| Descriptors with a random forest | 96.7 (95.6 to 97.7) | 81.2 (79.6 to 82.7) | 96.6 (90.8 to 99.9) | not measured |
| Eight border pixels with a random forest | 85.0 (83.5 to 86.4) | not measured | 10.4 (6.3 to 15.0) | not measured |

On the usual photographs most of them are level, even without a network, which shows how easy these photographs are. The new background separates them. The linear layer keeps the most, and by the release rules none of the others may take its place. The other three run beside it in the service, which logs their answers and counts how often they disagree. They never change the answer.

![Every classifier on new leaves, new backgrounds and web photographs](results/classifiers.png)

The intervals for healthy leaves are wide because there are only 38 of them.

## Releasing and watching, with guarantees

Both tasks use one idea, a test that bets against a hypothesis. For the differences $`x_i \in [-1, 1]`$ between a new and the served model on $`n`$ held-out leaves, and a loss $`m`$ that would be too large, the money

```math
W = \prod_{i=1}^{n} \Bigl( 1 + \frac{b}{1 - m} (x_i + m) \Bigr), \qquad 0 < b < 1,
```

has expectation at most one if the leaves are independent and the new model really loses $`m`$ or more. It then reaches $`1/\alpha`$ with probability at most $`\alpha`$, for any number of leaves. A new model is released only if it passes such a test for every class and every condition, and also improves on average. Each further proposal on the same leaves needs more evidence, so that all of them together release a harmful model with probability at most 5%.

The scores used here come from cross-validation, where the leaves are not quite independent. What this does to the error was therefore measured, on 500 simulated data sets for each of two checks, with the same protocol. A loss at the limit passed a check at the level of 5% in 1.0% and 0.0% of them. [The proofs and their conditions](docs/statistics.md) have a page of their own.

In simulation, the usual rule of releasing whatever is more accurate lets through 90% of the models that lose 20 points of the recall of healthy leaves. These rules let through none in 2,000 runs.

![How often each rule releases a new model](results/release.png)

The monitor bets that unfamiliar photographs arrive too often. As long as nothing changes, at least 10,000 photographs pass on average between false alarms, although every photograph is tested. This holds for the training leaves at hand with 95% confidence, and not only on average over all sets of leaves that might have been drawn. The monitor notices a stream of web photographs after a median of 10, and a stream with a quarter of them after 123.

![Photographs until the alarm](results/monitor.png)

## Run it

The pipeline needs Python 3.12 or newer and git. On four processor cores and without a GPU it takes about fifteen minutes.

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

The service answers on port 8000. The web application on port 8501 asks the service, so its photographs are logged and watched like all others. Prometheus watches the service and shows its alerts on port 9090. `docker compose up -d --build mlflow` starts an MLflow server on port 5000, and `python -m potato_leaf.track` fills it with every measured recipe and every released model. `kubectl apply -k k8s` runs the same four parts on Kubernetes.

## How it holds up

With two processor cores the service answers a photograph of 256 pixels in 9 ms and about 197 of them per second, or 37 photographs of 12 megapixels per second. With 200 clients at once it stays below 200 MB of memory, and with the most expensive uploads it accepts below 950 MB. Its health check answers within 40 ms. In a Kubernetes cluster under constant requests, a new version, a damaged model and a rollback lost no request. The damaged model never served one, because its checksum did not match. A photograph sent through the web application was counted and recorded by the service. Killing a pod without warning lost 0 of 287 requests, and up to 3 of 300 in other runs, since requests in flight go down with the pod. Prometheus stayed quiet until photographs from the web arrived and raised the alert 17 seconds after them. MLflow kept its records when its pod was replaced.

## Where things are

The code is in `src/potato_leaf`, one module per step, and `dvc.yaml` holds the order of the steps. `params.yaml` holds every setting. `results` holds every number quoted here, and a test compares the pages with it. CI rebuilds everything from the public photographs, compares the results with the committed ones, and runs the released model in containers, in a Kubernetes cluster and in Chrome. Only then is the page published. The release workflow publishes the images and the model that passed these checks, named by their digests, with a signed statement of where they come from. `web` holds the page. `notebooks/plantvillage_potato_to_drive.ipynb` saves the photographs to Google Drive from Colab.

## Licence

The code is under the MIT licence. PlantVillage is published under [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/), and its authors extend that licence to models trained on it, so a trained bundle falls under CC BY-SA 3.0. PlantDoc is under CC BY 4.0. The references are in the [data sheet](docs/data_sheet.md).
