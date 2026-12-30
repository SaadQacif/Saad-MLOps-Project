# Potato leaf disease classifier

This project classifies a photograph of a potato leaf as early blight, late blight or healthy, and carries the model from public photographs to a monitored service. One command rebuilds everything: it downloads the data at a fixed commit, trains, evaluates on leaves the model has never seen, and writes the bundle that the API and the web app both load.

On new leaves photographed like the training ones, the model is right for 98.3% of photographs (95% interval 97.6 to 98.9). On 222 potato photographs collected from the web it is right for 56.3% (49.6 to 62.6), so it is not ready for the field. The service knows the difference: it marks 99.6% of those web photographs as unfamiliar and the web app then gives no answer, while only 0.8% of new leaves photographed in the usual way are marked.

![Accuracy on new leaves, under changes, and on web photographs](results/accuracy.png)

## Data

The photographs are the potato part of [PlantVillage](https://github.com/spMohanty/PlantVillage-Dataset): 1,000 of early blight, 1,000 of late blight and 152 of healthy leaves. They show 538 leaves, each photographed four times. `data/manifest.csv` lists every photograph with its class, its leaf and its checksums, and the pipeline stops if a download differs from it. The photographs themselves are not stored in this repository. `notebooks/plantvillage_potato_to_drive.ipynb` saves the same files to Google Drive from Colab.

[PlantDoc](https://github.com/pratikkayal/PlantDoc-Dataset) supplies the 222 web photographs, 117 labelled early blight and 105 late blight. They are used only for testing. Their labels come from web pages and some are doubtful, so the result on them is a warning about transfer and not a precise score.

## What the evaluation controls

**Leaves.** Every split keeps the four photographs of a leaf on one side. When photographs of the same leaves are allowed on both sides, the same model scores 99.0%, which is 0.7 points too high. All results come from five repetitions of five-fold cross-validation, and the intervals come from resampling leaves, since the four photographs of a leaf are not independent.

**Background.** In PlantVillage the sheet behind the leaf gives the class away. A random forest that sees only eight pixels on the border of the photograph, and none of the leaf, is right for 85.0% of them. A network trained on the original photographs uses this: when the background is replaced by a random one, its accuracy falls from 98.7% to 86.3%. The released model is trained on four versions of each photograph (original, background removed, random background, and random camera changes) and keeps 96.7% on backgrounds it has not seen.

**Baselines.** The table gives accuracy on new leaves in their original photographs, with 95% intervals.

| Model | Accuracy (%) | Healthy leaves recognised (%) |
|---|---|---|
| Network, trained on four versions (released) | 98.3 (97.6 to 98.9) | 95.9 (92.2 to 99.0) |
| Network, trained on original photographs only | 98.7 (98.1 to 99.3) | 94.9 (90.0 to 98.8) |
| 30 measured leaf descriptors and a support vector machine | 95.4 (94.3 to 96.5) | 78.3 (68.6 to 87.4) |
| Eight border pixels and a random forest | 85.0 (83.5 to 86.4) | 10.4 (6.3 to 15.0) |

There are only 38 healthy leaves, which is why the intervals in the last column are wide.

## Model

A MobileNetV3 network pretrained on ImageNet turns the photograph into a vector $`z \in \mathbb{R}^{1280}`$, and multinomial logistic regression with class weights and a fixed penalty turns $`z`$ into three probabilities. The network runs as one ONNX file in training, evaluation and serving, and the classifier is stored as plain arrays, so the service needs neither PyTorch nor scikit-learn. A test sends 60 photographs through the HTTP service and compares the answers with those of the evaluated model.

**Familiarity.** Let $`u_1, \dots, u_{538}`$ be the mean directions of the training leaves. The novelty score of a photograph is one minus its mean cosine similarity to the set $`N_5(z)`$ of its five most similar leaves,

```math
s(z) = 1 - \frac{1}{5} \sum_{i \in N_5(z)} \frac{z^\top u_i}{\lVert z \rVert \, \lVert u_i \rVert}.
```

With $`s_1, \dots, s_n`$ the scores of the training photographs when their own fold of leaves is left out, the familiarity of a new photograph is the conformal p-value

```math
p(z) = \frac{1 + \#\{\, j : s_j \ge s(z) \,\}}{n + 1}.
```

A photograph with $`p < 0.01`$ is marked unfamiliar.

## Monitoring

While nothing changes, the values $`p`$ are spread evenly between 0 and 1. The monitor compares the last 32 predictions with that even spread, using a one-sided Kolmogorov-Smirnov test at level 0.01. In simulation on unseen leaves it raised a false alarm in 0.4% of windows. It caught every window of web photographs, of blurred photographs and of new backgrounds, and 57.7% of the windows in which only a quarter of the photographs came from the web.

![Share of windows that raise an alarm](results/monitor.png)

The service writes one line per answer to a log and never stores the photograph. `python -m potato_leaf.monitor` reads that log and exits with an error when the photographs have changed. In `k8s/potato-leaf.yaml` it runs every hour.

## Run it

The pipeline needs Python 3.12 or newer and git. On four processor cores it takes about five minutes and no GPU.

```bash
pip install -e ".[train,serve,app,dev]"
dvc repro
pytest
```

Serve the model and open the web app:

```bash
docker compose up --build
curl -F "image=@leaf.jpg" http://localhost:8000/predict
```

The API answers on port 8000 with the class, the three probabilities, the familiarity and the model version, and offers `/health` and Prometheus counters on `/metrics`. The web app is on port 8501.

Record the model, its settings and its results in MLflow:

```bash
python -m potato_leaf.track
```

## Where things are

`params.yaml` holds every setting, including the limits a model must meet before release, and `dvc.yaml` holds the order of the steps. The code is in `src/potato_leaf`, one module per step. `results/evaluation.json` holds every number quoted here, and a test compares this page with it. CI rebuilds the model from the public photographs, checks that the results agree with the committed ones, and tests the containers. `notebooks` also holds the data exploration and feature studies made for the first version of this project at ENSIAS in 2025.

## What comes next

The main limit is the training data, which shows single leaves on a plain sheet. The next step is to train and test on photographs taken by phone in potato fields.

## Licence

The code is under the MIT licence. PlantVillage is published under [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/), and its authors extend that licence to models trained on it, so a trained bundle falls under CC BY-SA 3.0. PlantDoc is under CC BY 4.0.

S. P. Mohanty, D. P. Hughes and M. Salathé, Using deep learning for image-based plant disease detection, *Frontiers in Plant Science* 7:1419, 2016. D. P. Hughes and M. Salathé, An open access repository of images on plant health to enable the development of mobile disease diagnostics, arXiv:1511.08060, 2015. D. Singh et al., PlantDoc: a dataset for visual plant disease detection, *CoDS-COMAD*, 2020.
