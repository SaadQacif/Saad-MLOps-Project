# Statistically governed machine learning under distribution shift

**Case study: classification of potato leaf diseases from laboratory to field photographs**

[![Status of the continuous integration](https://img.shields.io/github/actions/workflow/status/SaadQacif/Saad-MLOps-Project/ci.yml?branch=main&label=tests&logo=githubactions&logoColor=white)](https://github.com/SaadQacif/Saad-MLOps-Project/actions/workflows/ci.yml)
[![Online demonstration](https://img.shields.io/badge/demonstration-online-1a7f37)](https://saadqacif.github.io/Saad-MLOps-Project/)
[![Python 3.12 or later](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![Code under the Apache License 2.0](https://img.shields.io/badge/code-Apache_2.0-59636e)](LICENSE)
[![Model under CC BY-SA 3.0](https://img.shields.io/badge/model-CC_BY--SA_3.0-59636e)](docs/model_card.md)

[![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)](src/potato_leaf/backbone.py)
[![ONNX Runtime](https://img.shields.io/badge/ONNX_Runtime-005CED?logo=onnx&logoColor=white)](src/potato_leaf/predict.py)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)](src/potato_leaf/classifiers.py)
[![DVC](https://img.shields.io/badge/DVC-13ADC7?logo=dvc&logoColor=white)](dvc.yaml)
[![MLflow](https://img.shields.io/badge/MLflow-0194E2?logo=mlflow&logoColor=white)](docs/tracking.md)
[![Flask](https://img.shields.io/badge/Flask-3BABC3?logo=flask&logoColor=white)](src/potato_leaf/api.py)
[![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white)](src/potato_leaf/app.py)
[![Docker](https://img.shields.io/badge/Docker-2496ED?logo=docker&logoColor=white)](Dockerfile)
[![Kubernetes](https://img.shields.io/badge/Kubernetes-326CE5?logo=kubernetes&logoColor=white)](k8s)
[![Prometheus](https://img.shields.io/badge/Prometheus-E6522C?logo=prometheus&logoColor=white)](monitoring)
[![pytest](https://img.shields.io/badge/pytest-0A9EDC?logo=pytest&logoColor=white)](tests)
[![Ruff](https://img.shields.io/badge/Ruff-30173D?logo=ruff&logoColor=D7FF64)](pyproject.toml)
[![uv](https://img.shields.io/badge/uv-261230?logo=uv&logoColor=DE5FE9)](uv.lock)

This repository studies how statistical evidence can govern the release, the use and the monitoring of a classifier whose application differs from its training data. The case study is the classification of potato leaf photographs into early blight, late blight and healthy tissue. The replacement of a deployed model is decided by a statistical test on held-out leaves, and its use on photographs from farms requires additional evidence from such photographs, which the model registry measures on the deployed files for candidates that were declared in advance. The service applies a sequential test for distribution shift to the images it receives. A study with a protocol that was fixed in advance examines the generalization from laboratory to field photographs. The complete pipeline is reproducible from public data.

<picture>
  <source media="(max-width: 640px) and (prefers-color-scheme: dark)" srcset="docs/overview/narrow-dark.svg">
  <source media="(max-width: 640px)" srcset="docs/overview/narrow-light.svg">
  <source media="(prefers-color-scheme: dark)" srcset="docs/overview/wide-dark.svg">
  <img alt="Animated figure with the balanced accuracy of 30 methods on three collections, the promotion probability of an inferior model and the number of images until the distribution shift alarm" src="docs/overview/wide-light.svg">
</picture>

The first panel follows the 30 evaluated methods from the laboratory photographs to the two field collections, where the balanced accuracy of the served classifier decreases from 98.1% to 76.9% and 47.6%. The second panel shows the probability that a model with a lower recall on healthy leaves is promoted. At a loss of 20 percentage points, this probability is 90% for a decision by the mean accuracy and 0% for the proposed procedure. The third panel shows the number of images that the sequential monitor requires to raise an alarm.

[![The application with a prediction of early blight and the outputs of the four classifiers](docs/app.jpg)](https://saadqacif.github.io/Saad-MLOps-Project/)

**[Online demonstration](https://saadqacif.github.io/Saad-MLOps-Project/).** The application executes the released model in the browser, so uploaded images are not transmitted. It displays the prediction with an occlusion sensitivity map, compares the four classifiers and simulates the sequential monitor. Continuous integration publishes it after all tests have passed.

Under leaf-grouped cross-validation on PlantVillage, the accuracy of the served model is 98.3% (95% confidence interval 97.6 to 98.9). On 222 PlantDoc images, which were collected from the web, it is 57.7% (50.9 to 64.0). On two collections of field photographs from Tanzania, the balanced accuracy is 76.9% (72.7 to 81.2) and 47.6% (44.8 to 50.6), compared with 98.1% on PlantVillage. The model is therefore not suitable for diagnosis in the field. A conformal novelty test at the nominal level of 1% rejects 99.3% of the PlantDoc images and 0.6% of the images of held-out PlantVillage leaves, and the service withholds the diagnosis for rejected images. Its answer then contains the reason and no class or probability. The test detects the shift. It does not improve the classification of the shifted images.

![Accuracy on held-out leaves, under image perturbations and on PlantDoc](results/accuracy.png)

## Experimental workflow

The analysis is organized in six executed notebooks. [Data characterization](notebooks/01_data.ipynb) examines the acquisition process and its biases. [Feature extraction](notebooks/02_features.ipynb) defines and validates 36 image descriptors. [Classifier training and evaluation](notebooks/03_model.ipynb) compares a linear classifier, a support vector machine, a multilayer perceptron and a random forest on MobileNetV3 representations. [Statistical model promotion](notebooks/04_release.ipynb) applies the release tests to trained recipes. [Deployment and monitoring](notebooks/05_deployment_and_monitoring.ipynb) evaluates the service, the sequential monitor and the behaviour under load. [Generalization under distribution shift](notebooks/06_domain_shift.ipynb) presents the study on field photographs.

The [article](paper/main.pdf) presents the statistical procedure and the study in the form of a manuscript. The [technical report](docs/report.md) presents the results of the served model and their limitations. The [model card](docs/model_card.md) and the [data sheet](docs/data_sheet.md) document the model and the data. Separate pages define the [image descriptors](docs/features.md), the [promotion rules](docs/promotion.md), the [statistical methodology with proofs](docs/statistics.md), the [experiment tracking](docs/tracking.md), the [operation of the service](docs/operations.md), its [measured performance](docs/performance.md) and the [security measures](docs/security.md). The study on domain shift is documented by an [audit](docs/research/audit.md), a [theoretical framework](docs/research/theory.md), a [protocol](docs/research/protocol.md), a [technical report](docs/research/report.md), [external criteria for a release in the field](docs/research/promotion.md), a [procedure for the adjudication of the labels](docs/research/labels.md), a [protocol for a prospective validation](docs/research/prospective.md) and a [description of the tests of the statistical programs](docs/research/verification.md). The file [`research/provenance.json`](research/provenance.json) connects each principal claim with its data, code and execution. The [final audit](docs/research/final_audit.md) lists every finding with its correction and its status.

## Evaluation

**Leaf-level validation.** PlantVillage contains four photographs of each of the 538 potato leaves. All partitions are therefore formed at the level of the leaf. Partitions at the level of the photograph increase the estimated accuracy to 99.1%. Holding out contiguous blocks of the acquisition sequence reduces it to 97.3%.

**Background-induced shortcut learning.** A random forest trained on eight border pixels, which do not show the leaf, attains an accuracy of 85.0%. The accuracy of a classifier trained on the original photographs decreases from 98.7% to 86.2% when the background is replaced. With background randomization during training, the served model attains 96.7% on replaced backgrounds.

**Comparative classifier evaluation.** Four classifiers are trained on the 1,280-dimensional representation of a MobileNetV3 network pretrained on ImageNet. The three nonlinear classifiers are also trained on 36 interpretable descriptors of colour, lesions, texture and shape. All models are evaluated on identical partitions.

| Model | Held-out leaves (%) | Replaced background (%) | Recall, healthy (%) | PlantDoc (%) |
|---|---|---|---|---|
| MobileNetV3, linear (served) | 98.3 (97.6 to 98.9) | 96.7 (95.7 to 97.6) | 96.1 (92.5 to 99.0) | 57.7 (50.9 to 64.0) |
| MobileNetV3, SVM | 98.0 (97.2 to 98.8) | 95.1 (93.9 to 96.2) | 97.5 (94.9 to 99.7) | 59.5 (53.2 to 65.8) |
| MobileNetV3, MLP | 98.0 (97.3 to 98.7) | 95.9 (94.9 to 96.8) | 94.9 (89.9 to 98.8) | 56.8 (50.0 to 63.5) |
| MobileNetV3, random forest | 96.4 (95.3 to 97.3) | 92.8 (91.5 to 94.0) | 87.8 (79.2 to 95.3) | 59.9 (53.6 to 66.7) |
| Descriptors, SVM | 97.9 (97.1 to 98.6) | 74.3 (72.4 to 76.3) | 99.3 (98.3 to 100.0) | not evaluated |
| Descriptors, MLP | 97.0 (95.9 to 98.0) | 78.1 (76.4 to 79.8) | 98.7 (96.5 to 100.0) | not evaluated |
| Descriptors, random forest | 96.7 (95.6 to 97.7) | 81.2 (79.6 to 82.7) | 96.6 (90.8 to 99.9) | not evaluated |
| Eight border pixels, random forest | 85.0 (83.5 to 86.4) | not evaluated | 10.4 (6.3 to 15.0) | not evaluated |

The differences between most models are small on the original photographs and increase when the background is replaced, where the linear classifier has the highest accuracy. No alternative satisfies the promotion criteria against the served model. The three alternatives are evaluated in parallel by the service, which records their outputs and the rate of disagreement without modifying the prediction. The intervals for the healthy class are wide because it is represented by 38 leaves.

![Comparison of the classifiers on held-out leaves, replaced backgrounds and PlantDoc](results/classifiers.png)

## Generalization to field photographs

A [separate study](docs/research/report.md) examines whether the classifier generalizes from laboratory photographs to photographs taken on farms. It compares 30 combinations of three frozen representations, four sets of training images, five alignments of the feature distributions and two classifiers on two public collections from Tanzania with all three classes. The [protocol](docs/research/protocol.md) with its hypotheses, partitions and selection rule was committed before a classifier was applied to these collections. The [audit](docs/research/audit.md) of the data identified copies, dependent photographs and a confounding of class and date, which the partitions take into account.

| Balanced accuracy | PlantVillage (%) | Tanzania 2023 (%) | Tanzania 2025 (%) |
|---|---|---|---|
| Served classifier, MobileNetV3 | 98.1 (96.8 to 99.0) | 76.9 (72.7 to 81.2) | 47.6 (44.8 to 50.6) |
| Final method, selected on 219 field photographs | 97.8 (96.2 to 99.0) | 80.5 (76.6 to 84.5) | 40.0 (38.1 to 42.0) |
| DINOv2, served recipe | 99.1 (98.5 to 99.6) | 63.7 (60.7 to 66.4) | 36.8 (34.2 to 39.3) |
| DINOv2, mean alignment | 97.8 (96.9 to 98.5) | 74.8 (70.5 to 78.6) | 51.9 (49.7 to 54.0) |

The values describe the agreement with the published reference labels, which were not confirmed in a laboratory. The accuracy on PlantVillage does not determine the accuracy in the field. None of the 30 methods exceeds the served classifier on both collections. Contrary to the hypotheses, the self-supervised representation has a lower accuracy than MobileNetV3, by 13.2 and 10.9 percentage points, and covariance alignment reduces the accuracy on the first collection by 15.7 points. In an exploratory analysis, a mean alignment of DINOv2 that uses the class proportions of the target attains 85.8% and 56.7%. This result requires a confirmation on new data.

On the second collection, all methods detect diseased leaves with more than random accuracy, and all of them identify the two blights with less. Classifiers trained with field labels of the first collection identify 84.1% to 91.1% of the blights there and 13.1% to 32.5% in the second collection, whereas its own labels permit an accuracy of at least 95.7%. The relation between symptoms and reference labels therefore differs between the two collections. The novelty test of the service rejects 100.0% and 99.8% of the field photographs. The service consequently gives almost no wrong diagnoses in the field, because it gives almost no diagnoses. If the test is fitted on unlabelled field photographs of the first collection instead, it accepts 99.5% of new photographs of this collection and 41.3% of the second, so it recognizes that the two populations differ.

A threshold for abstention that was certified for a risk of 20% on the first collection has an observed risk of 12.4% on its test partition and of 52.9% on the second collection. Together with the novelty test for field photographs, the risk on the second collection is 36.8% for the 19.7% of its photographs that are answered. The guarantee is valid for the population of the calibration sample only, and with 115 calibration groups the certificate itself depends on the random draw of the photographs. No evaluated model satisfies the external criteria, and the registry contains no release for the field. The [theoretical framework](docs/research/theory.md) states the assumptions and contains the proofs.

The photographs of one day share the farm, the weather and the light. In the test partition of the first collection, the recall of the served classifier for late blight is 37.1% on one day and 91.7% on another. With days instead of groups of photographs as units, the interval of its balanced accuracy is 67.9% to 86.0% instead of 72.7% to 81.2%. The blights of this partition were photographed on three days. A statement about an error rate of at most 10% on other days would require at least 29 days without an error, whatever the number of photographs, so no analysis of these data supports a use on other days.

![Recall of each class on each day of the test partition](research/results/figures/days.png)

![Detection of a disease and identification of the blight for all methods on both collections](research/results/figures/parts.png)

## Statistical model promotion and sequential monitoring

Promotion requires evidence of non-inferiority for every class and every image condition, together with evidence of an improvement in mean accuracy. Let $`x_i \in [-1, 1]`$ denote the difference in accuracy between the candidate and the served model on leaf $`i`$, and let $`m`$ denote the non-inferiority margin. The test statistic is the wealth process

```math
W = \prod_{i=1}^{n} \Bigl( 1 + \frac{b}{1 - m} (x_i + m) \Bigr), \qquad 0 < b < 1.
```

For independent leaves, $`\mathbb{E} W \le 1`$ whenever the mean loss is at least $`m`$, and Markov's inequality bounds the probability of $`W \ge 1/\alpha`$ by $`\alpha`$ for every sample size. Repeated proposals on the same leaves are controlled by a decreasing sequence of significance levels, which bounds the probability of ever promoting an inferior model by 5% if the candidates are chosen without reference to their results on these leaves.

Cross-validation violates the assumption of independence, because the training sets of different folds overlap. The resulting error rate was estimated on 500 simulated data sets for each of two criteria. At the nominal level of 5%, a loss equal to the margin was accepted in 0.8% and 0.0% of the data sets. The derivations and their assumptions are given in [docs/statistics.md](docs/statistics.md).

In simulation, promotion based on mean accuracy alone accepts 90% of the candidates that lose 20 percentage points of recall on healthy leaves. The proposed procedure accepted none of them in 2,000 runs.

![Promotion probability under each decision rule](results/release.png)

A release has one of two scopes. The scope `laboratory` covers photographs of single leaves on a uniform background and requires the criteria above. The scope `field` covers photographs from farms and requires in addition the [external criteria](docs/research/promotion.md) on accuracy, recall, calibration, selective risk, coverage, latency and memory. The registry evaluates the stored model on the original field photographs itself, binds the decision to a checksum of all its inputs, and repeats it at every later command. It evaluates only candidates that were declared before the first evaluation, on photographs that were not examined earlier and whose published labels were confirmed by at least three independent experts for each class and each collection. Each of these steps requires the signature of an approver. Under these conditions, the probability that a model which violates a criterion is ever released is at most 5%, whatever the number of candidates and declarations, and a [theorem](docs/research/theory.md) combines this bound with the error probability of the monitor over a fixed number of images after each release. No such photographs and no such review exist yet. A service that is configured for the field does not start with a model that lacks this release.

The sequential detector tests for an increased rate of out-of-distribution observations. In the absence of a change, the expected number of images before a false alarm is at least 10,000, with 95% confidence over the draw of the calibration leaves. This bound holds for the traffic of the complete system with any number of replicas, and it requires images of different leaves. The detector raised an alarm after a median of 10 images on streams of PlantDoc images, and after a median of 123 images on streams with a proportion of 25%.

![Detection delay of the sequential monitor](results/monitor.png)

## Installation and usage

The pipeline requires Python 3.12 or later and git. Execution takes approximately fifteen minutes on four processor cores without a GPU.

```bash
pip install uv
uv sync --all-extras
source .venv/bin/activate                  # on Windows: .venv\Scripts\activate
dvc repro                                  # data, training, evaluation
python -m potato_leaf.release propose      # test the model for promotion
pytest                                     # tests, including the notebooks
```

The released model is deployed locally with Docker Compose.

```bash
docker compose up --build
curl -F "image=@leaf.jpg" http://localhost:8000/predict
```

The inference service listens on port 8000 and the web application on port 8501. The web application obtains its predictions from the service, so its requests are logged and monitored in the same way as all others. Prometheus is available on port 9090. `docker compose up -d --build mlflow` starts an MLflow server on port 5000, to which `python -m potato_leaf.track` writes the evaluated recipes and the released models. `kubectl apply -k k8s` deploys the same components on Kubernetes.

## Operational performance and fault tolerance

On two processors, the service answers 143 photographs of 256 by 256 pixels per second. With one client, the median latency is 10 ms and the 99th percentile 12 ms. If photographs arrive at random times at 75% of this capacity, 99% of the answers arrive within 108 ms. Above the capacity, a request waits for at most one second and is then refused, so the latency remains bounded. The memory of the container stayed below 1,050 MB for the most expensive inputs that the service accepts. In a Kubernetes cluster under continuous requests, a rolling update, a corrupted model, a rollback, the failure of Prometheus and MLflow and 5 pods terminated without notice caused 0 failed requests, and the corrupted model was never served. Requests in progress can be lost with a pod, and in a trial without a second replica 5 requests were. The distribution shift alert was raised 19 seconds after the arrival of PlantDoc images and not before. The [performance document](docs/performance.md) describes the hardware, the method and all results, and the [security document](docs/security.md) describes the protection of the releases, the approvals and the interfaces.

## Repository structure

The source code is in `src/potato_leaf`, with one module for each stage of the pipeline defined in `dvc.yaml`. All parameters are in `params.yaml`. The directory `results` contains every value reported in the documentation, and an automated test compares the documents with these files. The study on domain shift is separate from the pipeline of the served model. Its settings, manifests and results are in `research`, its code is in `src/potato_leaf/shift`, and `dvc repro research/dvc.yaml` executes it in approximately four hours on four processor cores, most of which are required for the download of the photographs and the features of the largest network. Continuous integration rebuilds the pipeline from the public data, compares the results with the committed values, and tests the released model in containers, in a Kubernetes cluster and in Chrome before the demonstration is published. The workflow `Research` repeats the complete study from the published photographs and compares every stored probability and every result with the committed values, and `research/reproduction.json` records the largest differences of its last execution. The release workflow publishes the tested model, the container images and an archive of the research evidence, identified by their digests and accompanied by a signed provenance attestation. The source of the demonstration is in `web`. The notebook `notebooks/plantvillage_potato_to_drive.ipynb` copies the data to Google Drive from Colab.

## Licence

The code is distributed under the [Apache License 2.0](LICENSE). Copies and modified versions have to retain the copyright notice in [NOTICE](NOTICE). PlantVillage is distributed under [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/). Its authors extend this licence to models trained on the data, and it therefore applies to the trained model. PlantDoc and the two Tanzanian collections are distributed under CC BY 4.0. References are listed in the [data sheet](docs/data_sheet.md).
