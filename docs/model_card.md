# Model card

## Intended use

The model assigns a photograph of a potato leaf to one of the classes early blight, late blight and healthy. It returns the class probabilities and a conformal p-value for the hypothesis that the image follows the distribution of the training photographs. The service, the web application and the [online demonstration](https://saadqacif.github.io/Saad-MLOps-Project/) withhold the diagnosis when the p-value is below 0.01. The answer then contains the reason and no class or probability. The intended uses are teaching and research on reliable machine learning. Agronomic decisions are outside the intended use, and the model has not been validated for them.

## Training procedure

A MobileNetV3 network pretrained on ImageNet maps the photograph to a vector of 1,280 values and is not modified during training. A multinomial logistic regression with an L2 penalty and class weights is fitted on the photographs of all 538 PlantVillage leaves. Its convex objective is minimized until the gradient vanishes up to rounding, so the classifier is determined by the data. Each photograph is presented in four versions: the original, the segmented leaf, the leaf on a random background, and a version with random changes of illumination, contrast, sharpness and position. The hyperparameters are listed in `params.yaml` and are identical in all folds. The released bundle contains the network in ONNX format, the classifiers and the novelty test as numerical arrays, and a manifest with checksums and provenance.

A support vector machine, a multilayer perceptron and a random forest trained on the same data are evaluated in parallel with the linear classifier. Their outputs are logged and exported as metrics and do not affect the prediction. The [technical report](report.md) compares them.

## Evaluation results

All estimates refer to leaves that were excluded from training. The 95% confidence intervals are obtained by resampling leaves.

| Condition | Accuracy (%) | Recall, early blight (%) | Recall, late blight (%) | Recall, healthy (%) |
|---|---|---|---|---|
| Original | 98.3 (97.6 to 98.9) | 99.2 (98.7 to 99.7) | 97.8 (96.4 to 98.9) | 96.1 (92.5 to 99.0) |
| Rotated by 90 degrees | 98.5 (97.8 to 99.1) | 99.5 (99.0 to 99.8) | 97.9 (96.7 to 99.0) | 95.7 (91.3 to 99.1) |
| Illumination reduced by 40% | 97.3 (96.3 to 98.1) | 97.4 (96.1 to 98.4) | 97.9 (96.5 to 99.0) | 92.9 (86.6 to 98.3) |
| Blurred | 97.0 (96.1 to 97.8) | 98.4 (97.6 to 99.1) | 95.5 (93.8 to 97.1) | 96.7 (93.8 to 99.1) |
| Replaced background | 96.7 (95.7 to 97.6) | 98.1 (97.1 to 99.0) | 95.6 (93.9 to 97.2) | 94.7 (90.3 to 98.6) |

On 222 PlantDoc images of the two blights, the accuracy is 57.7% (50.9 to 64.0). The labels of PlantDoc contain errors that prevent a more precise conclusion, as described in the [data sheet](data_sheet.md).

The [study on domain shift](research/report.md) evaluated the model on photographs from farms in Tanzania with a protocol that was fixed in advance. The intervals are obtained by resampling groups of photographs and describe the days that were sampled. With days as units, the interval for the collection of 2023 is 67.9% to 86.0%. All values are agreements with the published reference labels, which were not confirmed in a laboratory.

| Field collection | Balanced accuracy (%) | Recall, early blight (%) | Recall, late blight (%) | Recall, healthy (%) |
|---|---|---|---|---|
| Tanzania 2023, 642 photographs | 76.9 (72.7 to 81.2) | 86.0 | 70.1 | 74.8 |
| Tanzania 2025, 1,638 photographs | 47.6 (44.8 to 50.6) | 17.0 | 64.7 | 61.2 |

When contiguous blocks of the acquisition sequence are held out, the accuracy on original photographs is 97.3% (96.2 to 98.2). The expected calibration error on held-out leaves is 0.0055. This calibration does not extend to images from other sources.

## Limitations

The accuracy in the field differs between collections and is considerably lower than on PlantVillage. In the collection of 2025, the model confuses the two blights more often than a random assignment would, and the most confident predictions are the least accurate. The probabilities are not calibrated for field photographs. The model is released with the scope `laboratory` and does not satisfy the [external criteria](research/promotion.md) for the scope `field`. The accuracy on PlantDoc is close to random assignment between the two blights, and the predicted probabilities remain high. The novelty test rejects 99.3% of the PlantDoc images and 0.6% of the images of held-out PlantVillage leaves. A small p-value indicates a deviation from the training distribution. A large p-value does not imply a correct prediction. The model has no class for other diseases, pests or species and assigns such images to one of the three classes. On PlantVillage, the most frequent error with practical consequences is the classification of late blight with small lesions as healthy.

## Risks

Late blight can destroy a crop within days, so an incorrect classification as healthy may delay treatment. An incorrect classification as diseased may cause unnecessary treatment. The model was evaluated on leaves from research stations in the United States, and its error rates for other varieties, illumination conditions and cameras are unknown. Suspicious plants should be examined by a qualified person.

## Licence

The code is distributed under the Apache License 2.0. The authors of PlantVillage extend CC BY-SA 3.0 to models trained on their photographs, and this licence therefore applies to the trained model.
