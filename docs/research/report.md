# Statistically governed machine learning under distribution shift: potato leaf classification from laboratory to field photographs

Technical report of the study on domain shift, 1 January 2027. All values are computed from the files in `research/results`, and an automated test compares every table with them.

## 1. Abstract

Classifiers of plant diseases are usually trained and evaluated on photographs that were taken under controlled conditions. This study examines under what conditions such a classifier generalizes to photographs from farms, and how its reliability can be maintained. Thirty methods, which combine three frozen representations, four sets of training images, five alignments and two classifiers, were trained on PlantVillage and evaluated on 2,280 photographs from two Tanzanian collections. The partitions, the methods and three hypotheses were fixed in a protocol before the evaluation.

The served classifier attains a balanced accuracy of 98.0% on held-out PlantVillage leaves, 77.3% (73.0 to 81.6) on the first collection and 47.9% (45.0 to 50.9) on the second. The self-supervised DINOv2 representation is less accurate than MobileNetV3 on both collections, by 13.4 and 11.0 percentage points. Background randomization has no significant effect on the first collection and increases the accuracy by 5.3 points on the second. Covariance alignment reduces the accuracy by 15.9 points on the first collection and increases it by 5.1 on the second. None of the 30 methods improves on the served classifier on both collections. In an exploratory analysis, an alignment of DINOv2 that uses the class proportions of the target attains 86.0% and 56.4%, which requires a confirmation on new data.

The low accuracy on the second collection results from the identification of the blights. All methods identify them in the first collection with more than 50% balanced accuracy and in the second with less, and classifiers trained with field labels of the first collection show the same reversal. The relation between symptoms and reference labels consequently differs between the collections. The novelty test of the deployed service rejects 100.0% and 99.8% of the field photographs, so the service avoids errors in the field by giving almost no diagnosis. A threshold for abstention that was certified for a risk of 20% on the first collection has an observed risk of 12.1% there and of 51.5% on the second, and the certificate itself is obtained for 60% of the random draws of the calibration photographs. Neither the served model nor the selected method satisfies the external criteria for a release in the field, which the model registry evaluates on the files that would be deployed. The results do not support the use of the classifier for diagnosis in the field. They show that an external validation on a single collection can be misleading, and that guarantees of reliability require calibration data from the population of the application.

## 2. Introduction

Image classifiers for plant diseases reach accuracies above 95% on photographs of single leaves that were acquired under controlled conditions (Mohanty, Hughes and Salathé, 2016). The same classifiers lose a large part of this accuracy on photographs acquired in the field (Ferentinos, 2018). The difference matters because the intended use is in the field, and because a validation that is restricted to the laboratory does not reveal it.

The first part of this project developed a classifier for potato leaves with a complete infrastructure for training, promotion, deployment and monitoring. Its [technical report](../report.md) documents an accuracy of 98.3% on held-out PlantVillage leaves and of 56.3% on images from the web, and a novelty test that rejects 99.3% of the latter. These results raised the question of this study. A service that rejects nearly all images from outside the laboratory prevents wrong answers without providing correct ones. The study therefore investigates under what conditions a classifier trained on controlled laboratory imagery generalizes to natural imaging environments, and how its predictive reliability can be maintained under distribution shift.

The contributions are empirical. The study provides a cleaned and versioned evaluation set from two public field collections with all three classes, in which copies, conflicting labels and dependent photographs are identified. It provides a factorial comparison of representations, training images and unsupervised alignments under a protocol that was fixed before the evaluation, with a replication on a second collection. It evaluates abstention, calibration and conformal prediction jointly with their coverage, and it defines a release process in which the use of a model in the field requires evidence that the registry measures on the deployed files.

## 3. Related work

**Plant disease recognition.** PlantVillage (Hughes and Salathé, 2015) is the most common source of training data. Noyan (2022) showed that eight pixels of the background suffice to predict its 38 classes with an accuracy of 49.0%, which demonstrates that the background carries information about the class. PlantDoc (Singh et al., 2020) contains images from the web, and models trained on PlantVillage perform poorly on it. Barbedo (2018) described the variation of background, illumination and symptoms as the principal obstacles to the use of such models in the field.

**Shortcut learning and domain generalization.** Geirhos et al. (2020) describe decision rules that perform well on the training distribution and fail elsewhere as shortcuts. Gulrajani and Lopez-Paz (2021) found in a controlled comparison that empirical risk minimization is competitive with specialized methods for domain generalization, if the selection of models is specified in advance. This result motivates the selection rule of the present protocol. Oquab et al. (2023) reported that representations learned without labels transfer to several recognition tasks with a linear classifier.

**Unsupervised adaptation.** Ben-David et al. (2010) bound the target risk by the source risk, a discrepancy between the domains and the error of the best joint classifier. CORAL (Sun, Feng and Saenko, 2016) reduces the discrepancy of the second moments in closed form. Zhao et al. (2019) proved that the alignment of marginal distributions can increase the target error if the class proportions differ. The [theoretical framework](theory.md) discusses these results and their consequences for the experiments.

**Reliable prediction.** Selective classification was formalized by Chow (1970) and by El-Yaniv and Wiener (2010), and Geifman and El-Yaniv (2017) applied it to neural networks. Guo et al. (2017) showed that neural networks are often overconfident and that a single temperature corrects much of the error on the distribution on which it is fitted. Ovadia et al. (2019) found that this correction deteriorates under distribution shift. Conformal prediction (Vovk, Gammerman and Shafer, 2005) guarantees marginal coverage under exchangeability, an assumption that a change of domain violates.

## 4. Mathematical framework

The [theoretical framework](theory.md) defines the risks, the types of shift, the alignments and the guarantees, and it contains the proofs. Four consequences determine the design of the study.

The balanced accuracy depends on the target only through the class-conditional distributions of the images. It is invariant under a change of the class proportions, and it is therefore the primary metric.

For each representation, the target risk of a source classifier is the sum of the risk of the best linear classifier on the target and an excess that is caused by the transfer. The first term is a property of the representation and cannot be reduced by an alignment. The study uses a classifier that is trained on labelled target photographs as an empirical supervised reference for it.

An alignment that matches the marginal moments of the features is correct if the two domains are related by an affine map and have equal class proportions. If the class proportions differ, the map displaces the decision boundary, and the target risk can increase with the difference of the proportions. The study measures this effect by changing the class proportions of the adaptation set.

The guarantees for the selective risk and for the coverage of conformal sets refer to independent acquisition groups from the days and classes of the calibration partition. They are stated for fixed numbers of groups in each of these strata, and they distinguish the error rate of a random photograph from that of a random group. That the groups are independent and represent future photographs is an assumption, which no division of a data set can establish.

## 5. Dataset characterization

The [audit](audit.md) describes the four data sets in detail.

| Data set | Role | Files | Independent photographs | Classes | Acquisition |
|---|---|---|---|---|---|
| PlantVillage, potato | source | 2,152 | 2,152 of 538 leaves | 3 | single leaves on a uniform background |
| PlantDoc, potato | exploratory | 222 | 212 | 2 | web pages |
| Tanzania 2023 | target | 58,709 | 34,432 in 3,473 bursts | 3 | farms, January and February 2023 |
| Tanzania 2025 | replication | 16,008, one fifth examined | 2,625 | 3 | detached leaves and plants, December 2024 |

PlantDoc contains no healthy potato leaf, and seven of its photographs occur in both disease classes. The two Tanzanian collections contain all three classes. According to the publication on the first, plant pathologists verified the classes.

Two properties of the first Tanzanian collection determine the design of the evaluation. A third of its files are identical to another file, and consecutive photographs show the same leaf. The independent unit is therefore the burst, and only one photograph of each content is used. Furthermore, the classes were photographed on different days. The day of acquisition alone predicts the class with an accuracy of 97.0%. A classifier that is trained and evaluated on random partitions of this collection can attain a high accuracy without recognizing a disease. The present study trains on PlantVillage and is not affected in this way, and it compares the two blights on the same three days.

The labels of all collections are subject to error. PlantDoc labels were derived from web pages. The record of the second Tanzanian collection does not describe how its labels were assigned. In this collection, four sets of near-duplicates carry both blight labels within a few seconds. The symptoms of early and late blight overlap in advanced stages, and no collection reports a laboratory confirmation. The attainable accuracy is therefore below 100% by an unknown amount.

## 6. Experimental protocol

The [protocol](protocol.md) was committed before a classifier was applied to the Tanzanian collections. It specifies the partitions, the 30 compared methods, the primary metric, three hypotheses with their tests, the correction for multiplicity, the selection rule, the sensitivity analyses and the criteria for promotion. Five partitions of the target have distinct functions. The adaptation partition originates from other days than the evaluation partitions. The alignments receive it without labels, although its equal class proportions are a consequence of the labels, whose influence Section 10.3 examines. The selection partition determines the final method, and the calibration partition determines thresholds and temperatures. The test partition and the replication collection are used for the evaluation only. The occlusion analysis was added in version 1.1 of the protocol. The exploratory analyses of Sections 8.4 and 10.3 and a correction of the novelty test were added in version 1.2, after a first execution of the study. Version 1.3 corrects the unit of the external criteria and adds the analyses of certificates, weights, combined policies, overlap, labels and acquisition, which are descriptive. Section 13 of the protocol documents each change and the values that it supersedes.

| Partition | Collection and days | Photographs | Groups | Labels used for |
|---|---|---|---|---|
| Adaptation | Tanzania 2023, other days | 900 | 883 | reference with target labels in Section 10.4 only |
| Selection | Tanzania 2023, evaluation days | 219 | 59 | choice of the final method |
| Calibration | Tanzania 2023, evaluation days | 390 | 115 | thresholds, temperature, conformal sets |
| Test | Tanzania 2023, evaluation days | 642 | 210 | evaluation |
| Replication | Tanzania 2025 | 1,638 | 456 | evaluation |

A group contains the photographs of one class whose capture times follow each other within 10 seconds in the first collection and within 20 seconds in the second. The healthy photographs of the second collection carry no capture time, and six neighbouring photographs of the sample form a group. The groups are the independent units of all intervals, tests and calibrations. The limits of the selective classifier, the temperatures and the conformal quantiles are therefore determined from one randomly chosen photograph of each group.

Estimates on PlantVillage are obtained by five-fold cross-validation in which all photographs of a leaf belong to the same fold. A classifier that is evaluated on a target collection is trained on all PlantVillage photographs. The folds overlap in their training sets and are not treated as replicates. Intervals on the source are obtained by resampling leaves.

## 7. Methods

Every method consists of a frozen representation, a set of training images, an alignment and a classifier. The representations are those of MobileNetV3-Large (Howard et al., 2019), ResNet-50 (He et al., 2016) with the weights of Wightman, Touvron and Jégou (2021), and DINOv2 ViT-S/14 (Oquab et al., 2023). The first two were trained with labels on ImageNet and the third without labels on a larger collection. The networks are not modified, so the experiments require no graphics card and separate the effect of the representation from the effect of the training procedure.

The training images are the original PlantVillage photographs alone, or together with photometric and geometric variations, with segmented and randomly placed backgrounds, or with the complete set of the served recipe. The alignments transform the source features so that their mean, their variances or their covariance matrix agree with those of the adaptation partition. The classifier is a multinomial logistic regression with the penalty of the baseline. A support vector machine with a Gaussian kernel is evaluated in addition.

The implementation follows the notation of the theoretical framework. The covariance matrices are estimated with the shrinkage intensity of Ledoit and Wolf (2004), and their matrix roots are computed from the eigenvalue decomposition with a lower limit of the eigenvalues. For $`n`$ observations and $`d`$ features the cost of an alignment is $`O(nd^2 + d^3)`$. The alignments transform the features of the source and leave the target unchanged, so the prediction for a photograph does not depend on other photographs of the evaluation.

Abstention uses a threshold on the largest probability. It is chosen by the sequential binomial test of the theoretical framework, which starts at the threshold that retains half of the photographs. The margin, the entropy, the similarity to the nearest training images and the Mahalanobis distance are evaluated as alternative scores.

## 8. Results

All intervals are 95% confidence intervals from resampling leaves on PlantVillage and groups of photographs on the field collections. A random assignment attains a balanced accuracy of 33.3%.

### 8.1 Representations and training images

| Representation | Method | PlantVillage (%) | Tanzania 2023 (%) | Tanzania 2025 (%) |
| --- | --- | --- | --- | --- |
| MobileNetV3 | Original photographs | 97.5 (95.4 to 99.1) | 73.4 (69.0 to 77.5) | 36.9 (34.1 to 40.1) |
| MobileNetV3 | Original and photometric | 97.8 (96.2 to 99.1) | 80.2 (76.3 to 84.3) | 40.2 (38.3 to 42.2) |
| MobileNetV3 | Original and random backgrounds | 97.9 (96.1 to 99.2) | 75.2 (70.7 to 79.7) | 45.1 (42.3 to 47.9) |
| MobileNetV3 | Served recipe, all versions | 98.0 (96.7 to 99.0) | 77.3 (73.0 to 81.6) | 47.9 (45.0 to 50.9) |
| ResNet-50 | Original photographs | 96.1 (93.7 to 98.1) | 44.1 (40.8 to 47.5) | 32.7 (30.2 to 35.1) |
| ResNet-50 | Original and photometric | 96.5 (94.2 to 98.2) | 45.8 (42.5 to 49.4) | 34.1 (31.2 to 36.9) |
| ResNet-50 | Original and random backgrounds | 96.1 (93.7 to 98.0) | 58.4 (53.7 to 62.9) | 47.1 (45.1 to 49.1) |
| ResNet-50 | Served recipe, all versions | 96.5 (94.2 to 98.3) | 52.5 (48.6 to 56.4) | 40.0 (37.8 to 42.3) |
| DINOv2 ViT-S/14 | Original photographs | 98.0 (96.4 to 99.2) | 73.7 (69.8 to 77.5) | 42.1 (39.6 to 44.7) |
| DINOv2 ViT-S/14 | Original and photometric | 98.7 (97.8 to 99.4) | 62.6 (58.6 to 66.3) | 39.9 (37.3 to 42.7) |
| DINOv2 ViT-S/14 | Original and random backgrounds | 98.6 (97.7 to 99.3) | 62.0 (57.8 to 66.0) | 35.2 (32.7 to 38.0) |
| DINOv2 ViT-S/14 | Served recipe, all versions | 99.1 (98.5 to 99.6) | 63.9 (60.8 to 66.6) | 36.9 (34.4 to 39.6) |

Every classifier attains at least 96.1% on held-out PlantVillage leaves. On the field collections the same classifiers range from 44.1% to 80.2% and from 32.7% to 47.9%. The accuracy on PlantVillage does not identify the classifiers with the highest accuracy in the field. The highest value on PlantVillage is attained by DINOv2 with the served recipe, and its accuracy on the first field collection is 63.9%, compared with 77.3% for the served classifier.

The effect of the training images depends on the network. Random backgrounds increase the accuracy of ResNet-50 by 14.3 and 14.5 percentage points on the two collections, and they decrease the accuracy of DINOv2 by 11.7 and 6.8 points. On replaced backgrounds of PlantVillage, ResNet-50 improves from 57.8% to 92.7%, whereas DINOv2 attains 93.0% without any randomization. The randomization is therefore beneficial for the representation with a large dependence on the background and was not beneficial for the representation with a small one. The study does not determine why it reduces the accuracy of DINOv2 in the field.

![Balanced accuracy by representation and training images](../../research/results/figures/training_images.png)

### 8.2 Alignment without target labels

| Representation | Method | PlantVillage (%) | Tanzania 2023 (%) | Tanzania 2025 (%) |
| --- | --- | --- | --- | --- |
| MobileNetV3 | No alignment | 98.0 (96.7 to 99.0) | 77.3 (73.0 to 81.6) | 47.9 (45.0 to 50.9) |
| MobileNetV3 | Mean | 87.6 (83.8 to 91.4) | 62.0 (57.7 to 66.2) | 35.0 (32.9 to 37.1) |
| MobileNetV3 | Mean and variance | 93.3 (89.4 to 96.5) | 59.8 (55.8 to 64.0) | 34.6 (32.4 to 36.8) |
| MobileNetV3 | CORAL | 92.8 (91.2 to 94.2) | 50.0 (45.8 to 53.9) | 43.7 (41.5 to 45.7) |
| MobileNetV3 | Transport | 95.2 (93.1 to 96.8) | 56.4 (52.7 to 59.8) | 39.7 (37.7 to 41.7) |
| ResNet-50 | No alignment | 96.5 (94.2 to 98.3) | 52.5 (48.6 to 56.4) | 40.0 (37.8 to 42.3) |
| ResNet-50 | Mean | 92.4 (89.0 to 95.3) | 51.6 (47.5 to 55.5) | 39.3 (37.5 to 41.2) |
| ResNet-50 | Mean and variance | 92.9 (91.0 to 94.7) | 48.4 (44.7 to 52.0) | 34.8 (32.6 to 36.9) |
| ResNet-50 | CORAL | 89.9 (87.3 to 92.0) | 44.4 (40.8 to 48.1) | 49.9 (47.7 to 52.2) |
| ResNet-50 | Transport | 88.7 (86.2 to 90.8) | 51.9 (48.2 to 55.3) | 48.5 (46.3 to 50.8) |
| DINOv2 ViT-S/14 | No alignment | 99.1 (98.5 to 99.6) | 63.9 (60.8 to 66.6) | 36.9 (34.4 to 39.6) |
| DINOv2 ViT-S/14 | Mean | 97.8 (96.9 to 98.5) | 75.4 (71.1 to 79.2) | 52.0 (49.9 to 54.1) |
| DINOv2 ViT-S/14 | Mean and variance | 98.1 (97.4 to 98.8) | 67.0 (63.4 to 70.4) | 49.6 (47.2 to 52.2) |
| DINOv2 ViT-S/14 | CORAL | 79.8 (77.6 to 81.8) | 51.6 (47.4 to 55.4) | 46.6 (44.4 to 48.8) |
| DINOv2 ViT-S/14 | Transport | 92.2 (90.8 to 93.6) | 53.9 (49.6 to 57.8) | 50.2 (47.9 to 52.6) |

The alignments were fitted on unlabelled photographs of the first collection. Matching the mean increases the accuracy of DINOv2 from 63.9% to 75.4% on this collection and from 36.9% to 52.0% on the second, and it decreases the accuracy of MobileNetV3 from 77.3% to 62.0% and from 47.9% to 35.0%. Matching the complete covariance decreases the accuracy of every network on the first collection. No alignment improves all networks, and none improves the served network on either collection.

The column for PlantVillage contains the accuracy of the aligned classifiers on untransformed source photographs. It measures the cost of the adaptation for users whose photographs resemble the source, which reaches 19.3 points for CORAL on DINOv2.

![Balanced accuracy by representation and alignment](../../research/results/figures/alignment.png)

### 8.3 Final method and secondary metrics

Two of the 30 methods classified 171 of the 219 photographs of the selection partition correctly, which is the highest number. According to the order fixed in the implementation, the final method is MobileNetV3 with original and photometrically varied photographs. The other is DINOv2 with mean alignment. The method with the highest accuracy on PlantVillage is DINOv2 with the served recipe.

| Method | Collection | Macro F1 (%) | Log loss | Brier score | Calibration error (%) |
| --- | --- | --- | --- | --- | --- |
| Baseline | Tanzania 2023 | 77.8 | 0.72 | 0.35 | 12.9 |
| Baseline | Tanzania 2025 | 48.1 | 2.33 | 0.87 | 38.9 |
| Final method | Tanzania 2023 | 80.6 | 0.52 | 0.30 | 6.6 |
| Final method | Tanzania 2025 | 37.2 | 2.77 | 1.01 | 45.3 |
| Chosen on PlantVillage | Tanzania 2023 | 56.7 | 1.37 | 0.56 | 20.8 |
| Chosen on PlantVillage | Tanzania 2025 | 37.8 | 2.75 | 1.06 | 47.3 |

The precision and the recall of every class are as follows. The precision refers to the equal class proportions of the partitions and would differ in an application with other proportions.

| Method | Collection | Precision, early blight (%) | Precision, late blight (%) | Precision, healthy (%) | Recall, early blight (%) | Recall, late blight (%) | Recall, healthy (%) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Baseline | Tanzania 2023 | 62.6 | 85.2 | 94.2 | 86.0 | 70.1 | 75.7 |
| Baseline | Tanzania 2025 | 19.3 | 45.1 | 89.0 | 16.7 | 64.7 | 62.5 |
| Final method | Tanzania 2023 | 72.0 | 75.4 | 98.2 | 81.8 | 80.4 | 78.5 |
| Final method | Tanzania 2025 | 2.7 | 43.8 | 98.5 | 2.0 | 83.7 | 35.0 |
| Chosen on PlantVillage | Tanzania 2023 | 53.6 | 74.4 | 100.0 | 89.7 | 89.7 | 12.1 |
| Chosen on PlantVillage | Tanzania 2025 | 5.8 | 37.5 | 97.6 | 5.3 | 60.6 | 44.9 |

The difference between the final method and the baseline is +3.0 (-0.3 to +6.2) percentage points on the test partition. It is below the limit of practical relevance of 5 points, and its interval includes zero. On the second collection the final method is inferior to the baseline, with a difference of -7.7 (-10.4 to -5.1) points. The other method with the highest selection accuracy attains 75.4% (71.1 to 79.2) and 52.0% (49.9 to 54.1). A selection by 219 labelled photographs of the first collection consequently did not identify a method that improves on the baseline on both collections. Compared with a selection by the PlantVillage accuracy, it increased the accuracy by 16.4 and 3.3 points.

The confusion matrices contain the reference classes in their rows. On the first collection they are as follows.

| Method | Class, Tanzania 2023 | predicted early blight | predicted late blight | predicted healthy |
| --- | --- | --- | --- | --- |
| Baseline | Early blight | 184 | 25 | 5 |
| Baseline | Late blight | 59 | 150 | 5 |
| Baseline | Healthy | 51 | 1 | 162 |
| Final method | Early blight | 175 | 39 | 0 |
| Final method | Late blight | 39 | 172 | 3 |
| Final method | Healthy | 29 | 17 | 168 |

On the second collection they are as follows.

| Method | Class, Tanzania 2025 | predicted early blight | predicted late blight | predicted healthy |
| --- | --- | --- | --- | --- |
| Baseline | Early blight | 91 | 419 | 36 |
| Baseline | Late blight | 187 | 353 | 6 |
| Baseline | Healthy | 194 | 11 | 341 |
| Final method | Early blight | 11 | 532 | 3 |
| Final method | Late blight | 89 | 457 | 0 |
| Final method | Healthy | 301 | 54 | 191 |

### 8.4 Detection of a disease and identification of the blight

The errors on the second collection are concentrated in one class. The recall of early blight is at most 18.9% for all 30 methods. The task was therefore divided into two decisions, an exploratory analysis that was added after the first results were known. The detection is the distinction between diseased and healthy leaves. The identification is the distinction between the two blights for diseased leaves, based on the larger of their two probabilities. The value of a random assignment is 50% for both.

| Representation | Method | Detection, Tanzania 2023 (%) | Identification, Tanzania 2023 (%) | Detection, Tanzania 2025 (%) | Identification, Tanzania 2025 (%) |
| --- | --- | --- | --- | --- | --- |
| MobileNetV3 | Original and photometric | 88.9 (85.3 to 92.2) | 81.1 (76.1 to 85.7) | 67.4 (65.5 to 69.1) | 42.9 (40.3 to 45.2) |
| MobileNetV3 | No alignment | 86.7 (82.9 to 90.5) | 79.0 (73.9 to 84.0) | 79.3 (77.1 to 81.5) | 41.6 (37.6 to 45.6) |
| MobileNetV3 | Mean | 61.7 (58.1 to 65.3) | 81.3 (75.9 to 86.2) | 57.5 (56.2 to 58.9) | 45.0 (42.1 to 47.8) |
| ResNet-50 | No alignment | 54.6 (52.3 to 57.1) | 74.5 (69.2 to 79.7) | 67.7 (65.6 to 69.8) | 42.4 (39.6 to 45.0) |
| ResNet-50 | Mean | 54.2 (52.1 to 56.6) | 73.4 (67.8 to 78.9) | 63.5 (61.7 to 65.3) | 45.5 (43.5 to 47.4) |
| DINOv2 ViT-S/14 | No alignment | 56.1 (53.7 to 58.8) | 89.7 (85.8 to 93.0) | 72.2 (70.0 to 74.2) | 33.0 (29.9 to 36.3) |
| DINOv2 ViT-S/14 | Mean | 74.3 (69.7 to 79.0) | 88.6 (84.1 to 92.3) | 89.0 (87.2 to 90.9) | 37.7 (34.9 to 40.6) |

The two decisions behave differently. In the detection, the balanced accuracy lies between 48.0% and 88.9% on the first collection and between 57.5% and 94.2% on the second. On the second collection it is above that of a random assignment for every method. In the identification, all 30 methods are above 50% on the first collection, with values from 67.5% to 90.7%, and all are below 50% on the second, with values from 25.3% to 49.5%. The interval lies entirely below 50% for 28 methods. The correlation between the two values across the methods is -0.56, so the methods that identify the blights best in the first collection tend to reverse them in the second.

![Detection and identification for all methods on both collections](../../research/results/figures/parts.png)

Three explanations are possible: the representations may not separate the blights of the second collection, the transfer from the laboratory may fail, or the relation between appearance and label may differ. Two references with target labels distinguish between them. The first is trained on the adaptation partition of the first collection, and the second on the second collection itself, in a cross-validation over groups.

| Representation | Labels used | Tanzania 2023 (%) | Tanzania 2025 (%) | Identification, 2025 (%) |
| --- | --- | --- | --- | --- |
| MobileNetV3 | Tanzania 2023, other days | 91.9 (88.6 to 94.7) | 46.1 (43.8 to 48.4) | 28.4 (25.3 to 31.6) |
| MobileNetV3 | Tanzania 2025, other groups | not evaluated | 96.9 (95.5 to 98.2) | 95.7 (93.6 to 97.7) |
| ResNet-50 | Tanzania 2023, other days | 88.3 (84.8 to 91.6) | 49.1 (46.9 to 51.5) | 32.5 (29.6 to 35.5) |
| ResNet-50 | Tanzania 2025, other groups | not evaluated | 97.0 (95.7 to 98.2) | 96.1 (94.1 to 97.9) |
| DINOv2 ViT-S/14 | Tanzania 2023, other days | 88.3 (84.4 to 92.0) | 32.6 (30.4 to 35.1) | 13.1 (10.4 to 16.3) |
| DINOv2 ViT-S/14 | Tanzania 2025, other groups | not evaluated | 97.7 (96.5 to 98.7) | 96.7 (94.9 to 98.2) |

The representations separate the blights of the second collection, since the classifiers trained with its own labels identify them with a balanced accuracy of 95.7% to 96.7%. Classifiers trained with field labels of the first collection identify the blights there with 84.1% to 90.9%, and in the second collection with 13.1% to 32.5%. The reversal therefore also occurs between two field collections of the same institution and is not specific to laboratory photographs. It is evidence of a different relation between the appearance of the leaves and their reference labels. The class of every photograph in the manifest agrees with the name of its archive and of its file, so the reversal does not originate from the preparation of the data in this study. The data do not reveal whether the labels of a part of the second collection were exchanged, whether the diseases were present in different stages, or whether the damage has another cause. The second reference describes what is attainable with the labels of its own collection and is not an upper bound for the recognition of the diseases. In the second collection, class and day are confounded, and Section 11.6 shows that four global properties of a photograph identify the blights there with a balanced accuracy of 88.8%.

### 8.5 Selective classification

| Method | Score | Area, 2023 | Excess, 2023 | Area, 2025 | Excess, 2025 |
| --- | --- | --- | --- | --- | --- |
| Baseline | maximum probability | 0.115 | 0.087 | 0.581 | 0.413 |
| Baseline | margin | 0.114 | 0.086 | 0.581 | 0.413 |
| Baseline | entropy | 0.116 | 0.088 | 0.582 | 0.413 |
| Baseline | nearest neighbours | 0.237 | 0.209 | 0.421 | 0.253 |
| Baseline | Mahalanobis distance | 0.268 | 0.240 | 0.416 | 0.248 |
| Final method | maximum probability | 0.085 | 0.063 | 0.670 | 0.438 |
| Final method | margin | 0.085 | 0.064 | 0.672 | 0.440 |
| Final method | entropy | 0.085 | 0.064 | 0.667 | 0.436 |
| Final method | nearest neighbours | 0.209 | 0.188 | 0.606 | 0.374 |
| Final method | Mahalanobis distance | 0.212 | 0.191 | 0.595 | 0.364 |
| Chosen on PlantVillage | maximum probability | 0.151 | 0.076 | 0.757 | 0.494 |
| Chosen on PlantVillage | margin | 0.153 | 0.078 | 0.758 | 0.495 |
| Chosen on PlantVillage | entropy | 0.147 | 0.071 | 0.756 | 0.493 |
| Chosen on PlantVillage | nearest neighbours | 0.234 | 0.159 | 0.682 | 0.419 |
| Chosen on PlantVillage | Mahalanobis distance | 0.272 | 0.196 | 0.666 | 0.403 |

On the first collection, the scores derived from the probabilities order the answers better than the distances in the feature space, and the three probability scores are nearly equivalent. The observed risk of the baseline is at most 10% for a coverage of up to 43.1%, and that of the final method for a coverage of up to 57.2%. These coverages were determined on the test partition and are optimistic.

On the second collection the order is reversed. The most confident answers are the least accurate, so abstention increases the risk, and no coverage attains a risk of 20%. A confidence score cannot detect errors that result from a different relation between appearance and label.

![Risk and coverage of the compared methods](../../research/results/figures/risk_coverage.png)

The next table contains the thresholds that were certified on the calibration partition at a confidence level of 95%.

| Method | Risk limit (%) | Coverage, 2023 (%) | Risk, 2023 (%) | Coverage, 2025 (%) | Risk, 2025 (%) |
| --- | --- | --- | --- | --- | --- |
| Baseline | 5 | no threshold | no threshold | no threshold | no threshold |
| Baseline | 10 | no threshold | no threshold | no threshold | no threshold |
| Baseline | 20 | 61.7 | 12.1 | 49.5 | 51.5 |
| Final method | 5 | no threshold | no threshold | no threshold | no threshold |
| Final method | 10 | no threshold | no threshold | no threshold | no threshold |
| Final method | 20 | 84.0 | 14.5 | 88.8 | 60.0 |
| Chosen on PlantVillage | 5 | no threshold | no threshold | no threshold | no threshold |
| Chosen on PlantVillage | 10 | no threshold | no threshold | no threshold | no threshold |
| Chosen on PlantVillage | 20 | 49.7 | 12.9 | 44.9 | 75.9 |

No threshold was certified for a risk of 5% or 10%. At the strictest threshold of the grid, between 49 and 56 groups were answered, with two to four errors. A certification at 5% requires at least 59 answered groups without an error, so the failure at this limit is a consequence of the number of groups. For a limit of 20%, a threshold was certified for each method. The observed risks on the test partition, 12.1% for the baseline and 14.5% for the final method, satisfy the limit at coverages of 61.7% and 84.0%. On the second collection the same thresholds lead to risks of 51.5% and 60.0%. The guarantee refers to the population from which the calibration groups were drawn, and this result demonstrates that it does not extend to another collection from the same country.

The certificates depend on three choices that the previous table does not show. The first is the unit of the risk, which is a random group in the protocol and a random photograph in the external criteria. The second is the number of claims, because nine certificates with separate error probabilities of 5% are computed. The third is the random draw of one photograph from each group. The next table contains the certified threshold for both units, the threshold that remains if all nine claims are to hold together with a probability of 95%, and the proportion of 1,000 random draws in which any threshold is certified. The last column contains the threshold that is certified by the combination of all draws.

| Method | Risk limit (%) | Threshold, groups | Threshold, photographs | Threshold, nine claims | Draws with a certificate, groups (%) | Draws with a certificate, photographs (%) | All draws, groups |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Baseline | 5 | none | none | none | 0.0 | 0.0 | none |
| Baseline | 10 | none | none | none | 0.4 | 0.3 | none |
| Baseline | 20 | 0.938 | 0.974 | 0.951 | 60.3 | 26.9 | none |
| Final method | 5 | none | none | none | 0.0 | 0.0 | none |
| Final method | 10 | none | none | none | 7.1 | 5.6 | none |
| Final method | 20 | 0.598 | 0.841 | 0.841 | 96.8 | 75.5 | 0.841 |
| Chosen on PlantVillage | 5 | none | none | none | 0.0 | 0.0 | none |
| Chosen on PlantVillage | 10 | none | none | none | 0.0 | 3.5 | none |
| Chosen on PlantVillage | 20 | 0.929 | 0.929 | none | 59.0 | 53.4 | none |

The certificates for a risk of 20% are less certain than a single draw suggests. For the baseline a threshold is certified in 60% of the draws for the risk of a random group and in 27% for the risk of a random photograph, and the combination of all draws certifies none. For the final method the proportions are 97% and 76%, and the combination certifies a threshold of 0.841 for groups. If all nine claims are considered together, the certificate of the method chosen on PlantVillage is lost. The failure at 10% does not depend on the draw, since a threshold is certified in at most 7% of them for any method. A calibration partition of 115 groups is consequently too small for a stable statement about risks of 20% or less.

Abstention does not constitute adaptation. The accuracy of the classifier is unchanged, and the photographs that are not answered remain without a diagnosis. The following table shows how the answers are distributed over the domains and the classes.

| Method | Photographs | Risk limit (%) | Coverage (%) | Rejected, early blight (%) | Rejected, late blight (%) | Rejected, healthy (%) |
| --- | --- | --- | --- | --- | --- | --- |
| Baseline | PlantVillage, held-out | 20 | 93.0 | 3.7 | 9.1 | 14.5 |
| Baseline | Tanzania 2023 | 20 | 61.7 | 24.8 | 40.2 | 50.0 |
| Baseline | Tanzania 2025 | 20 | 49.5 | 45.8 | 55.3 | 50.5 |
| Final method | PlantVillage, held-out | 20 | 99.0 | 0.6 | 1.1 | 2.6 |
| Final method | Tanzania 2023 | 20 | 84.0 | 11.2 | 10.3 | 26.6 |
| Final method | Tanzania 2025 | 20 | 88.8 | 1.3 | 7.5 | 24.9 |
| Chosen on PlantVillage | PlantVillage, held-out | 20 | 89.4 | 6.3 | 14.8 | 11.8 |
| Chosen on PlantVillage | Tanzania 2023 | 20 | 49.7 | 29.4 | 36.0 | 85.5 |
| Chosen on PlantVillage | Tanzania 2025 | 20 | 44.9 | 24.7 | 59.5 | 81.1 |

On held-out PlantVillage leaves, the threshold of the baseline retains 93.0% of the photographs, and it retains 61.7% and 49.5% on the field collections. The rejection is not uniform. On the test partition it affects 50.0% of the healthy leaves and 24.8% of the leaves with early blight, so the diseased leaves are overrepresented among the answers.

**Weights.** All measures of the previous sections give every photograph the same weight. The next table compares them with measures in which every acquisition group has the same weight, for the thresholds certified at 20%.

| Method | Collection | Weights | Balanced accuracy (%) | Brier score | Calibration error (%) | Coverage (%) | Risk of the answers (%) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Baseline | Tanzania 2023 | photographs | 77.3 | 0.35 | 12.9 | 61.7 (57.0 to 66.2) | 12.1 (8.3 to 16.3) |
| Baseline | Tanzania 2023 | groups | 75.5 | 0.39 | 14.9 | 59.8 (55.0 to 64.8) | 13.4 (8.8 to 18.2) |
| Baseline | Tanzania 2025 | photographs | 47.9 | 0.87 | 38.9 | 49.5 (46.2 to 52.6) | 51.5 (47.3 to 55.6) |
| Baseline | Tanzania 2025 | groups | 48.0 | 0.82 | 36.4 | 49.1 (45.7 to 52.4) | 47.6 (43.0 to 51.9) |
| Final method | Tanzania 2023 | photographs | 80.2 | 0.30 | 6.6 | 84.0 (80.6 to 87.0) | 14.5 (10.6 to 18.5) |
| Final method | Tanzania 2023 | groups | 78.4 | 0.33 | 7.7 | 84.1 (80.6 to 87.4) | 16.5 (12.3 to 21.0) |
| Final method | Tanzania 2025 | photographs | 40.2 | 1.01 | 45.3 | 88.8 (87.3 to 90.3) | 60.0 (57.6 to 62.4) |
| Final method | Tanzania 2025 | groups | 40.1 | 0.89 | 39.1 | 89.3 (87.7 to 90.9) | 52.8 (50.4 to 55.2) |
| Chosen on PlantVillage | Tanzania 2023 | photographs | 63.9 | 0.56 | 20.8 | 49.7 (44.8 to 54.5) | 12.9 (8.4 to 17.8) |
| Chosen on PlantVillage | Tanzania 2023 | groups | 62.0 | 0.59 | 22.2 | 48.9 (44.0 to 53.7) | 16.1 (10.8 to 21.8) |
| Chosen on PlantVillage | Tanzania 2025 | photographs | 36.9 | 1.06 | 47.3 | 44.9 (41.8 to 47.8) | 75.9 (72.0 to 79.5) |
| Chosen on PlantVillage | Tanzania 2025 | groups | 36.7 | 0.99 | 43.8 | 44.3 (41.1 to 47.5) | 69.2 (64.4 to 73.6) |

The weights change the balanced accuracy by at most 1.9 percentage points and the risk of the answers by up to 7.3 points. On the first collection, small groups are classified less accurately than large ones, so the risk of a random group exceeds that of a random photograph, 13.4% against 12.1% for the baseline. On the second collection the relation is reversed. No conclusion of this report depends on the choice, but a limit that lies between the two values would.

### 8.6 Calibration and conformal prediction

| Method | Collection | Calibration | Temperature | Log loss | Calibration error (%) | Coverage of 90% sets (%) | Mean size of the sets |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Baseline | Tanzania 2023 | none | 1.00 | 0.72 | 12.9 | not defined | not defined |
| Baseline | Tanzania 2023 | PlantVillage | 0.85 | 0.81 | 14.6 | 45.3 | 0.51 |
| Baseline | Tanzania 2023 | Tanzania 2023 | 2.12 | 0.55 | 6.2 | 90.0 | 1.36 |
| Baseline | Tanzania 2025 | none | 1.00 | 2.33 | 38.9 | not defined | not defined |
| Baseline | Tanzania 2025 | PlantVillage | 0.85 | 2.68 | 40.8 | 16.0 | 0.36 |
| Baseline | Tanzania 2025 | Tanzania 2023 | 2.12 | 1.35 | 26.3 | 67.1 | 1.46 |
| Final method | Tanzania 2023 | none | 1.00 | 0.52 | 6.6 | not defined | not defined |
| Final method | Tanzania 2023 | PlantVillage | 0.82 | 0.55 | 7.1 | 27.3 | 0.28 |
| Final method | Tanzania 2023 | Tanzania 2023 | 1.43 | 0.51 | 5.5 | 90.7 | 1.40 |
| Final method | Tanzania 2025 | none | 1.00 | 2.77 | 45.3 | not defined | not defined |
| Final method | Tanzania 2025 | PlantVillage | 0.82 | 3.31 | 47.9 | 13.4 | 0.38 |
| Final method | Tanzania 2025 | Tanzania 2023 | 1.43 | 2.07 | 39.4 | 52.4 | 1.31 |
| Chosen on PlantVillage | Tanzania 2023 | none | 1.00 | 1.37 | 20.8 | not defined | not defined |
| Chosen on PlantVillage | Tanzania 2023 | PlantVillage | 0.60 | 2.08 | 26.2 | 45.6 | 0.54 |
| Chosen on PlantVillage | Tanzania 2023 | Tanzania 2023 | 3.83 | 0.81 | 14.7 | 90.3 | 1.96 |
| Chosen on PlantVillage | Tanzania 2025 | none | 1.00 | 2.75 | 47.3 | not defined | not defined |
| Chosen on PlantVillage | Tanzania 2025 | PlantVillage | 0.60 | 4.37 | 52.8 | 12.3 | 0.49 |
| Chosen on PlantVillage | Tanzania 2025 | Tanzania 2023 | 3.83 | 1.21 | 24.6 | 76.7 | 2.08 |

The temperature that is optimal on held-out PlantVillage leaves is below one, because the classifiers are regularized and underestimate their accuracy there. Its use increases the log loss on both field collections. The temperatures fitted on the calibration partition of the first collection are above one and reduce the log loss and the calibration error on both collections, although the calibration error remains above 24% on the second.

Conformal sets calibrated on PlantVillage contain the correct class for 45.3% of the test photographs, and their mean size is 0.51 classes, so many sets are empty. The scores for this calibration originate from five classifiers of a cross-validation, so the sets have no nominal level even for PlantVillage, and the value only describes them. Calibrated on the calibration partition, the coverage is between 90.0% and 90.7% on the test partition. This agrees with Proposition 9 of the theoretical framework. For 115 calibration groups with fixed numbers in each stratum, the expected coverage for a random photograph of a random group from the same strata is at least 90.4%. The same sets have a coverage of 52.4% to 76.7% on the second collection.

![Reliability diagrams on the field collections](../../research/results/figures/reliability.png)

A calibration with PlantVillage photographs that are weighted to resemble the target requires a sufficient overlap of the domains. The table contains the effective number of the 538 PlantVillage photographs, one of each leaf, under a density ratio that was estimated by a linear classifier of the domains, for five penalties of this classifier.

| Representation | Largest error of the domain classifier (%) | Penalty 1 | Penalty 10 | Penalty 100 | Penalty 1,000 | Penalty 10,000 |
| --- | --- | --- | --- | --- | --- | --- |
| MobileNetV3 | 0.0 | 6 | 51 | 127 | 270 | 433 |
| ResNet-50 | 0.0 | 11 | 34 | 73 | 162 | 325 |
| DINOv2 ViT-S/14 | 0.0 | 86 | 193 | 316 | 440 | 515 |

The domain classifier makes no error in cross-validation for any network and any penalty. The estimated number of effective photographs varies between 6 and 515 and increases with the penalty for every network. If the domains are separated without an error, the data do not determine the size of the log-odds, and the penalty determines it instead. The density ratio is therefore not identified by these data, and a weighted calibration would have no reliable basis. This argument does not require disjoint supports, which the data cannot establish.

### 8.7 Novelty test and combined policy

The deployed service withholds a diagnosis if the novelty test rejects a photograph at the level of 1%. The table contains the proportion of rejected photographs for a test that is fitted, as in the service, on the original PlantVillage photographs.

| Representation | Tanzania 2023 (%) | Tanzania 2025 (%) | PlantDoc (%) |
| --- | --- | --- | --- |
| MobileNetV3 | 100.0 | 99.8 | 100.0 |
| ResNet-50 | 100.0 | 99.4 | 100.0 |
| DINOv2 ViT-S/14 | 100.0 | 99.5 | 95.0 |

On held-out PlantVillage leaves, the test on the MobileNetV3 representation rejects 0.6% of the photographs. In the field it rejects 100.0% and 99.8%, although the classifier assigns 77.3% of the rejected photographs of the first collection correctly. The service therefore commits almost no errors in the field because it answers almost no photographs. This property protects users against unsupported answers. It is not evidence of generalization, and with a coverage below 20% the served system is not applicable to field photographs according to the criterion of the protocol.

**Combined policy.** The service gives a diagnosis if the novelty test accepts the photograph and, in the scope of the field, if the maximum probability reaches the threshold. The two decisions were evaluated together. Since the test with the reference from PlantVillage leaves almost no answers, a second test was fitted on the unlabelled adaptation partition of the first collection, so that it describes familiarity with field photographs. The thresholds are those certified at 20%, and the table contains the coverage and the risk of the answers.

| Method | Diagnosis for | PlantVillage: coverage / risk (%) | Tanzania 2023: coverage / risk (%) | Tanzania 2025: coverage / risk (%) | PlantDoc: coverage / risk (%) |
| --- | --- | --- | --- | --- | --- |
| Baseline | every photograph | 100.0 / 1.7 | 100.0 / 22.7 | 100.0 / 52.1 | 100.0 / 43.7 |
| Baseline | threshold only | 93.0 / 0.1 | 61.7 / 12.1 | 49.5 / 51.5 | 66.7 / 41.2 |
| Baseline | novelty test, PlantVillage | 99.3 / 1.7 | 0.0 / no answers | 0.2 / 66.7 | 0.0 / no answers |
| Baseline | novelty test, PlantVillage, and threshold | 92.5 / 0.1 | 0.0 / no answers | 0.1 / 100.0 | 0.0 / no answers |
| Baseline | novelty test, field | 1.4 / 0.0 | 99.5 / 22.8 | 41.3 / 41.4 | 38.3 / 42.4 |
| Baseline | novelty test, field, and threshold | 1.2 / 0.0 | 61.4 / 12.2 | 19.7 / 34.7 | 26.1 / 36.2 |
| Final method | every photograph | 100.0 / 1.2 | 100.0 / 19.8 | 100.0 / 59.8 | 100.0 / 42.3 |
| Final method | threshold only | 99.0 / 0.8 | 84.0 / 14.5 | 88.8 / 60.0 | 88.3 / 42.3 |
| Final method | novelty test, PlantVillage | 99.3 / 1.2 | 0.0 / no answers | 0.2 / 66.7 | 0.0 / no answers |
| Final method | novelty test, PlantVillage, and threshold | 98.3 / 0.9 | 0.0 / no answers | 0.2 / 66.7 | 0.0 / no answers |
| Final method | novelty test, field | 1.4 / 0.0 | 99.5 / 19.9 | 41.3 / 65.6 | 38.3 / 40.0 |
| Final method | novelty test, field, and threshold | 1.3 / 0.0 | 83.5 / 14.6 | 32.7 / 66.5 | 33.3 / 40.5 |
| Chosen on PlantVillage | every photograph | 100.0 / 1.0 | 100.0 / 36.1 | 100.0 / 63.1 | 100.0 / 39.2 |
| Chosen on PlantVillage | threshold only | 89.4 / 0.1 | 49.7 / 12.9 | 44.9 / 75.9 | 61.7 / 35.8 |
| Chosen on PlantVillage | novelty test, PlantVillage | 99.7 / 1.0 | 0.0 / no answers | 0.5 / 100.0 | 5.0 / 45.5 |
| Chosen on PlantVillage | novelty test, PlantVillage, and threshold | 89.2 / 0.1 | 0.0 / no answers | 0.4 / 100.0 | 3.2 / 42.9 |
| Chosen on PlantVillage | novelty test, field | 63.3 / 0.8 | 98.9 / 36.5 | 72.1 / 63.5 | 58.1 / 40.3 |
| Chosen on PlantVillage | novelty test, field, and threshold | 57.1 / 0.1 | 49.1 / 13.0 | 28.6 / 80.3 | 36.0 / 37.5 |

With the reference from PlantVillage, the combined policy answers at most 0.4% of the photographs of either field collection. With the reference from the field, the test on the MobileNetV3 representation accepts 99.5% of the test partition, which was photographed on other days than the reference, and 41.3% of the second collection. It thus detects that the second collection differs from the first. The difference concerns the diseased leaves, of which it accepts 15.8% with early and 9.5% with late blight, compared with 98.7% of the healthy leaves. The combined policy of the baseline then answers 61.4% of the first collection with a risk of 12.2% and 19.7% of the second with a risk of 34.7%. The threshold alone answers 49.5% of the second collection with a risk of 51.5%.

The novelty test therefore reduces the number of wrong answers on the second collection considerably. It does not reduce the risk of the remaining answers to the limit of 20% for any method, and for the other two methods this risk is higher than without the test. Neither decision replaces a labelled calibration sample from the population of the application.

### 8.8 External criteria

The external criteria were evaluated on the files that would be deployed. The baseline is the bundle that the registry serves, and the other two methods were written in the same format. Each bundle answered the 1,251 original photographs of the selection, calibration and test partitions through the code of the service, and the policy includes the novelty test. The table contains the decision for the final method against the baseline.

| Criterion | Observed difference or value | Evidence or limit | Satisfied |
| --- | --- | --- | --- |
| external accuracy: higher | 0.0296 | 3.09 | no |
| external recall, early_blight: loses less than 5 points | -0.0421 | 0.898 | no |
| external recall, late_blight: loses less than 5 points | 0.1028 | 77.3 | yes |
| external recall, healthy: loses less than 5 points | 0.028 | 7.09 | no |
| external Brier score: not worse | 0.0275 | 53.2 | yes |
| selective risk: at most 10% | no answers | 1 | no |
| coverage: at least 50% | 0.0 | 1.51e-16 | no |
| latency (ms) | 12.1 | limit 200 | yes |
| memory (MB) | 139 | limit 1000 | yes |

The bundles reproduce the stored probabilities of the study. The largest difference of a probability is 1e-06, and none of the 3,753 answers names another class.

The final method is not released for the field. An e-value of at least 40 is required for the first candidate. The accuracy of the final method is higher by 3.0 percentage points, and the e-value of 3.09 does not establish this increase. The non-inferiority of its recall is established for late blight only. The novelty test of the bundle was fitted on PlantVillage and rejects every photograph of the selection and calibration partitions. No threshold can therefore be certified, and the coverage is zero. The decision was repeated for the same answers with the novelty test of Section 8.7 whose reference originates from the field. This test accepts nearly all photographs of the collection, and no threshold is certified for a risk of 10% for any of the three bundles, so the result is the same. The criteria for the Brier score, the latency and the memory are satisfied.

The served model was proposed for the field as well. This requires only the criteria without a comparison. The registry evaluated the stored bundle on the original photographs and refused the release, because the limits for the selective risk and for the coverage are not satisfied. The evidence of all three bundles is stored in `research/results/evidence`, and a test repeats each decision from it. The served model remains unchanged.

### 8.9 Computational cost

| Representation | Outputs | File (MB) | Latency (ms) | Memory (MB) | Features, all images (min) |
| --- | --- | --- | --- | --- | --- |
| MobileNetV3 | 1280 | 16.0 | 2.7 | 118 | 2 |
| ResNet-50 | 2048 | 89.6 | 89.5 | 300 | 27 |
| DINOv2 ViT-S/14 | 384 | 82.6 | 73.8 | 217 | 30 |

The latency was measured for one image on one processor thread, and the memory is the peak resident memory of a process that performs only the inference. The three networks were measured on machines of the same type with different processors, which are listed in Section 15, so the latencies are comparable only approximately. In the first of the two executions of the study, on other processors, they were 5.5 ms, 56.6 ms and 155.5 ms. The order of ResNet-50 and DINOv2 is therefore not determined, whereas MobileNetV3 is faster by at least a factor of ten in both.

The complete service was measured in addition, because the time of the network is only a part of the time of an answer. Fifty original field photographs with a median size of 0.1 MB were sent to the service one after the other. The measured time contains the reception of the upload, the decoding, the preparation of the image, the network, all classifiers, the novelty test, the monitor, the record in the log and the answer. It does not contain the transport over a network.

| Method | Bundle (MB) | Median (ms) | 95th percentile (ms) | Memory (MB) | Decoding (ms) | Preparation (ms) | Network (ms) | Served classifier (ms) | Novelty test (ms) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Baseline | 23.1 | 13.2 | 14.4 | 141 | 3.1 | 3.4 | 4.2 | 0.0 | 0.1 |
| Final method | 17.4 | 12.1 | 13.1 | 139 | 3.0 | 3.4 | 4.0 | 0.0 | 0.2 |
| Chosen on PlantVillage | 83.0 | 84.3 | 85.9 | 214 | 3.6 | 3.8 | 75.0 | 0.1 | 0.2 |

For the served model, the median time of an answer is 13 ms. The decoding and the preparation of a photograph require 6 ms of it and the network 4 ms, whereas all classifiers and the novelty test together require 0.8 ms. The network alone is therefore an incomplete description of the cost of a light model. For DINOv2 the median time is 84 ms, of which the network requires 75 ms. All three bundles satisfy the limits of 200 ms and 1,000 MB of the external criteria. The processor of this measurement is an Intel Xeon 6975P-C.

### 8.10 Exploratory evaluation on PlantDoc

The images of PlantDoc were inspected during the development of the baseline, so this evaluation is exploratory. The table contains the balanced accuracy for the two blights, for all images and for the images without copies and conflicts whose file name states the same class as the label.

| Method | All 222 images (%) | 104 images with a confirmed class (%) |
| --- | --- | --- |
| Baseline | 57.1 (50.9 to 63.2) | 64.8 (54.9 to 74.0) |
| Final method | 58.5 (51.9 to 64.2) | 62.8 (53.2 to 72.4) |
| Chosen on PlantVillage | 61.3 (55.1 to 68.0) | 70.4 (61.2 to 79.2) |

The intervals of the three methods overlap, and all are considerably below the values on PlantVillage. The estimates are higher for the images with a confirmed class. This is consistent with errors of the labels as a partial cause of the low accuracy on the complete set, although the intervals of the two sets overlap. The collection contains no healthy potato leaf and supports no statement about this class.

## 9. Statistical analysis

The three confirmatory hypotheses were tested on the test partition, and the same comparisons were repeated on the second collection. The p-values are those of the permutation test over groups, and the adjustment is that of Holm for three hypotheses in each collection.

| Hypothesis | Collection | Difference (points) | p | p, adjusted |
| --- | --- | --- | --- | --- |
| H1 representation | Tanzania 2023 | -13.4 (-18.0 to -8.8) | below 0.001 | below 0.001 |
| H1 representation | Tanzania 2025 | -11.0 (-14.3 to -7.8) | below 0.001 | below 0.001 |
| H2 background randomization | Tanzania 2023 | +1.5 (-0.8 to +3.9) | 0.235 | 0.235 |
| H2 background randomization | Tanzania 2025 | +5.3 (+3.9 to +6.4) | below 0.001 | below 0.001 |
| H3 covariance alignment | Tanzania 2023 | -15.9 (-18.4 to -13.5) | below 0.001 | below 0.001 |
| H3 covariance alignment | Tanzania 2025 | +5.1 (+3.5 to +6.6) | below 0.001 | below 0.001 |

**H1, representation.** The hypothesis that DINOv2 has a higher balanced accuracy than MobileNetV3 is contradicted. The difference is significant in the opposite direction, exceeds the limit of practical relevance and is replicated. The detailed results qualify this statement. With original photographs alone, the two networks attain 73.7% and 73.4% on the first collection, and DINOv2 identifies the blights with a higher accuracy (89.7% (85.8 to 93.0) against 79.0% (73.9 to 84.0)). Its lower overall accuracy results from healthy leaves, whose recall is 12.1%.

**H2, background randomization.** The estimated effect on the first collection is 1.5 points and is not significant. The interval excludes an effect of 5 points or more in either direction. On the second collection the effect is 5.3 points and significant. The average conceals effects of opposite sign for the individual networks, which the following table shows.

**H3, covariance alignment.** On the first collection CORAL reduces the balanced accuracy by 15.9 points, which contradicts the hypothesis. On the second collection it increases the accuracy by 5.1 points. The effect is significant in both collections and has opposite signs, so it is not replicated, and no general statement about the benefit of the alignment is supported.

The following differences are descriptive. Their intervals are not adjusted for multiplicity.

| Comparison | Tanzania 2023 (points) | Tanzania 2025 (points) |
| --- | --- | --- |
| Final method against baseline | +3.0 (-0.3 to +6.2) | -7.7 (-10.4 to -5.1) |
| Final method against the method chosen on PlantVillage | +16.4 (+12.1 to +20.6) | +3.3 (+0.5 to +6.0) |
| MobileNetV3: random backgrounds against original images | +1.9 (-1.6 to +5.1) | +8.1 (+5.9 to +10.3) |
| MobileNetV3: CORAL against no alignment | -27.3 (-32.0 to -22.6) | -4.3 (-7.1 to -1.7) |
| ResNet-50: random backgrounds against original images | +14.3 (+9.9 to +18.5) | +14.5 (+12.3 to +16.6) |
| ResNet-50: CORAL against no alignment | -8.1 (-12.4 to -4.0) | +9.9 (+7.5 to +12.3) |
| DINOv2 ViT-S/14: random backgrounds against original images | -11.7 (-15.2 to -8.3) | -6.8 (-9.0 to -4.8) |
| DINOv2 ViT-S/14: CORAL against no alignment | -12.3 (-16.2 to -8.9) | +9.7 (+6.5 to +12.6) |

The permutation test treats the groups as independent. A repetition of the analysis with days as units is not informative, because the evaluation partition contains photographs of the blights from three days. The variation between days, fields and years is therefore not contained in the intervals. The disagreement between the two collections shows that this variation is considerably larger than the sampling error within a collection.

## 10. Ablation studies

### 10.1 Classifier

| Representation | Method | PlantVillage (%) | Tanzania 2023 (%) | Tanzania 2025 (%) |
| --- | --- | --- | --- | --- |
| MobileNetV3 | SVM, no alignment | 97.9 (96.6 to 98.9) | 73.7 (69.4 to 78.1) | 39.0 (36.3 to 41.8) |
| MobileNetV3 | SVM, CORAL | 68.0 (64.0 to 72.2) | 66.8 (62.3 to 71.3) | 49.2 (47.0 to 51.4) |
| ResNet-50 | SVM, no alignment | 95.7 (93.9 to 97.2) | 54.8 (50.4 to 59.5) | 50.1 (48.3 to 51.8) |
| ResNet-50 | SVM, CORAL | 53.3 (51.7 to 54.8) | 60.0 (54.9 to 65.0) | 61.7 (60.2 to 63.1) |
| DINOv2 ViT-S/14 | SVM, no alignment | 98.7 (98.1 to 99.2) | 61.8 (58.8 to 64.4) | 34.4 (32.0 to 37.1) |
| DINOv2 ViT-S/14 | SVM, CORAL | 85.3 (83.3 to 87.2) | 53.6 (49.0 to 57.6) | 53.7 (51.5 to 55.7) |

The support vector machine with a Gaussian kernel changes the balanced accuracy on the first collection by at most 3.6 points without alignment. The order of the three networks on this collection is unchanged. The conclusions on the representations therefore do not depend on the linear classifier. The two classifiers respond differently to CORAL, and the support vector machine on aligned features loses much of its accuracy on untransformed source photographs.

### 10.2 Penalty, shrinkage and size of the adaptation set

The penalty of the linear classifier has little influence. For values between 10 and 1,000, the balanced accuracy of the served network on the test partition lies between 74.5% and 77.3%, and for every value and every network CORAL reduces the accuracy.

The shrinkage intensity of the covariance matrices changes the accuracy of CORAL by less than 4 points between 0 and 0.5. At an intensity of 1 the covariance matrices are multiples of the identity, and the alignment reduces to a translation and a common scaling. It then attains 63.7%, 53.4% and 70.9% for the three networks, which is higher than with the estimated intensity in each case. This suggests that the loss originates from the transformation of the individual directions and not from an insufficient regularization.

A larger adaptation set does not prevent the loss. With 30 photographs the accuracy after CORAL is 53.6% for MobileNetV3, and with 900 it is 50.0%.

![Influence of the size and the composition of the adaptation set](../../research/results/figures/adaptation.png)

### 10.3 Class proportions and negative transfer

Healthy leaves constitute 7% of the PlantVillage photographs and one third of the adaptation set. Proposition 3 of the [theoretical framework](theory.md) states that the alignment of the means is harmful under such a difference, even if the class-conditional distributions agree. Two of the planned sensitivity analyses are consistent with this explanation.

If the source moments are estimated from equal numbers of photographs per class, the proportions of the two domains agree. The balanced accuracy after mean alignment on the test partition then increases from 62.0% to 79.3% for MobileNetV3, from 51.6% to 71.2% for ResNet-50, and from 75.4% to 86.0% for DINOv2. The last value is the highest that was observed without labels of single target photographs. The procedure requires that the class proportions of the adaptation set are known, and it is therefore not fully unsupervised.

If the adaptation set consists of healthy leaves to 80%, the accuracy after CORAL is lower than for a majority of either blight in all three networks. This corresponds to the direction that the proposition predicts, because it increases the difference of the proportions.

The evaluation of these alignments on the second collection is exploratory.

| Representation | Alignment | Tanzania 2023 (%) | Tanzania 2025 (%) | Against no alignment, 2023 (points) | Against no alignment, 2025 (points) |
| --- | --- | --- | --- | --- | --- |
| MobileNetV3 | Mean | 79.3 (75.1 to 83.2) | 53.5 (51.6 to 55.4) | +2.0 (-0.7 to +4.9) | +5.6 (+3.2 to +7.9) |
| MobileNetV3 | Mean and variance | 79.6 (75.5 to 83.5) | 51.8 (49.8 to 53.9) | +2.3 (-0.7 to +5.2) | +3.9 (+1.6 to +6.1) |
| MobileNetV3 | CORAL | 61.4 (56.6 to 66.3) | 53.4 (51.2 to 55.6) | -15.9 (-21.3 to -10.7) | +5.5 (+2.7 to +8.0) |
| MobileNetV3 | Transport | 75.7 (71.4 to 79.8) | 56.5 (54.5 to 58.5) | -1.6 (-5.7 to +2.7) | +8.5 (+5.6 to +11.3) |
| ResNet-50 | Mean | 71.2 (66.5 to 75.8) | 58.9 (57.4 to 60.4) | +18.7 (+14.7 to +22.6) | +18.8 (+16.8 to +20.9) |
| ResNet-50 | Mean and variance | 65.4 (60.8 to 70.1) | 52.7 (50.5 to 54.9) | +12.9 (+8.5 to +17.2) | +12.7 (+10.8 to +14.7) |
| ResNet-50 | CORAL | 55.0 (50.4 to 59.5) | 58.8 (57.1 to 60.4) | +2.5 (-2.6 to +8.0) | +18.7 (+16.3 to +21.1) |
| ResNet-50 | Transport | 69.0 (64.7 to 73.3) | 59.8 (57.9 to 61.7) | +16.5 (+12.0 to +21.1) | +19.7 (+17.5 to +22.0) |
| DINOv2 ViT-S/14 | Mean | 86.0 (82.3 to 89.2) | 56.4 (54.5 to 58.4) | +22.1 (+18.8 to +25.3) | +19.5 (+16.9 to +21.9) |
| DINOv2 ViT-S/14 | Mean and variance | 82.9 (78.8 to 86.4) | 53.9 (51.9 to 55.9) | +19.0 (+15.4 to +22.3) | +17.0 (+14.5 to +19.3) |
| DINOv2 ViT-S/14 | CORAL | 59.7 (54.7 to 64.2) | 37.5 (36.1 to 38.8) | -4.2 (-8.8 to 0.0) | +0.5 (-2.3 to +3.3) |
| DINOv2 ViT-S/14 | Transport | 67.8 (62.8 to 72.1) | 47.6 (45.6 to 49.6) | +3.9 (-0.7 to +8.1) | +10.6 (+7.7 to +13.5) |

With equal class shares, the alignment of the mean has a higher accuracy than no alignment in five of the six combinations of network and collection, with intervals above zero. For DINOv2 the gain is +22.1 (+18.8 to +25.3) points on the first and +19.5 (+16.9 to +21.9) points on the second collection. The difference in the class proportions therefore explains a large part of the negative transfer of the mean alignment. For CORAL it explains a part. On the first collection, equal class shares reduce the loss from 27.3 to 15.9 points for MobileNetV3, from 12.3 to 4.2 points for DINOv2, and no loss is observed for ResNet-50. The accuracy after CORAL remains below that after the alignment of the mean for every network on this collection.

DINOv2 with equal class shares has a higher accuracy than the served classifier on both collections, by +8.7 (+3.8 to +13.6) and +8.5 (+5.2 to +11.6) points with the alignment of the mean, and by +5.6 (+0.6 to +10.4) and +6.0 (+2.7 to +9.0) points with the alignment of the mean and the variances. No other alignment exceeds the served classifier on both collections with intervals above zero.

These values were found in an analysis of the evaluation partitions and depend on known class proportions. The identification of the blights in the second collection remains reversed, with a balanced accuracy of 41.7% (39.1 to 44.0) for DINOv2 with mean alignment. They provide a hypothesis for a further study and not a confirmed improvement.

### 10.4 Labelled photographs of the target

With 30 labelled photographs of the first collection, 10 of each class, in addition to the source, the balanced accuracy on the test partition is 86.3% for MobileNetV3, 80.7% for ResNet-50 and 91.6% for DINOv2, as a mean of five random draws. With 900 labelled photographs it is 91.9%, 88.9% and 92.2%.

These values are an empirical supervised reference for the limit of each representation in the decomposition of Section 4. The difference between this reference and the classifier trained on PlantVillage estimates the transfer gap. It amounts to 14.6 points for MobileNetV3, 36.4 for ResNet-50 and 28.3 for DINOv2. The three representations contain nearly the same information about the classes of this collection, and the loss in the field results mainly from the transfer. The reference is not an upper bound. A different classifier or more labels could attain a higher accuracy, and the confounding of class and acquisition day in the adaptation partition could contribute to the measured one, although the test partition originates from other days.

### 10.5 Distance between the domains

The proxy distance between PlantVillage and the first collection is 2.00 for each network without alignment, the largest possible value. The domain classifier makes no error in cross-validation. CORAL reduces the squared maximum mean discrepancy for MobileNetV3 from 0.355 to 0.016 and the proxy distance to 1.07, while the balanced accuracy decreases from 77.3% to 50.0%. The mean alignment leaves the proxy distance at 1.96 for DINOv2 and increases the accuracy. A smaller distance between the marginal distributions was therefore not associated with a smaller target risk, in agreement with Theorem 1, which contains the joint error as a separate term.

The photographs of the adaptation days and of the evaluation days differ much less, with a proxy distance between 0.29 and 0.76. The hypothesis of equal distributions is rejected at the level of 5% for all three networks.

## 11. Failure analysis

### 11.1 Controlled changes of the source photographs

The controlled changes modify one property of a PlantVillage photograph whose disease is known. The figure shows the change in balanced accuracy for the served recipe on the three networks.

![Balanced accuracy on PlantVillage after controlled changes of single properties](../../research/results/figures/controlled_changes.png)

The scale and the framing of the leaf have the largest effects. If the leaf is reduced to 40% of its size on synthetic foliage, the balanced accuracy of the served classifier decreases by 53.3 points, and if only the central 40% of the leaf is visible, by 27.5 points. The corresponding losses of DINOv2 are 15.6 and 14.7 points. The replacement of the background at constant scale has a smaller effect of 3.9 points, and changes of brightness, saturation, orientation and moderate blur have effects below 3 points for the served classifier. The served recipe contains variations of the background, the illumination and the sharpness and none of the scale. The remaining sensitivity corresponds to the property that the training images do not vary.

For the classifier trained on original photographs alone, the replacement of the background by foliage reduces the accuracy of MobileNetV3 by 21.9 points and blur by 2 pixels by 25.3 points. The variations of the served recipe reduce these losses to 3.9 and 0.3 points.

DINOv2 is the least sensitive of the three networks to nearly all changes, and it nevertheless has a lower accuracy than MobileNetV3 on the field collections. Robustness to controlled changes of the source photographs was thus not sufficient for transfer. The changes do not reproduce the appearance of healthy leaves in close view under natural light, which cause most errors of DINOv2.

### 11.2 Occlusion analysis

| Representation | Area (%) | Influence, original images (%) | Influence, random backgrounds (%) | Influence, served recipe (%) |
| --- | --- | --- | --- | --- |
| MobileNetV3 | 48.3 | 38.3 (37.5 to 39.2) | 36.8 (36.0 to 37.6) | 37.5 (36.7 to 38.3) |
| ResNet-50 | 48.3 | 38.9 (38.1 to 39.8) | 37.8 (37.0 to 38.7) | 38.4 (37.6 to 39.3) |
| DINOv2 ViT-S/14 | 48.3 | 36.6 (35.7 to 37.6) | 34.8 (33.9 to 35.7) | 34.9 (34.1 to 35.7) |

The background occupies 48.3% of the image and accounts for 35% to 39% of the influence on the log-odds of the true class. A square of the leaf therefore has more influence than a square of the background, and the background nevertheless contributes to the prediction in all classifiers. Random backgrounds reduce its share by one to two percentage points for each network, although they increase the accuracy on replaced backgrounds by up to 35 points. The analysis replaces a uniform background by another uniform colour, which is a small intervention. It does not measure the response to a natural background, and it is a less sensitive instrument for this dependence than the replacement of the background in Section 11.1.

### 11.3 Severity of the disease

On unchanged photographs, the recall of the served classifier for late blight is 92% in the quarter of the leaves with the least visible damage and 98% in the quarter with the most. The difference increases under a change of domain. On synthetic foliage the two values are 75% and 92%, and if 60% of the leaf is visible, 54% and 71%. Each quarter contains 62 or 63 leaves. Late blight with little visible damage is therefore particularly sensitive to a change of the imaging conditions. This is relevant for the application, because a diagnosis is most useful before the disease has spread.

### 11.4 Properties of the misclassified field photographs

The error rate of the baseline on the first collection was compared between quarters of four image properties within each class. The rates in the lowest and in the highest quarter are 21.6 and 22.0% for brightness, 27.8 and 17.0% for contrast, 16.1 and 27.7% for sharpness and 21.6 and 25.8% for the proportion of green pixels. Images with low contrast and with fine texture are misclassified more often, and brightness has no clear relation to the errors. These associations are weak in comparison with the effect of the class, and they are descriptive.

Among the 438 answers of the baseline on the first collection with a stated probability of at least 90%, 58 are wrong, and on the second collection 489 of 959.

### 11.5 Categories of errors

For the baseline and the final method, the 36 errors with the highest stated probability and 60 randomly drawn errors were inspected on each collection, 384 images in total, some of which occur in several of these sets. The categories describe the visible content. They were not assigned by a plant pathologist.

**Healthy leaves in close view.** The photographs show a section of a healthy leaf with prominent veins, frequently with water drops or reflections, and no background. They are classified as early blight. PlantVillage shows nearly complete leaves. In the controlled changes, the restriction to the central 40% of the leaf reduces the recall of healthy leaves by the served classifier to 63%. This is the largest category of errors for healthy leaves in both collections.

**Late blight with isolated lesions.** A single brown lesion with a distinct limit lies on an otherwise green leaf and is classified as early blight. In PlantVillage, late blight appears mostly as extended dark areas.

**Early blight with extended necrosis.** The lesions have merged, and the leaf is yellow, curled or dry. These leaves are classified as late blight. The two diseases converge in this stage, and their distinction from a photograph is uncertain.

**Reversed appearance in the second collection.** Photographs with the reference label early blight show mostly large pale areas of dead tissue that extend from the margin or the tip of the leaf, and they are classified as late blight. Photographs with the reference label late blight frequently show many small dark spots on yellowing leaves, and they are classified as early blight. The appearance of both groups resembles the opposite class in PlantVillage more closely than its own.

**Symptoms that are not visible in the evaluated image.** The leaf appears green in the central square that the networks receive, and the lesion lies outside of it or cannot be recognized at 224 by 224 pixels.

The first three categories are consistent with a change of $`P(X \mid Y)`$ through framing and stage of the disease. The fourth indicates a change of the relation between symptoms and labels, which no method that uses only unlabelled photographs of the target can correct.

### 11.6 Separation of the classes by the acquisition

Class, severity of the disease and circumstances of the acquisition are not independent in the field collections. To measure how far the circumstances separate the classes, a logistic regression received only four global properties of the central square: brightness, contrast, sharpness and the proportion of green pixels. It was trained and evaluated within each collection in a cross-validation over groups. A random assignment attains 33.3% for three classes and 50% for two.

| Collection | Three classes (%) | The two blights (%) |
| --- | --- | --- |
| Tanzania 2023 | 64.6 (59.7 to 69.8) | 66.4 (59.3 to 73.2) |
| Tanzania 2025 | 86.0 (83.3 to 88.4) | 88.8 (85.6 to 91.7) |

On the first collection the four properties separate the two blights to a moderate degree, and on the second with 88.8%, compared with 95.7% to 96.7% for the classifiers on the representations of the networks in Section 8.4. A property such as the proportion of green pixels is partly a symptom, because an advanced disease reduces it, so the values do not isolate the acquisition from the severity. They show that a classifier which is trained with labels of the second collection can attain a high accuracy without recognizing the lesions that distinguish the diseases. The accuracy of the references with target labels is therefore no evidence for the recognition of the diseases, and an evaluation within one of these collections would overestimate the accuracy in an application.

### 11.7 Influence of errors in the labels

If a proportion of the blight labels were exchanged at random, the observed accuracy of the identification would move towards 50%. The table contains the accuracy that corresponds to the observed one for three proportions, and the proportion that would reconcile the second collection with the first.

| Method | Observed, 2023 / 2025 (%) | 5% exchanged (%) | 10% exchanged (%) | 20% exchanged (%) | Proportion that reconciles both (%) |
| --- | --- | --- | --- | --- | --- |
| Baseline | 79.0 / 41.6 | 82.2 / 40.6 | 86.2 / 39.5 | 98.3 / 36.0 | 64.5 |
| Final method | 81.1 / 42.9 | 84.5 / 42.1 | 88.8 / 41.1 | 100.0 / 38.1 | 61.5 |
| Chosen on PlantVillage | 89.7 / 33.0 | 94.1 / 31.1 | 99.6 / 28.7 | 100.0 / 21.6 | 71.4 |

The observed accuracy on the second collection would require the exchange of 61% to 71% of its blight labels if the classifiers identified the blights as well as in the first collection. A proportion above 50% is an opposite use of the two names and not a random error, and a smaller proportion would increase the discrepancy instead of explaining it. Errors of the labels can thus explain the result only if they are systematic. The [adjudication procedure](labels.md) describes how independent plant pathologists can decide this question with 240 photographs. It has not been carried out.

## 12. MLOps architecture

The study uses the infrastructure of the baseline and extends it in four places. DVC describes the study in `research/dvc.yaml`, separately from the pipeline of the served model, so that neither can change the results of the other. Every stage lists all modules that its commands import, the locked versions of the packages, its settings, its data and all files that it writes, and a test compares these lists with the source code. The features are stored under an identifier that depends on the weights, the manifests and the code that prepares the images, and an experiment cannot read features that were computed from other inputs. MLflow records every method as a run with its metrics, the checksum of the manifest and the identifier of the features. The model registry distinguishes a release for the laboratory from a release for the field. It grants the second only if the [external criteria](promotion.md) are satisfied in an evaluation that it performs itself on the stored files and the original photographs, and it binds the decision to a checksum of all inputs. A service that is configured for the field does not start with a model that lacks this release.

The service, the monitor, the container images and the Kubernetes deployment are described in the [technical report of the baseline](../report.md) and in the [operations document](../operations.md). The monitor detects the domain shift that this study investigates. Its alarm states that the submitted images differ from the training images, and it does not state that the predictions are wrong.

## 13. Limitations and threats to validity

**Population.** The test partition represents three days of acquisition by one team in one country with one model of telephone. The replication collection originates from the same institution. The intervals quantify the variation between bursts of photographs. They do not include the variation between regions, seasons, cultivars or devices, which the comparison of the two collections shows to be larger.

**Reference labels.** According to the publication on the first collection, plant pathologists verified its classes, and the origin of the labels of the second collection is not documented. No label was confirmed in a laboratory. In the second collection, four sets of near-duplicates carry two labels, and the results of Section 8.4 indicate that its blight labels do not correspond to the same appearance as those of the other two data sets. The study cannot determine whether this difference results from errors in the labels, from other stages or strains of the disease, or from another cause of the damage. The accuracy on the second collection for the two blights is therefore not a reliable estimate of the diagnostic accuracy, and the replication of the hypotheses is affected in the same way. An independent adjudication of the labels by plant pathologists is [prepared](labels.md) and has not been performed.

**Confounding of the healthy class.** The two blights are matched by day. The healthy leaves were photographed on other days and at a closer distance. A classifier that was trained on PlantVillage cannot have learned this association, but a property of the framing can still favour or disfavour the healthy class. The recall of the healthy class is therefore less conclusive than the comparison of the two blights.

**Severity and acquisition.** The severity of the disease is not annotated in the field collections. A difference between two groups of photographs can result from the severity, from the circumstances of the acquisition or from both, and Section 11.6 shows that these circumstances separate the classes. The study cannot attribute the errors to one of them.

**Sampling model.** The guarantees assume that acquisition groups are independent and that the groups of one day and class represent the photographs that could have been taken then. The partitions were assigned at random within these strata, which does not verify the assumption. The certificates depend on the random draw of the calibration photographs, as Section 8.5 quantifies.

**Precision.** The test partition contains 210 bursts. It is too small to establish the non-inferiority of the recall of a class at the margin of 5 points unless the recall improves, as the [external criteria](promotion.md) explain. A difference of less than about nine percentage points between two methods can remain undetected. The sensitivity analyses evaluate many variants on the same test partition. They are descriptive, and their extreme values are subject to selection.

**Exploratory analyses.** The division of the task, the references with labels of the second collection and the evaluation of the alignment with equal class shares on the second collection were added after the first results were known. They generate hypotheses and do not confirm them. An alignment with equal class shares requires knowledge of the class proportions of the target, which is not available in the intended application.

**Scope of the methods.** The networks are frozen, the classifier has a fixed penalty, and only alignments of the first two moments are evaluated. The study makes no statement about networks that are trained or adapted on plant images, about methods that use several source domains, or about larger representations.

**Independence of the representations.** The networks were pretrained on collections of images from the web. The two Tanzanian collections were published after the release of all three networks, so they cannot be part of the training data of these networks. The same is not known for PlantVillage and PlantDoc.

**Properties that were not measured.** The collections contain no annotation of the number of leaves, the severity of the disease or the distance to the camera. The influence of several leaves in one photograph was therefore not measured on field photographs, and the composition on synthetic foliage in Section 11.1 represents only a part of this condition.

**Inspection of the errors.** The categories of errors were assigned by visual inspection without the participation of a plant pathologist.

## 14. Conclusion

The study asked under what conditions a classifier trained on laboratory photographs generalizes to photographs taken in the field, and how its reliability can be maintained. The results support four statements within the limits of Section 13.

The accuracy on the source domain does not determine the accuracy in the field. The twelve classifiers without alignment attain at least 96.1% on PlantVillage and differ by up to 36 percentage points on the first field collection, and the order of the methods changes between the two collections. The served classifier attains 77.3% and 47.9%, and none of the 30 methods of the protocol exceeds it on both.

The loss in the first collection is mainly a transfer gap. A linear classifier with a small number of labelled target photographs attains approximately 90% on the same representations. The unsupervised alignments did not reduce this gap reliably, and covariance alignment increased it. The class proportions of the source and the adaptation set are a substantial part of the explanation for the alignment of the mean, in agreement with the theoretical analysis. If they are taken into account, the alignment of the mean for DINOv2 attains 86.0% and 56.4% on the two collections. This result is exploratory and requires a confirmation on new data.

The two field collections are not consistent with each other. All methods detect diseased leaves in the second collection with more than random accuracy, and all of them assign the blights in contradiction to the reference labels, including classifiers that were trained with field labels of the first collection. A conclusion about the diagnostic accuracy that is based on one public collection can therefore depend on the labelling of this collection.

Reliability guarantees hold for the population on which they were calibrated. The certified threshold satisfied its risk limit on the collection from which its calibration groups were drawn and violated it on the second. Calibration on PlantVillage was not informative for either. A novelty test with a reference from the first collection recognizes most diseased leaves of the second as unfamiliar, so a change of the population can be detected without labels, and the remaining answers are nevertheless too often wrong. A deployment in a new region therefore requires a labelled calibration sample from that region, and the detection of a shift by the monitor indicates that such a sample is needed.

The served model is not replaced. The registry refuses its release for the field, and its use for diagnosis in the field is not supported. Further progress requires field photographs whose disease was confirmed in a laboratory, from several regions and seasons, with all classes photographed on the same days and at the same distance.

## 15. Reproducibility appendix

All results are generated from public data by the commands below, which are executed from the root of the repository. The first command rebuilds the baseline and downloads PlantVillage. The second runs the study. It downloads the selected field photographs from Zenodo, computes the features, trains and evaluates all methods, and writes the tables and figures.

```bash
uv sync --all-extras
source .venv/bin/activate
dvc repro
dvc repro research/dvc.yaml
python -m potato_leaf.shift.tables
pytest tests/test_research.py
```

The command `python -m potato_leaf.shift.manifest --verify` additionally rebuilds the manifest of the field photographs from the published archives, which it reads one after the other. The workflow `Research` performs the same steps on machines of GitHub, and the committed results were generated by it. At its end it compares the new probabilities and conclusions with the committed ones, and it reports an error if a classifier assigns more than 1% of the photographs to another class, or if the result of a hypothesis test, of an external criterion or of the registry differs.

The probabilities that every method assigns to every photograph are stored in `research/results/parts`. The reference values of the novelty test, the evidence of the evaluated bundles and their measured cost are stored beside them. All tables, intervals, tests and figures of this report are computed from these files and do not require the photographs or the networks. The tests recompute every result from the stored probabilities and compare each table of this document with it.

| Network | Processor | Features of all images (min) | Fits and evaluations (min) | Peak memory (MB) | Largest difference between ONNX and PyTorch |
|---|---|---|---|---|---|
| MobileNetV3 | AMD EPYC 9V45 96-Core Processor, 4 cores | 2 | 3 | 2,814 | 9.8e-07 |
| ResNet-50 | AMD EPYC 7763 64-Core Processor, 4 cores | 27 | 7 | 3,298 | 3.5e-06 |
| DINOv2 ViT-S/14 | AMD EPYC 9V45 96-Core Processor, 4 cores | 30 | 2 | 3,348 | 1.4e-05 |

The results were computed at commit `70eb6ed8a3a6` with Python 3.12.16, numpy 2.6.0, scikit-learn 1.10.0, scipy 1.18.1, onnxruntime 1.32.0, torch 2.16.0, timm 1.0.32 and pillow 13.0.0.

The partitions, the cross-validation, the image versions, the controlled changes and all resampling procedures use fixed seeds, which are part of the source code. The weights of the networks are identified by SHA-256 checksums in `research/params.yaml`, the photographs by the checksums in `data/manifest.csv` and `research/data/targets.csv`, and the Python packages by `uv.lock`. Features computed on different processors differ in the last digits.

The study was executed twice, [first](https://github.com/SaadQacif/Saad-MLOps-Project/actions/runs/53009215056) with version 1.0 of the protocol and [then](https://github.com/SaadQacif/Saad-MLOps-Project/actions/runs/53024220896) with version 1.2. The predictions of the classifiers on MobileNetV3 are identical in both executions. The accuracies of the classifiers on the other two networks, whose features were computed on different processors, changed by at most 0.3 percentage points for ResNet-50 and by at most 0.1 for DINOv2. The manifest of the field photographs was also [rebuilt](https://github.com/SaadQacif/Saad-MLOps-Project/actions/runs/53021524329) from the published archives on another machine, after an attempt in the first execution had ended with an interrupted download. The result is identical to the committed file.

## 16. References

J. G. A. Barbedo, Factors influencing the use of deep learning for plant disease recognition, *Biosystems Engineering* 172, 2018. S. Ben-David, J. Blitzer, K. Crammer, A. Kulesza, F. Pereira and J. W. Vaughan, A theory of learning from different domains, *Machine Learning* 79, 2010. C. K. Chow, On optimum recognition error and reject tradeoff, *IEEE Transactions on Information Theory* 16, 1970. R. El-Yaniv and Y. Wiener, On the foundations of noise-free selective classification, *Journal of Machine Learning Research* 11, 2010. K. P. Ferentinos, Deep learning models for plant disease detection and diagnosis, *Computers and Electronics in Agriculture* 145, 2018. Y. Geifman and R. El-Yaniv, Selective classification for deep neural networks, *Advances in Neural Information Processing Systems* 30, 2017. R. Geirhos, J.-H. Jacobsen, C. Michaelis, R. Zemel, W. Brendel, M. Bethge and F. A. Wichmann, Shortcut learning in deep neural networks, *Nature Machine Intelligence* 2, 2020. I. Gulrajani and D. Lopez-Paz, In search of lost domain generalization, *ICLR*, 2021. C. Guo, G. Pleiss, Y. Sun and K. Q. Weinberger, On calibration of modern neural networks, *ICML*, 2017. K. He, X. Zhang, S. Ren and J. Sun, Deep residual learning for image recognition, *CVPR*, 2016. S. Holm, A simple sequentially rejective multiple test procedure, *Scandinavian Journal of Statistics* 6, 1979. A. Howard, M. Sandler, G. Chu, L.-C. Chen, B. Chen, M. Tan et al., Searching for MobileNetV3, *ICCV*, 2019. D. P. Hughes and M. Salathé, An open access repository of images on plant health to enable the development of mobile disease diagnostics, arXiv:1511.08060, 2015. H. Laizer, N. Mduma, D. Machuve, T. Lyimo, C. Babirye, J. Swai and A. Siwingwa, Irish potato imagery dataset for early detection of crop diseases, Zenodo, doi:10.5281/zenodo.8286529, 2023. H. Laizer and N. Mduma, Irish potato imagery dataset for detection of early and late blight diseases, *Data in Brief* 60, 111549, 2025. O. Ledoit and M. Wolf, A well-conditioned estimator for large-dimensional covariance matrices, *Journal of Multivariate Analysis* 88, 2004. N. Mduma and R. Mtali, Irish potato leaf image dataset (healthy, early blight, late blight), Zenodo, doi:10.5281/zenodo.17553016, 2025. S. P. Mohanty, D. P. Hughes and M. Salathé, Using deep learning for image-based plant disease detection, *Frontiers in Plant Science* 7, 2016. M. A. Noyan, Uncovering bias in the PlantVillage dataset, arXiv:2206.04374, 2022. M. Oquab, T. Darcet, T. Moutakanni, H. Vo, M. Szafraniec, V. Khalidov et al., DINOv2: learning robust visual features without supervision, arXiv:2304.07193, 2023. Y. Ovadia, E. Fertig, J. Ren, Z. Nado, D. Sculley, S. Nowozin, J. V. Dillon, B. Lakshminarayanan and J. Snoek, Can you trust your model's uncertainty? Evaluating predictive uncertainty under dataset shift, *Advances in Neural Information Processing Systems* 32, 2019. D. Singh, N. Jain, P. Jain, P. Kayal, S. Kumawat and N. Batra, PlantDoc: a dataset for visual plant disease detection, *CoDS-COMAD*, 2020. B. Sun, J. Feng and K. Saenko, Return of frustratingly easy domain adaptation, *AAAI*, 2016. V. Vovk, A. Gammerman and G. Shafer, *Algorithmic Learning in a Random World*, Springer, 2005. R. Wightman, H. Touvron and H. Jégou, ResNet strikes back: an improved training procedure in timm, arXiv:2110.00476, 2021. H. Zhao, R. T. des Combes, K. Zhang and G. J. Gordon, On learning invariant representations for domain adaptation, *ICML*, 2019.
