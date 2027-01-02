# Audit of the repository and the data

This document records the state of the project before the study on domain shift. It covers the reproduction of the baseline, the integrity of the data, the statistical methodology and the engineering. The data audit uses no classifier, so it does not influence the evaluation that the [protocol](protocol.md) defines. The counts are produced by the commands `python -m potato_leaf.shift.audit` and `python -m potato_leaf.shift.manifest` and are stored in `research/results/audit.json` and `research/results/collections.json`.

## 1. Baseline

The baseline is the served recipe: a frozen MobileNetV3 representation, four augmented versions of each PlantVillage photograph, and a linear classifier with an L2 penalty of 100. Continuous integration rebuilds it from the public data on every change and compares 1,404 values with the committed results. The last complete run before this audit reproduced all of them. The accuracy is 98.3% on held-out leaves, 96.7% on replaced backgrounds and 57.7% on the 222 PlantDoc images. These results are preserved in `results/` and in the [technical report](../report.md), and the study adds its results in a separate directory.

## 2. PlantVillage

The potato subset contains 2,152 photographs of 538 leaves, with four photographs of each leaf and 38 healthy leaves. All files differ in content. A search for copies, described in Section 5, finds no photograph that occurs under two leaf identifiers. The leaf is therefore a valid unit for partitioning.

The classes were photographed in separate sessions. Eight border pixels predict the class with an accuracy of 85.0%, and holding out blocks of the acquisition sequence reduces the accuracy of the served recipe by 1.0 percentage points relative to held-out leaves. The background is thus a feature that predicts the class in the source domain only. The licence is CC BY-SA 3.0.

## 3. PlantDoc

PlantDoc contains 117 images labelled early blight and 105 labelled late blight. It contains no healthy potato leaf, so it does not support any statement about the healthy class. The images originate from search engines and were labelled according to the pages on which they appeared (Singh et al., 2020). The licence is CC BY 4.0.

Seven photographs occur in both classes, and a further three occur twice in one class. The file names state the disease for 133 images. Of the 117 images in the class early blight, 13 have file names that refer to late blight, and of the 105 images in the class late blight, one refers to early blight. At least six images in the class early blight and one in the class late blight refer to tomato. The conflicts are concentrated in the class early blight, so the error rate of the labels differs between the classes.

The images were inspected repeatedly during the development of the baseline, and their results were known when the present study was planned. PlantDoc is therefore not an independent test set. The study reports results on it as exploratory, both for all images and for the subset without copies, conflicts and other species.

## 4. Field collections from Tanzania

**Collection of 2023.** The first collection was published by Laizer et al. (2023) and is described by Laizer and Mduma (2025). It contains 58,709 photographs from farms in the regions of Mbeya, Iringa, Njombe and Songwe, which were acquired with mobile phones. According to the authors, plant pathologists verified the classes, and no laboratory confirmation is reported. The licence is CC BY 4.0.

Four files cannot be decoded. Of the remaining 58,705 files, 20,065 are identical to another file of the same class, and 86 contents occur in more than one class. After the removal of the copies and of these contents, 38,468 photographs remain, of which 6,137 show early blight, 13,029 late blight and 19,302 healthy leaves. The number of files therefore overstates the size of the collection, in particular for early blight, where 65% of the files are copies. Among the remaining photographs, 4,787 pairs are near-duplicates.

The capture times show that photographs were taken in bursts. The median interval between consecutive photographs of early blight is less than one second. The bursts that are separated by more than 10 seconds number 420 for early blight, 1,292 for late blight and 1,761 for healthy leaves. These bursts, and not the photographs, are the independent units.

The classes were photographed on different days. Healthy leaves were photographed almost exclusively until 25 January 2023 and diseased leaves after this date, and 82% of the early blight photographs were taken on a single day. A rule that predicts the most frequent class of the day attains an accuracy of 97.0%. A random partition of this collection would therefore measure the recognition of the day at least in part, and results of classifiers that were trained and evaluated on random partitions of it are not evidence of disease recognition. The healthy photographs are also framed more closely than the photographs of diseased leaves.

**Collection of 2025.** The second collection (Mduma and Mtali, 2025) contains 16,008 files from the same institution, with a licence CC BY 4.0. The photographs of diseased leaves were taken with other phones on 5 and 13 December 2024 and show mostly detached leaves on soil. The healthy photographs contain no capture time and show close views of single leaves. The study examined a systematic sample of one fifth of the different contents, which contains 2,900 photographs.

Many healthy photographs of this collection are rotated copies of each other that were stored under distant file numbers. In the sample, 194 of the 847 healthy photographs have such a copy. The two blights contain bursts of the same leaf, and four sets of near-duplicates occur in both classes with capture times that differ by a few seconds, so the same leaf received two labels. No photograph of the sample is a near-duplicate of a photograph of the first collection.

## 5. Method for the detection of copies

Two files are identical if their SHA-256 checksums agree. Copies that were resized, compressed, mirrored or rotated by a right angle are identified in two steps. Pairs of images are candidates if their perceptual hashes, which contain the signs of the 63 lowest frequencies of the discrete cosine transform, differ in at most 10 bits in one of five orientations. A candidate pair counts as one photograph if the correlation of the grey images at 64 by 64 pixels is at least 0.95. The second step is necessary for PlantVillage, where single leaves on a uniform background have similar hashes. On PlantDoc the correlations of the candidates are either above 0.98 or below 0.81, so the result does not depend on the exact threshold. The ten pairs above the threshold were confirmed by visual inspection. The method does not detect copies with a different crop, and the counts are lower bounds. For the field collections, one photograph of all that are linked is retained.

## 6. Leakage

Photographs of one PlantVillage leaf never occur in both training and test sets of the baseline. The scaling of the features, the principal components, the calibration of the support vector machine and the novelty test are fitted on the training leaves of each fold. PlantDoc was not used for training or for the selection of a hyperparameter in the baseline.

Three residual sources of optimism remain. The hyperparameters of the baseline were chosen by investigators who had access to all PlantVillage photographs. The thresholds of the promotion rules were chosen with knowledge of the results of the compared recipes. The perturbations used for testing resemble those used for augmentation. The [technical report](../report.md) states the first two, and the third is the reason for an evaluation on data from other sources.

## 7. Statistical methodology

The confidence intervals of the baseline are obtained by resampling leaves, and the promotion tests treat the leaf as the unit. The dependence between the folds of the cross-validation is acknowledged, and its effect on the error rate was estimated by simulation.

The intervals for PlantDoc treat the 222 images as independent, although it contains copies. The study replaces them by intervals that resample groups. The accuracy on PlantDoc depends on the class proportions and is not comparable with the accuracy on a collection that contains three classes. The study uses the balanced accuracy.

The novelty test rejects 99.3% of the PlantDoc images. A classifier that abstains on these images has nearly no coverage outside the laboratory. The rejection rate therefore demonstrates the detection of the shift and does not demonstrate a reliable classification of field photographs. The study evaluates risk and coverage together.

## 8. Engineering

The audit examined the points raised in earlier reviews. The identifier of a model is a checksum of its content, the evidence for a promotion must contain exactly the leaves of the manifest with their true classes, intermediate images are bounded by the size of the input, malformed records stop the monitor with a distinct exit code, and the web application obtains its predictions from the monitored service. Each of these properties is verified by a test. The documentation states that a party with write access to the registry, the checkpoint and MLflow can modify the history.

Two defects were found and corrected during this audit. Photographs from many mobile phones contain a second image, such as a depth map, and the decoder reports them as a separate format. The service did not recognize this format and returned an internal error. It now processes the first image, and a test covers the case. The documentation of the monitor stated an error probability of 5% for the test with labels, whereas the configuration uses 1%. The documentation was corrected.

## 9. Claims

The documents of the baseline claim neither a diagnostic accuracy in the field nor readiness for agronomic use. The audit found one statement that exceeded the evidence. The README stated that the service recognizes the difference between laboratory and field photographs. It was replaced by the measured rejection rates.

## 10. Consequences for the study

The study requires an external data set with all three classes, with documented acquisition and with labels that were not derived from web pages. The Tanzanian collections satisfy these requirements after the removal of copies and conflicting labels. Their classes are confounded with the date of acquisition and with the framing of the photograph. A classifier that was trained on PlantVillage cannot have learned these associations. They can nevertheless change its measured accuracy, if a property that is specific to one class in the collection resembles a property on which the classifier depends. The protocol therefore samples the two blights from the same days, in equal numbers of groups. The healthy photographs originate from other days, and results for the healthy class are interpreted with this limitation. A method that uses target labels can learn the associations directly, so its accuracy is an upper bound.

## 11. Similarity and proximity of the partitions

The manifest assigns whole acquisition groups to the partitions, and no content and no near-duplicate occurs twice. Two weaker forms of dependence can remain, which are photographs that resemble each other without being copies, and groups of the same plant. The command `python -m potato_leaf.shift.neighbours` measures both on the original files and writes `research/results/neighbours.json`.

The first measurement concerns the 3,789 field photographs of the manifest and the 2,152 PlantVillage photographs. It uses the method of Section 5 with a wider search, in which the perceptual hashes of a candidate pair may differ in 14 of 63 bits. Among the candidates, no pair of photographs in different partitions, and no pair of a field photograph and a PlantVillage photograph, has a correlation of 0.85 or more. One pair reaches 0.80, in the adaptation and the calibration partition.

The second measurement uses the capture times. Of the 210 groups of the test partition, 21.9% have a group of the same class within 30 seconds in the selection or the calibration partition, 36.2% within 60 seconds and 72.4% within five minutes. Such groups may show one plant or neighbouring plants. No classifier is trained on these partitions, so the accuracies on the test partition are not affected. The selection of the final method and the certified thresholds use photographs that may be closer to the test partition than photographs of another farm would be, and the independence of the groups is uncertain. Section 9 of the [report](report.md) repeats the certificates and the hypothesis tests with longer pauses between two groups. New photographs for a release have to satisfy a stricter rule. The [protocol for a prospective validation](prospective.md) assigns whole farms to one partition.

## 12. Verified and inferred identifiers

The identifiers that define the independent units have a different origin in each collection. In PlantVillage, the names of the files contain the number of the leaf, which the publishers assigned. In the Tanzanian collection of 2023, a group is inferred from capture times with a limit of 10 seconds. In the collection of 2025, the groups of diseased leaves are inferred with a limit of 20 seconds, and those of healthy leaves are blocks of six neighbouring file numbers, because these files contain no capture time. Neither Tanzanian collection contains an identifier of the plant, the plot or the farm.

Only the leaves of PlantVillage are therefore verified units. Every statement about the field that requires independent groups depends on the assumption that an inferred group does not share a plant with another one. Proposition 12 of the [theoretical framework](theory.md) states how much evidence remains if it does, and the report applies it to every certificate.

## 13. Sampling, class proportions and estimands

The quantities that the study estimates are determined by the way in which the photographs were sampled and not only by the classifier. The following table states the effect of each step.

| Step | Effect on the estimated quantity |
|---|---|
| Removal of copies | a photograph has the weight one, however often the publishers stored it; the estimates describe different photographs and not files |
| Exclusion of contents with several labels | the estimates describe photographs with a unique published label, and the error rate of the labels is underestimated |
| At most five photographs of each group | a long series has at most five times the weight of a single photograph; the risk of a random photograph refers to this weighting |
| Equal numbers of photographs of each class | the proportions of the classes are not those of a field; the balanced accuracy and the recall of a class do not depend on them, whereas the accuracy, the selective risk, the coverage and the Brier score do |
| Equal numbers of groups of both blights on each day | the blights are compared under the same conditions; the average describes the three sampled days with these weights |
| Every fifth photograph of the second collection | the sample represents the order of the files, and groups with many photographs are represented more often |
| Weights of the classes in the training of the classifiers | each class has the same total weight, so the 7% of healthy leaves in PlantVillage do not lower the predicted probability of this class |

The selective risk at a threshold is consequently a statement about a population with equal proportions of the three classes. For other proportions it lies between the smallest and the largest risk of the single classes, which is the reason for the criterion for each class in the [external criteria](promotion.md).

## 14. Provenance of the data and of every transformation

Every photograph is identified by the SHA-256 checksum of the file that its publishers distribute. The manifests `data/manifest.csv`, `research/data/plantdoc.csv` and `research/data/targets.csv` contain these checksums with the class, the group and the partition, and for the field photographs the name of the archive and the file. Each step that reads photographs verifies the checksums first and stops if one differs.

The transformations are steps of two DVC pipelines, `dvc.yaml` and `research/dvc.yaml`. Each step lists its command, its inputs including the modules and the locked versions of the packages, its parameters and its outputs, and a test compares these lists with the imports of the code. The features of a network are stored under an identifier that is computed from the weights, the manifests and the text of the modules that prepare the images. The command `python -m potato_leaf.shift.manifest --verify` rebuilds the manifest of the field photographs from the published archives. The file [`research/provenance.json`](../../research/provenance.json) connects each principal claim of the project with its value, the result file and its checksum, the steps that led to it with their commands and inputs, and the recorded executions.

## References

H. Laizer, N. Mduma, D. Machuve, T. Lyimo, C. Babirye, J. Swai and A. Siwingwa, Irish potato imagery dataset for early detection of crop diseases, Zenodo, doi:10.5281/zenodo.8286529, 2023. H. Laizer and N. Mduma, Irish potato imagery dataset for detection of early and late blight diseases, *Data in Brief* 60, 111549, 2025. N. Mduma and R. Mtali, Irish potato leaf image dataset (healthy, early blight, late blight), Zenodo, doi:10.5281/zenodo.17553016, 2025. D. Singh, N. Jain, P. Jain, P. Kayal, S. Kumawat and N. Batra, PlantDoc: a dataset for visual plant disease detection, *CoDS-COMAD*, 2020.
