# Uncertainty and adjudication of the field labels

The accuracy of every classifier on the field collections is measured against the published labels. According to the publication on the first collection, plant pathologists verified its classes. The record of the second collection does not describe how its labels were assigned, and neither reports a confirmation in a laboratory. The results of the [report](report.md) indicate that the labels of the two blights may not have the same meaning in both collections. This page states what can be concluded without new annotations and defines the procedure for an independent verification. The verification has not been performed, because it requires plant pathologists.

## Influence of exchanged labels

Suppose that a proportion $`q`$ of the labels of the two blights is exchanged, independently of the image given the class. If a classifier identifies the blight correctly with probability $`a`$, its observed accuracy is

```math
a' = a (1 - q) + (1 - a) q , \qquad \text{so that} \quad q = \frac{a - a'}{2a - 1} \quad \text{and} \quad a = \frac{a' - q}{1 - 2q} .
```

The first equation has a consequence for the comparison of the collections. For $`a \ge 1/2`$ and $`q \le 1/2`$ the observed accuracy is at least one half. An observed accuracy that is significantly below one half therefore requires either that more than half of the labels are exchanged, which is an opposite use of the two names and not a random error, or that the classifier itself is worse than chance on these photographs, which a class-dependent acquisition or a different appearance of the diseases can cause. Moderate random errors of the labels cannot explain it. The report applies this argument to the second collection.

## Sample

The command `python -m potato_leaf.shift.labels draw FOLDER` prepares the material for the experts. For the two published collections it draws 40 photographs of each class from the test partition of the first and 40 from the second, which gives 240 photographs. Within a class and a collection every photograph has the same chance, and none is drawn twice. Two photographs of one acquisition group can be drawn. This does not affect the certificate, because its only random quantity is the draw (Proposition 15 of the [theoretical framework](theory.md)).

The draw follows from a seed and the checksums of the photographs. For the two published collections the seed is a constant of the program, since these photographs cannot support a release. For a release the seed has to come from the registry, whose command `release sample` creates it after the manifest has been stored, and it is passed on with the option `--seed`. Without this order, a person who knows the rule could assemble the files so that easy photographs are drawn. The options `--manifest` and `--photographs` name the other set of field photographs.

The photographs receive neutral numbers. Their pixels are stored at the original resolution without the time, the place and the camera, because the day of acquisition identifies the class. The form contains the numbers and no information about the collection, the class or the prediction of a model. The file `key.csv` connects the numbers with the manifest and remains with the investigator.

If the published labels agree with the adjudicated class for 90% of 120 photographs, the standard error is 2.7 percentage points, so agreement of 90% is distinguished from agreement of 80% in one collection with a probability above 90%. For the exchange of the two blights, 80 photographs of each collection are available, which distinguishes an exchange of 65% from one of 10% with near certainty.

## Procedure

At least three plant pathologists who did not take part in the collections classify the photographs independently. They work without contact with each other, with the original resolution, and without knowledge of the published labels or of this study's results. The permitted answers are early blight, late blight, healthy, other, and cannot tell. The last two answers are necessary because other diseases, deficiencies and damage by insects occur in the field and because a single photograph may be insufficient.

Each expert returns the completed form as `form-NAME.csv`. The command `python -m potato_leaf.shift.labels score FOLDER` verifies that every photograph has a permitted answer, reports Cohen's kappa for each pair of experts, and compares the decision of the majority with the published labels for each collection, with intervals from a resampling of the groups. Photographs without a majority are counted and not decided. The complete table of published and adjudicated classes shows whether an error is random or systematic.

## Approval for a release

A release of a model for the field requires the review as a file. The command

```bash
python -m potato_leaf.shift.labels approve FOLDER --name "NAME" --manifest MANIFEST
```

writes `review.json` with the checksum of the manifest, the date, the name of the person who is responsible, and the answer of every expert to every photograph. The registry accepts no summary. It determines from the manifest and its own seed which photographs had to be shown, verifies that at least three experts answered all of them, and computes for each class in each collection the proportion whose published label the majority confirms. A photograph without a majority counts as not confirmed. The lower confidence limit for all photographs of this class in the test partition has to exceed 80%. The limit is the exact one for a draw without replacement. With 214 photographs of a class, as in the first collection, a limit above 80% at the level of 2.5% requires that at least 37 of the 40 photographs are confirmed. The first complete review of a manifest decides. An approver signs the declaration that contains its checksum.

The [external criteria](promotion.md) describe the further conditions. The names of the experts and the approval are statements of the investigator, which a program cannot verify.

## Use of the result

The adjudicated classes serve three purposes that are fixed here in advance. The agreement with the published labels quantifies their error for each collection and class. The accuracy of the baseline and of the final method is computed again on the decided photographs. If the majority exchanges the two blights in one collection, the results of this collection are reported with both sets of labels, and no classifier is trained or selected with the adjudicated classes of the test partitions. A confirmation of the disease by a laboratory test of the leaf would be preferable, and it is impossible for photographs that were taken in the past.
