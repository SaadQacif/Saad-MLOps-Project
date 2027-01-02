# Statistical model promotion

The served model is changed only by `python -m potato_leaf.release`. The command compares a candidate with the served model, appends the decision to a history that is linked by checksums, and records the identifier of the served model for the container build. This page defines the decision rules. `tests/test_release.py` verifies them on random sequences of releases, rejections, rollbacks and disk failures. Every release holds for a scope. The rules on this page release a model for the scope `laboratory`, which means photographs of single leaves on a uniform background. The scope `field`, which means photographs from farms, requires in addition the [external criteria](research/promotion.md), and the registry grants it only after it has evaluated the stored model on the field photographs itself.

## Evidence

Each training recipe is evaluated on leaves that were excluded from training, in five repetitions of five-fold cross-validation and under five image conditions: the original photograph, a replaced background, a rotation by 90 degrees, a reduction of the illumination by 40%, and blur. The evidence file contains, for each leaf and condition, the proportion of correct predictions. It identifies the recipe and the protocol by checksums of the settings, of the data manifest and of the code that transforms the images.

The registry validates the evidence before any test. The identifier of the bundle must follow from its content, the evidence must originate from the recipe of the bundle, both must refer to the manifest in the repository, and the evidence must contain exactly the leaves of this manifest with their true classes. Two models are compared only if they were evaluated under the same protocol on the same leaves.

The evidence refers to the training recipe. The released bundle is obtained by applying the recipe to all leaves, so no leaf remains on which the bundle itself could be evaluated.

## Decision rules

A candidate must satisfy every criterion. The thresholds are defined in `params.yaml`, and the test is derived in [statistics.md](statistics.md).

| Criterion | Quantity | Requirement |
|---|---|---|
| Minimum performance | accuracy in each of the five conditions | above 92% to 95%, depending on the condition |
| Minimum performance | recall of each class, averaged over the conditions | above 92% for the blights, 80% for healthy leaves |
| Non-inferiority | accuracy in each condition, relative to the served model | loss of less than 2 percentage points |
| Non-inferiority | recall of each class, relative to the served model | loss of less than 3 percentage points for the blights, 15 for healthy leaves |
| Superiority | mean accuracy over the conditions, relative to the served model | increase of more than 0 percentage points |

The first release requires only the criteria of minimum performance. An improvement in one quantity does not compensate for a deterioration in another. The mean accuracy was specified as the quantity for superiority before any comparison. A candidate that is equivalent to the served model is rejected, because a replacement without a measurable improvement introduces operational risk without benefit.

If the leaves are independent, a candidate that violates a criterion is promoted with probability at most 5%, simultaneously for all candidates that are proposed on the same leaves. The registry counts the proposals and requires an e-value of 40 for the first, 120 for the second and 480 for the third. The candidates must be selected without reference to their scores on these leaves, which the registry cannot verify for leaves that are also training data. For the scope `field` it enforces this condition by a declaration. Evidence from cross-validation satisfies the assumption of independence only approximately, and [statistics.md](statistics.md) quantifies the effect. In the simulation shown below, the candidate corrects most errors on diseased leaves and loses recall on healthy leaves. A decision based on mean accuracy alone promotes a candidate that loses 20 percentage points of this recall in nine of ten runs.

![Promotion probability under each decision rule, simulated](../results/release.png)

The thresholds were chosen with knowledge of the results of the recipes in `results/release.json`. The decisions among these recipes therefore illustrate the procedure, and the guarantee applies to subsequent candidates.

The evaluated recipes include a support vector machine, a multilayer perceptron and a random forest on the MobileNetV3 representation and the same three classifiers on the image descriptors. Of these, only the multilayer perceptron on the MobileNetV3 representation satisfies the criteria of minimum performance, and none satisfies the criteria for replacing the linear classifier. A different classifier is proposed by setting `train.classifier` in `params.yaml` and submitting the bundle that `dvc repro` produces.

## State transitions

A model in the registry is served in one scope, superseded, withdrawn or rejected. Six events are recorded. The registry stores the state of a superseded model as `earlier`.

| Event | Precondition | Effect |
|---|---|---|
| First release | no model is served, and the criteria of minimum performance are satisfied | the model is served |
| Release | all criteria are satisfied relative to the served model | the model is served, and its predecessor is superseded |
| Declaration | a model is served, the labels of new field photographs were reviewed, and no photograph of their test partition was examined before | the candidates for the field, their order, the limits and the served model are fixed until the next release or rollback |
| Extension | the served model has the scope `laboratory`, was declared as a candidate, and satisfies the external criteria that need no comparison | the same model is served with the scope `field` |
| Rejection | at least one criterion is not satisfied | only the history changes |
| Rollback | a superseded release exists | the most recent superseded model is served in its scope, and the current release is withdrawn |

All other requests are refused without any change of state. This includes evidence with missing or impossible values, evidence of another recipe, protocol, leaf or class, a file that does not match its checksum, a bundle whose identifier does not follow from its content, a stored copy that belongs to another model, a model that is already served in the requested scope, a withdrawn model, a release for the laboratory while a model for the field is served, a candidate for the field that was not declared or that was already evaluated, a review of the labels that is incomplete or does not confirm them, field photographs that were examined before, field photographs that are missing or different from the manifest, and a registry that is locked, corrupted or unreachable. The service does not access the registry at run time and continues with its model in all of these cases.

## Invariants and integrity limitations

At most one model is served. A served model has satisfied every criterion on record, and the checksums of its files and of the evidence for its release are verified on use. A model with the scope `field` has in addition satisfied the external criteria, and the registry repeats this decision from the stored evidence at every command. A withdrawn model is never served again, and a model that returned from the field to the laboratory is not released for the field a second time. The history is append-only. Each record contains its own checksum and that of its predecessor, and replaying the history reproduces the current state. The checkpoint `.release-checkpoint`, stored outside the registry, contains the number of records and the last checksum, so the removal of the most recent records is detected. MLflow stores a second copy of this checksum. After the history has been compared with another record, `status --accept-history` writes a new checkpoint.

These measures detect accidental corruption and partial manipulation. They do not protect against a party with write access to the registry, the checkpoint and MLflow, which requires storage that does not permit modification. An interrupted command leaves either the complete decision in the history or no part of it, and the next command repairs the files `.env` and `registry/served.json`, which repeat the served model for the container build.
