# How a model is released, rejected and withdrawn

`python -m potato_leaf.release` is the only way in which the served model changes. It compares a new model with the served one, writes the decision to a history whose lines are chained by checksums, and names the served model for the container build. This page states the rules. `tests/test_release.py` checks them, with random sequences of releases, rejections, rollbacks and disk errors.

## Evidence

Each training recipe is measured on leaves that were held out of training, in five repetitions of five-fold cross-validation and under five image conditions: the original photograph, a new background, a quarter turn, 40% less light, and blur. The evidence file holds one number per leaf and condition, the share of right answers. It names the recipe and the protocol by checksums of the settings, the photographs' manifest and the code that changes the images.

Before any test, the registry checks that the pieces belong together. The name of a bundle has to follow from its content, the evidence has to come from the bundle's own recipe, the bundle and the evidence have to rest on the manifest in the repository, and the evidence has to hold exactly the leaves of that manifest with their true classes. Two models are compared only under the same protocol, on the same leaves with the same classes.

The evidence describes the recipe. The bundle is that recipe fitted once more on all leaves, so no leaf is left on which the bundle itself could be measured.

## Rules

A model has to pass every check. The limits are in `params.yaml` and the test is described in [statistics.md](statistics.md).

| Check | Quantity | Needed |
|---|---|---|
| Floor | Accuracy in each of the five conditions | above 92% to 95%, by condition |
| Floor | Recall of each class, averaged over the conditions | above 92% for the blights, 80% for healthy leaves |
| Loss | Accuracy in each condition, against the served model | less than 2 points lost |
| Loss | Recall of each class, against the served model | less than 3 points for the blights, 15 for healthy leaves |
| Gain | Mean accuracy over the conditions, against the served model | more than 0 points gained |

The first release has no served model to compare with and needs the floors only. A gain in one quantity never makes up for a loss in another. The mean accuracy was fixed as the quantity to improve before any comparison was made. A model that is as good as the served one is rejected, because a change without a gain only adds risk.

When the leaves are independent, a model that breaks a rule is released with probability at most 5%, over all models that are ever proposed on the same leaves. The registry counts the proposals and asks for more evidence each time: 40 for the first, 120 for the second, 240 for the third. The proposals have to be chosen without a look at their scores on these leaves. The evidence from cross-validation meets the condition of independence only nearly, and [statistics.md](statistics.md) shows how much that matters. In the simulation below, a new model repairs most errors on diseased leaves and loses healthy ones. The common rule of releasing whatever is more accurate on average lets it through nine times in ten when it loses 20 points of the recall of healthy leaves.

![How often each rule releases a new model, simulated](../results/release.png)

The limits were set with the results of the recipes in `results/release.json` in view, so the decisions among those recipes illustrate the rules. The guarantee is for models proposed from now on.

An SVM, an MLP and a random forest on the same network are such recipes, and three classifiers on the measured descriptors are others. Only the MLP also meets every floor, and none of them may replace the linear layer. To let one compete for the service, set `train.classifier` in `params.yaml` and propose the bundle that `dvc repro` writes.

## States

A model in the registry is served, earlier, withdrawn or rejected. Four events move it.

| Event | Allowed when | Result |
|---|---|---|
| First release | nothing is served and every floor holds | the model is served |
| Release | every check holds against the served model | the model is served and the one before it becomes earlier |
| Rejection | any check fails | nothing changes except the history |
| Rollback | there is an earlier model | the latest earlier model is served and the present one is withdrawn |

Anything else is refused and changes nothing: evidence with a missing or impossible number, evidence of another recipe, protocol, leaf or class, a file that does not match its checksum, a bundle whose name does not follow from its content, a stored copy that is sound but belongs to another model, a model that is already served, a withdrawn model, a registry that is locked, damaged or out of reach. The service does not read the registry while it runs, so it continues with the model it has.

## Invariants

At most one model is served. A served model has passed every check on record, and its stored files and the measurements that decided its release match their checksums when they are used. A withdrawn model is never served again. The history only grows, each line carries its own checksum and that of the line before it, and replaying it gives the present state. A checkpoint outside the registry, `.release-checkpoint`, holds the number of lines and the last checksum, so a history that lost its last lines is refused although the rest of the chain is sound. MLflow keeps a second copy of that checksum. After a history has been compared with another record, `status --accept-history` writes a new checkpoint. Somebody who can write to the registry, the checkpoint and MLflow can still forge the past, and against that only storage that never overwrites helps. An interrupted command leaves either the whole decision in the history or none of it, and the next command repairs the file `.env` that repeats the served model for the container build.
