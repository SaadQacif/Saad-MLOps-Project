# How a model is released, rejected and withdrawn

`python -m potato_leaf.release` is the only way in which the served model changes. It compares a new model with the served one, writes the decision to a history that cannot be edited unnoticed, and names the served model for the container build. This page states the rules. `tests/test_release.py` checks them, with random sequences of releases, rejections, rollbacks and disk errors.

## Evidence

Each training recipe is measured on leaves that were held out of training, in five repetitions of five-fold cross-validation and under five image conditions: the original photograph, a new background, a quarter turn, 40% less light, and blur. The evidence file holds one number per leaf and condition, the share of right answers. It names the recipe and the protocol by checksums of the settings, the photographs' manifest and the code that changes the images. A bundle is accepted only with the evidence of its own recipe, and two models are compared only under the same protocol.

The evidence describes the recipe. The bundle is that recipe fitted once more on all leaves, so no leaf is left on which the bundle itself could be measured.

## Rules

A model has to pass every check. The limits are in `params.yaml` and the test is described in [statistics.md](statistics.md).

| Check | Quantity | Needed |
|---|---|---|
| Floor | Accuracy in each of the five conditions | above 92% to 95%, by condition |
| Floor | Recall of each class, averaged over the conditions | above 92% for the blights, 80% for healthy leaves |
| Loss | Accuracy in each condition, against the served model | less than 2 points lost |
| Loss | Recall of each class, against the served model | less than 3 points for the blights, 12 for healthy leaves |
| Gain | Mean accuracy over the conditions, against the served model | more than 0 points gained |

The first release has no served model to compare with and needs the floors only. A gain in one quantity never makes up for a loss in another. The mean accuracy was fixed as the quantity to improve before any comparison was made. A model that is as good as the served one is rejected, because a change without a gain only adds risk.

A model that breaks a rule is released with probability at most 5%. In the simulation below, a new model repairs most errors on diseased leaves and loses healthy ones. The common rule of releasing whatever is more accurate on average lets it through nine times in ten when it loses 20 points of the recall of healthy leaves.

![How often each rule releases a new model, simulated](../results/release.png)

The limits were set with the results of the recipes in `results/release.json` in view, so the decisions among those recipes illustrate the rules. The guarantee is for models proposed from now on.

## States

A model in the registry is served, earlier, withdrawn or rejected. Four events move it.

| Event | Allowed when | Result |
|---|---|---|
| First release | nothing is served and every floor holds | the model is served |
| Release | every check holds against the served model | the model is served and the one before it becomes earlier |
| Rejection | any check fails | nothing changes except the history |
| Rollback | there is an earlier model | the latest earlier model is served and the present one is withdrawn |

Anything else is refused and changes nothing: evidence with a missing or impossible number, evidence of another recipe or protocol, a file that does not match its checksum, a model that is already served, a withdrawn model, a registry that is locked, damaged or out of reach. The service does not read the registry while it runs, so it continues with the model it has.

## Invariants

At most one model is served. A served model has passed every check on record, and its stored files and the measurements that decided its release match their checksums when they are used. A withdrawn model is never served again. The history only grows, each line carries its own checksum and that of the line before it, and replaying it gives the present state. An interrupted command leaves either the whole decision in the history or none of it, and the next command repairs the file `.env` that repeats the served model for the container build.
