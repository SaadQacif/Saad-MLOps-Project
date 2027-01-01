# External criteria for the use of a model in the field

The [rules of the registry](../promotion.md) compare two models on held-out leaves of PlantVillage. This is necessary and not sufficient for photographs from farms, because the accuracy on the source domain does not determine the accuracy on the target domain. This page defines the additional criteria for such a use. The limits were fixed in the [protocol](protocol.md) before any classifier was evaluated on the field collections, and its version 1.3 records a correction of their statistical treatment.

## Scopes

Every release has a scope. A model with the scope `laboratory` is released for photographs of single leaves on a uniform background. A model with the scope `field` is released for photographs from farms. Only a release with the scope `field` requires the external criteria, and the registry grants this scope in no other way.

```bash
python -m potato_leaf.release propose --scope field --photographs research/photographs
```

A new model has to satisfy the rules for the laboratory and the external criteria. A model that is already released for the laboratory can be proposed for the field without a second evaluation in the laboratory. While a model for the field is served, a release for the laboratory alone cannot replace it, and a rollback returns to the scope of the earlier release. The service receives its scope from the variable `POTATO_LEAF_SCOPE`. With the scope `field` it starts only if the release record in its image names the model, the checksum of its description and this scope, and it then applies the abstention threshold of the record.

## Evidence

The registry produces the evidence itself and accepts none from outside. It reads the stored bundle, verifies the checksum of every file, and lets this bundle answer the original photographs of the selection, calibration and test partitions through the code of the service. Each photograph is identified by its SHA-256 checksum, and a missing or different file ends the proposal. Classes, groups and partitions are read from the manifest and are not part of the evidence.

The evidence contains the identifier of the model and the checksum of its description, which lists the checksums of all files; the checksum of the manifest; the limits and the settings of the evaluation; a checksum of the evaluating code with the versions of the packages; the probabilities and the p-values of the novelty test in double precision; and the measured latency and memory with the processor. Its name is a SHA-256 checksum of this content without any rounding, so a change of a single bit gives a different name. The threshold for abstention is not stated as an input. It is computed from the selection and calibration partitions of the same evidence, which establishes its origin.

The history of the registry records the name of the evidence, the threshold, the manifest, the number of the proposal and the result of every criterion. Before a release for the field is recorded, and at every later command, the registry loads the stored evidence, compares its name with its content, and repeats the decision. A history that claims a release without evidence, with the evidence of another model, with an altered threshold, without the comparison with the served model, with a wrong number of proposals or with limits that are easier than the present ones is refused. The tests in `tests/test_field.py` attempt each of these.

These measures detect errors and partial manipulation. They do not protect against a party who can write to the registry and replaces the predictions consistently. Such a party can be detected only by a repetition of the evaluation, which requires the photographs and takes a few minutes.

## Criteria

A candidate has to satisfy every criterion. All values refer to photographs, and the photographs of one acquisition group are treated as dependent. An answer is a diagnosis that the service gives, which requires that the novelty test accepts the photograph and that the maximum probability reaches the threshold.

| Criterion | Quantity | Requirement |
|---|---|---|
| External generalization | accuracy on the target, compared with the served model | increase of more than 0 percentage points |
| Non-inferiority by class | recall of each class on the target, compared with the served model | loss of less than 5 percentage points |
| Calibration | Brier score on the target, scaled to the interval from 0 to 1, compared with the served model | increase of less than 0.02 |
| Selective risk | error rate of the answered photographs | at most 10% |
| Coverage | proportion of answered photographs | at least 50% |
| Latency | median time per photograph for the complete service on one processor thread | at most 200 ms |
| Memory | peak resident memory of the service | at most 1,000 MB |

The first three criteria require another served model. They do not apply if the served model itself is proposed for the field. The selective risk and the coverage are tested jointly, because each criterion alone can be satisfied by a model without practical value. A model that rejects all photographs has no errors, and a model that answers all photographs has complete coverage.

## Statistical tests

Let group $`g`$ contain $`N_g \le M`$ photographs with $`M = 5`$, let $`A_g`$ of them be answered and let $`E_g`$ answers be wrong. The hypothesis that the selective risk is at least $`r`$ states that $`\sum_g \mathbb E[E_g - r A_g] \ge 0`$. It is tested with the wealth

```math
W = \prod_g \Bigl( 1 + \frac{b}{1 - r} \cdot \frac{r A_g - E_g}{M} \Bigr) ,
```

averaged over the three values of $`b`$ that [statistics.md](../statistics.md) defines. Proposition 5 of the [theoretical framework](theory.md) gives the corresponding terms for the other criteria and proves that a large wealth is improbable if the criterion is violated. The proof requires independent groups. It requires neither groups of equal size nor identically distributed groups, so it applies to a partition with fixed numbers of groups from several days and classes.

The unit matters. If 1,000 groups with one photograph are classified correctly and 70 groups with five photographs are not, 6.5% of the groups and 25.9% of the photographs are wrong. A test of the group means would support a limit of 10%, and the test above does not.

Let $`\alpha = 0.05`$, and let the candidate be the $`k`$-th one that is evaluated on the same test partition. Each statistical criterion requires an e-value of $`k(k+1)/\alpha`$. A candidate that violates at least one of the criteria is then released with probability at most $`\alpha / (k(k+1))`$, and the sum over all candidates is at most $`\alpha`$. No correction for the number of criteria is necessary, because all of them must be satisfied. The candidates have to be chosen without reference to their results on the test partition.

## Power

The criteria bound the probability of an unjustified release. They do not bound the probability that a suitable candidate is rejected, and for the present test partition this probability is large. The partition contains 70 groups of each class. If a candidate agreed with the served model on every photograph of a class, the e-value for its recall would be 4.3, whereas 40 is required. No other valid test could decide this case much better. A candidate that fails on 5% of the groups and agrees on the others shows complete agreement on 70 groups with a probability of $`0.95^{70} = 2.8\%`$, which exceeds the level of 2.5% for the first proposal, so at least 72 groups are necessary for any test. Non-inferiority in the recall of a class can therefore be established with these data only if the recall improves. A rejection means that the evidence is insufficient, and it does not establish that the candidate is inferior.

## Limits of a release for the field

The test partition represents three days of acquisition for the two blights and the second half of January for the healthy leaves, by one team in one country. A release that is based on it does not extend to other regions, cultivars, devices or diseases. The second collection demonstrates that this restriction is not a formality. The criteria are applied in addition to a review of the labels by plant pathologists, for which the [adjudication procedure](labels.md) is prepared and which has not been performed.
