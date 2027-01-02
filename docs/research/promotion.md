# External criteria for the use of a model in the field

The [rules of the registry](../promotion.md) compare two models on held-out leaves of PlantVillage. This is necessary and not sufficient for photographs from farms, because the accuracy on the source domain does not determine the accuracy on the target domain. This page defines the additional criteria for such a use. The limits were fixed in the [protocol](protocol.md) before any classifier was evaluated on the field collections, except for the limit for the selective risk of each class, which version 1.6 added after the results were known. Versions 1.3, 1.5 and 1.6 record the changes of the statistical treatment.

## Scopes

Every release has a scope. A model with the scope `laboratory` is released for photographs of single leaves on a uniform background. A model with the scope `field` is released for photographs from farms. Only a release with the scope `field` requires the external criteria, and the registry grants this scope in no other way. It takes three steps, which are the draw of the photographs for the experts, the declaration of the candidates and the proposal. Each of them is [signed](../security.md) by an approver.

```bash
python -m potato_leaf.release sample --manifest new.csv --approver NAME --key KEY
python -m potato_leaf.release declare --manifest new.csv --review kit/review.json --bundle artifacts/bundle --approver NAME --key KEY
python -m potato_leaf.release propose --scope field --photographs new --approver NAME --key KEY
```

A new model has to satisfy the rules for the laboratory and the external criteria. A model that is already released for the laboratory can be proposed for the field without a second evaluation in the laboratory. While a model for the field is served, a release for the laboratory alone cannot replace it, and a rollback returns to the scope of the earlier release. The service receives its scope from the variable `POTATO_LEAF_SCOPE`. With the scope `field` it starts only if the release record in its image names the model, the checksum of its description and this scope, and it then applies the abstention threshold of the record.

## Declaration of the candidates

A statistical criterion bounds the probability of an unjustified release only for candidates that do not depend on the test partition. The registry enforces this condition. The command `declare` records the candidates by the checksums of their descriptions, their order, the manifest of the photographs, the limits of the criteria, the served model and the review of the labels. It has to precede the first evaluation, and it cannot be repeated for the same photographs. From then on the registry evaluates only these candidates, each of them once, and refuses any other. A candidate whose files changed, a change of the limits and a change of the served model end the evaluation, because the comparison would no longer be the declared one. The declaration ends with the first release, after which further candidates require new photographs. The registry numbers the candidates through all declarations it has ever recorded, because each of them is a further opportunity for an error.

The photographs of the test partition must not have been examined. The registry compares their checksums with every manifest that was used in development or declared before, and refuses the declaration if a single photograph occurs in both. The field collections of this study are such examined photographs. Their results are published in the [report](report.md), and every later candidate can depend on them. No model can therefore be released for the field on these collections, whatever its results are. A release requires photographs of new plants, from a sufficient number of days.

The comparison of checksums finds photographs that are identical. It does not recognize another photograph of the same plant or of the same day, for which the persons who assemble the manifest are responsible.

## Review of the labels

All criteria compare the answers with the published reference labels. A release on labels that do not describe the disease would be formally correct and without value. The declaration therefore requires a review by at least three experts, which the [adjudication procedure](labels.md) produces. The file contains every single answer and the name of the person who is responsible. The registry computes the agreement itself. For each class in each collection, the proportion of the photographs of the test partition whose published label is confirmed by the majority must exceed 80%. The limit is the exact lower confidence limit for a sample of 40 photographs that is drawn without replacement (Proposition 15 of the [theoretical framework](theory.md)). Good labels of one collection or one class therefore cannot compensate for others.

The registry draws the sample itself. The command `sample` stores the manifest and then creates a random seed, so neither the person who assembles the photographs nor the experts can choose easy ones. A manifest is sampled once. The samples of all manifests are numbered, and the sample with the number $`k`$ is tested at the level $`\alpha / (k (k + 1))`$, which is 2.5% for the first. If the labels are not confirmed, the registry records this, and the manifest cannot be used any more. The review is stored with the evidence and verified again at every later command.

No such review exists for the collections of this study. This is the second reason for which no model is released for the field.

## Evidence

The registry produces the evidence itself and accepts none from outside. It reads the stored bundle, verifies the checksum of every file, and lets this bundle answer the original photographs of the selection, calibration and test partitions through the code of the service. Each photograph is identified by its SHA-256 checksum, and a missing or different file ends the proposal. Classes, groups and partitions are read from the manifest and are not part of the evidence.

The evidence contains the identifier of the model and the checksum of its description, which lists the checksums of all files; the checksum of the manifest; the limits and the settings of the evaluation; a checksum of the evaluating code with the versions of the packages; the probabilities and the p-values of the novelty test in double precision; and the measured latency and memory with the processor. Its name is a SHA-256 checksum of this content without any rounding, so a change of a single bit gives a different name. The threshold for abstention is not stated as an input. It is computed from the selection and calibration partitions of the same evidence, which establishes its origin.

The history of the registry records the name of the evidence, the threshold, the manifest, the review, the position of the candidate in the declaration and the result of every criterion. Before a release for the field is recorded, and at every later command, the registry loads the stored evidence, compares its name with its content, and repeats the decision. A history that claims a release without evidence, with the evidence of another model, with an altered threshold, without the comparison with the served model, without a declaration, with another number, manifest or review than declared, without the signature of an approver, with decreasing times, or with limits that are easier than the present ones is refused. The tests in `tests/test_field.py` attempt each of these.

These measures detect errors and partial manipulation. A party who can write to the registry and does not hold the key of an approver cannot add, change or remove a decision about the field without detection. An approver can sign false evidence. This can be detected only by a repetition of the evaluation, which requires the photographs and takes a few minutes. The [security document](../security.md) lists the remaining risks.

## Criteria

A candidate has to satisfy every criterion. All values refer to photographs, and the photographs of one acquisition group are treated as dependent. An answer is a diagnosis that the service gives, which requires that the novelty test accepts the photograph and that the maximum probability reaches the threshold.

| Criterion | Quantity | Requirement |
|---|---|---|
| External generalization | accuracy on the target, compared with the served model | increase of more than 0 percentage points |
| Non-inferiority by class | recall of each class on the target, compared with the served model | loss of less than 5 percentage points |
| Calibration | Brier score on the target, scaled to the interval from 0 to 1, compared with the served model | increase of less than 0.02 |
| Selective risk | error rate of the answered photographs | at most 10% |
| Selective risk by class | error rate of the answered photographs of each class | at most 20% |
| Coverage | proportion of answered photographs | at least 50% |
| Latency | median time per photograph for the complete service on one processor thread | at most 200 ms |
| Memory | peak resident memory of the service | at most 1,000 MB |

The first three criteria require another served model. They do not apply if the served model itself is proposed for the field. The selective risk and the coverage are tested jointly, because each criterion alone can be satisfied by a model without practical value. A model that rejects all photographs has no errors, and a model that answers all photographs has complete coverage. The limit for each class is necessary because the proportions of the classes in a field are unknown. In this study, the threshold that was certified for DINOv2 at a risk of 20% for all classes together answers no healthy leaf correctly, as Section 8.5 of the [report](report.md) shows.

If the manifest contains several collections, every statistical criterion has to be satisfied on each of them separately. A manifest can name a larger unit than the acquisition group, such as the visit of a farm, in the column `unit`. The evidence is then computed from the sums over these units, as the [protocol for a prospective validation](prospective.md) requires.

## Statistical tests

Let group $`g`$ contain $`N_g \le M`$ photographs with $`M = 5`$, let $`A_g`$ of them be answered and let $`E_g`$ answers be wrong. The hypothesis that the selective risk is at least $`r`$ states that $`\sum_g \mathbb E[E_g - r A_g] \ge 0`$. It is tested with the wealth

```math
W = \prod_g \Bigl( 1 + \frac{b}{1 - r} \cdot \frac{r A_g - E_g}{M} \Bigr) ,
```

averaged over the three values of $`b`$ that [statistics.md](../statistics.md) defines. Proposition 5 of the [theoretical framework](theory.md) gives the corresponding terms for the other criteria and proves that a large wealth is improbable if the criterion is violated. The proof requires independent groups. It requires neither groups of equal size nor identically distributed groups, so it applies to a partition with fixed numbers of groups from several days and classes.

The unit matters. If 1,000 groups with one photograph are classified correctly and 70 groups with five photographs are not, 6.5% of the groups and 25.9% of the photographs are wrong. A test of the group means would support a limit of 10%, and the test above does not.

Let $`\alpha = 0.05`$, and let the candidate have the number $`k`$ among all candidates of all declarations. Each statistical criterion requires an e-value of $`k(k+1)/\alpha`$. A candidate that violates at least one of the criteria is then released with probability at most $`\alpha / (k(k+1))`$, and the sum over all candidates is at most $`\alpha`$. No correction for the number of criteria is necessary, because all of them must be satisfied. Theorem 4 of the theoretical framework states the guarantee for the complete life of a model and its assumptions.

The threshold for abstention is the lowest one that Proposition 8 of the theoretical framework certifies on the calibration partition for a selective risk of 10%. This certificate refers to the risk of photographs in repeated samples from the same strata and uses all photographs of each group. The criterion for the selective risk tests the threshold again on the test partition.

## Power

The criteria bound the probability of an unjustified release. They do not bound the probability that a suitable candidate is rejected, and for the present test partition this probability is large. The partition contains 70 groups of each class. If a candidate agreed with the served model on every photograph of a class, the e-value for its recall would be 4.3, whereas 40 is required. No other valid test could decide this case much better. A candidate that fails on 5% of the groups and agrees on the others shows complete agreement on 70 groups with a probability of $`0.95^{70} = 2.8\%`$, which exceeds the level of 2.5% for the first proposal, so at least 72 groups are necessary for any test. Non-inferiority in the recall of a class can therefore be established with these data only if the recall improves. A rejection means that the evidence is insufficient, and it does not establish that the candidate is inferior.

## Limits of a release for the field

The test partition represents three days of acquisition for the two blights and the second half of January for the healthy leaves, by one team in one country. A release that is based on it does not extend to other regions, cultivars, devices or diseases. The second collection demonstrates that this restriction is not a formality. The number of days is the decisive limitation. By Proposition 11 of the theoretical framework, a statement about a selective risk of 10% on other days requires at least 29 days without a single error, and the three days of this partition cannot support any limit below 63%. A release refers to the days that were sampled, and the report shows how much the results differ between them.
