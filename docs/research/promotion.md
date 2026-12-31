# External criteria for promotion

The [rules of the registry](../promotion.md) compare two models on held-out leaves of PlantVillage. This is necessary and not sufficient, because the accuracy on the source domain does not determine the accuracy on the target domain. This page defines additional criteria for a model that is intended for photographs from the field. They are implemented in `src/potato_leaf/shift/gate.py`. The criteria and their limits were fixed in the [protocol](protocol.md) before any classifier was evaluated on the field collections.

## Evidence

The evidence consists of the class probabilities of the candidate and of the served model for every photograph of the test partition, the threshold for abstention of each model, the latency and the memory. It contains neither classes nor groups. Both are read from the manifest of the collection, and the evidence must cover exactly the photographs of its test partition, identified by their SHA-256 checksums. The evidence also states the identifier of the model and the checksum of the manifest. An evaluation that omits difficult photographs, exchanges labels or belongs to another model is therefore refused.

The abstention threshold is determined on the calibration partition. A threshold that was selected on the test partition invalidates the criteria for selective classification.

## Criteria

A candidate has to satisfy every criterion. In the first five rows, the hypothesis that the criterion is violated is tested with an e-value on the means of independent groups of photographs, as derived in [statistics.md](../statistics.md).

| Criterion | Quantity | Requirement |
|---|---|---|
| External generalization | accuracy on the target | increase of more than 0 percentage points |
| Non-inferiority by class | recall of each class on the target | loss of less than 5 percentage points |
| Calibration | Brier score on the target, scaled to the interval from 0 to 1 | increase of less than 0.02 |
| Selective risk | error rate of the answered photographs | at most 10% |
| Coverage | proportion of answered photographs | at least 50% |
| Latency | median time per image on one processor thread | at most 200 ms |
| Memory | peak resident memory of the inference process | at most 1,000 MB |

The selective risk and the coverage are tested jointly, because each criterion alone can be satisfied by a model without practical value. A model that rejects all photographs has no errors, and a model that answers all photographs has complete coverage.

## Error probability

Let $`\alpha = 0.05`$, and let the candidate be the $`k`$-th one that is evaluated on the same test partition. Each statistical criterion requires an e-value of $`k(k+1)/\alpha`$. If the groups are independent draws from the population of interest, a candidate that violates at least one of the criteria is promoted with probability at most $`\alpha / (k(k+1))`$, and the sum over all candidates is at most $`\alpha`$. No correction for the number of criteria is necessary, because all of them must be satisfied. The candidates have to be chosen without reference to their results on the test partition.

The criteria bound the probability of an unjustified promotion. They do not bound the probability that a better candidate is rejected, which can be large if the test partition contains few groups. A rejection therefore means that the evidence is insufficient, and it does not establish that the candidate is inferior.

## Scope

The test partition represents three days of acquisition by one team in one country. A decision based on it does not extend to other regions, cultivars, devices or diseases. The criteria are applied in addition to a review of the labels by a plant pathologist, which this project does not contain.
