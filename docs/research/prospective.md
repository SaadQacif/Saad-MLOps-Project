# Protocol for a prospective validation on farms

The field collections of this study were examined during development and cannot confirm anything about a new release. This protocol defines the collection, the endpoints and the analysis of a validation with photographs that do not exist yet. It fixes every decision that could otherwise depend on the results. No photograph has been taken under this protocol, and no result of it exists. The registry applies the rules of Section 5 by program, and the command `python -m potato_leaf.shift.prospective` computes the sample sizes and checks the data before the evaluation.

## 1. Question and population

The question is whether a fixed model, together with its novelty test and its threshold for abstention, gives diagnoses with a limited error rate on farms that took no part in its development. The population consists of visits to potato farms during one growing season in a region that is named before the first visit. One visit is one farm on one day. A statement of the validation refers to visits that are drawn like those of the sample. It does not extend to another season, another region or another device, and a validation in several regions needs the sample size of Section 4 in each of them, because the registry applies every criterion to each collection separately.

## 2. Collection

The farms are drawn at random from a list that exists before the season, and every farm is visited once. Repeated visits to one farm would be dependent observations of the same field. The dates are distributed over the whole season by a random draw, so that the stage of the plants and the weather do not follow the order of the farms. At least three models of telephone are used, and a draw assigns one of them to each visit. The class, the day and the device are then not confounded by design, whereas they are confounded in both existing collections.

On every visit, a walk along a fixed line through the field selects the plants. The condition of every thirtieth plant on this line is recorded without a photograph, which gives an estimate of the proportions of the classes in the field. Up to ten plants of each class are then photographed, each on one leaf and in one photograph. A photograph is taken as a user of the application would take it, without a cut of the leaf and without a prepared background. Leaves with another disease, a deficiency or damage by insects are photographed as they occur and form a separate set for the novelty test, because the model has no class for them.

The table of the photographs has one row for each file, with its SHA-256 checksum and the names of the collection, the visit, the plant, the class, the partition, the day and the device. The plant receives a label in the field, so its identity is recorded and not inferred from the time of the photograph. The position is stored in a separate file that is not published, and it is removed from the photographs before the checksum is computed.

## 3. Partitions and reference labels

A random draw assigns whole visits to the selection, calibration and test partitions before any photograph is evaluated. The selection partition supplies the candidate thresholds. The calibration partition certifies one of them. The test partition is evaluated once. All photographs of the existing collections can be used for training and development, and none of them can enter these partitions.

Three plant pathologists who do not know the output of any model classify every photograph of the three partitions, and the majority defines the reference label. A photograph without a majority is excluded before the declaration, and the number of such photographs is reported. A second panel of three experts, who have no contact with the first, answers the random sample of 40 photographs of each class that the registry draws after the manifest has been fixed. This [review](labels.md) limits the error of the reference labels. A laboratory test of one leaf from every visit with a suspected blight is desirable, and its result is reported beside the labels of the panel.

## 4. Sample size

The analysis adds the gains of all photographs of a visit, so the number of visits determines the power. Even without a single error, 36 visits are necessary for a limit of 10% at the level of 2.5% of the first candidate, by Proposition 11 of the [theoretical framework](theory.md). The following numbers come from 4,000 simulated validations for each row, with 30 plants on each visit. The risk of a visit has a beta distribution with the stated mean and standard deviation. These parameters are assumptions, and the existing collections cannot supply them because the photographs of diseased leaves in their test partition come from three days.

| Assumed risk of the answers | Standard deviation between visits | Coverage | Visits in the calibration partition | Visits in the test partition |
|---|---|---|---|---|
| 2% | 3% | 80% | 120 | 80 |
| 4% | 5% | 70% | 150 | 150 |
| 6% | 6% | 70% | 250 | 200 |

Each number is the smallest in the sequence 20, 30, 40, 50, 60, 80, 100, 120, 150, 200, 250, 300 with a power of at least 80% for every primary endpoint. The calibration partition is computed for the strictest candidate threshold, which answers half of the photographs. The planned size is the second row with 20 further visits for the selection, which gives 320 visits and at most 9,600 photographs. With an assumed risk of 8% and the standard deviation of the last row, 300 visits in the test partition give a power of 23%. The protocol does not permit an increase of the sample after the evaluation.

## 5. Endpoints and decision

| Primary endpoint | Requirement |
|---|---|
| Selective risk | at most 10% of the answers are wrong |
| Selective risk of each class | at most 20% of the answers for plants of this class are wrong |
| Coverage | at least 50% of the photographs receive an answer |

The proportions of the classes in the sample follow from the design and not from the field. The second endpoint limits the consequence: whatever the proportions of the classes in a field are, the selective risk there is an average of the risks of the classes with weights that add up to one, so it does not exceed the largest of them. If another model is served, its recall of each class and its Brier score are compared with the candidate as the [external criteria](promotion.md) require.

Every requirement is tested with the e-value for sums over visits at the level $`\alpha / (k (k + 1))`$ for the candidate with position $`k`$, where $`\alpha = 0.05`$. All requirements have to be satisfied, so no correction for their number is necessary. The candidates, their order, the manifest, the limits and the reviewed labels are declared to the registry before the evaluation. Each candidate is evaluated once. A candidate that fails is not evaluated again on these visits, and the history of the registry keeps the result.

The secondary endpoints are descriptive. They are the accuracy and the coverage for each farm, device and month, the risk with the proportions of the classes that the walks have recorded, the calibration error, the share of the photographs with other damage that the novelty test rejects, and the agreement within both panels.

## 6. Procedure

```bash
python -m potato_leaf.shift.prospective size                                # Section 4
python -m potato_leaf.shift.prospective check new.csv new --examined research/photographs data/raw/field
python -m potato_leaf.release sample --manifest new.csv --approver NAME --key KEY
python -m potato_leaf.release declare --manifest new.csv --review kit/review.json --bundle BUNDLE --approver NAME --key KEY
python -m potato_leaf.release propose --scope field --photographs new --approver NAME --key KEY
```

The second command verifies the checksum of every file, the structure of the table, the number of visits, the date in the file against the date in the table, and that no photograph shows the same as a photograph of another plant or of an examined collection, by the perceptual comparison that the [data audit](audit.md) describes. It uses no model. Every later command requires the signature of an approved person, as the [security document](../security.md) describes.

## 7. Reporting

The result is reported whatever it is, with the number of farms that were drawn, visited and excluded, and with the reasons for every exclusion. A validation in which a primary endpoint is not satisfied establishes that the evidence is insufficient for a release. It does not establish that the risk exceeds the limit, and the report states the estimated risk with its interval over visits. A change of this protocol after the first visit requires a new version with a date, and a change after the declaration ends the validation.
