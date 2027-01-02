# Final audit of the project

This document records the audit that preceded version 2.1.0. Every statement and number of the documents was compared with the code, the stored results and the executions that produced them. The audit covers the mathematical statements, the data, the programs, the deployment and the documents. It was performed by the author with the tools of the repository. It is not an external review, and Section 6 lists what only other persons can contribute.

## 1. Terms

A finding is critical if a stated guarantee does not hold, or if a single client can disable the service. It is major if a conclusion would be read differently, or if a control can be bypassed. It is minor in all other cases.

A finding with the status "corrected" has been changed in the code or in the documents, and a test fails if the change is reverted. A finding with the status "verified" required no change. A finding with the status "unresolved" remains and is stated in the documents that it concerns. A finding with the status "externally dependent" requires a person, data or a service outside the project.

## 2. Statistical statements

| Finding | Severity | Correction | Mathematical or empirical justification | Verification artifact | Status |
|---|---|---|---|---|---|
| The confirmation of the reference labels was one statement about all classes and collections together, so correct labels of one collection could compensate for wrong labels of another | critical | limit for each class in each collection, exact for a draw without replacement | Proposition 15; the pooled procedure accepts a collection with too many wrong labels in the simulated counterexample | `test_a_pooled_sample_hides_the_bad_labels_of_one_collection`, `test_the_limit_for_the_labels_is_exact_for_every_finite_population` | corrected |
| The photographs for the experts were chosen by the person who submits the model | major | random draw by the registry after the manifest is stored, one review for each draw | the limit of Proposition 15 presupposes a uniform draw | `test_the_registry_draws_the_photographs_after_the_manifest_is_fixed` | corrected |
| The error level was divided among the candidates of one declaration, so further declarations increased the total error probability | critical | candidates and samples are numbered through all declarations | Theorem 5, with the sum of $`\alpha / (i (i + 1))`$ over all $`i`$ | `test_candidates_and_samples_are_numbered_through_all_declarations` | corrected |
| The guarantee for the life of a model was conditional on a release and did not limit the error of an operation without an end | major | bound for a fixed number of images after each release; proof that no bound exists for an unlimited number | Theorem 5 and Proposition 17 | `test_an_unlimited_operation_ends_with_a_false_alarm` | corrected |
| The limit for the selective risk referred to all classes together | major | additional limit of 20% for each class | the threshold of DINOv2 that is certified at 20% answers every healthy leaf of the test partition incorrectly (Section 8.5 of the [report](report.md)) | `test_a_class_with_few_answers_cannot_hide_its_errors`, table in the report | corrected |
| The criteria were evaluated on all collections of a manifest together | major | every criterion has to be satisfied on each collection | the average over two collections can satisfy a limit that one of them violates | `test_good_results_on_one_collection_cannot_make_up_for_bad_ones_on_another` | corrected |
| The statements require independent groups, and two groups can show one plant | major | evidence for groups with up to $`L`$ dependent members; verified units of the manifest replace inferred groups; certificates repeated for longer pauses | Proposition 12; with groups that are separated by 30 seconds no threshold at 20% remains certified | `test_the_root_of_the_evidence_is_valid_for_groups_that_show_the_same_plant`, `research/results/pauses.json` | corrected for new data, unresolved for the existing collections |
| The effect of a change of the distribution after the calibration was described in words only | minor | bound for the loss of a certificate | Proposition 13 | `test_a_certificate_loses_at_most_the_size_of_a_shift_over_the_coverage` | corrected |
| Photographs that arrive together counted as independent observations of the monitor | major | one step for each batch, with the mean of its factors | Proposition 14; the bound is violated in the simulated counterexample | `test_photographs_that_arrive_together_count_as_one_observation`, `test_repeated_images_of_one_plant_break_the_bound` | corrected |
| The limit for the confirmed labels depended on the rounding of the processor if a probability equals the error level | minor | equality up to $`10^{-9}`$ counts against the labels | the tolerance only lowers the limit | `test_the_limit_of_the_share_agrees_with_exact_counting` | corrected |
| The program for the conformal sets was tested through a second version of its formula and not directly | minor | direct comparison with a second program, and simulation with the program itself | Proposition 10 | `test_the_conformal_sets_agree_with_a_second_program` | corrected |
| Theorems 1 to 3 and Propositions 1 to 10 | | none | the assumptions, the constants and the proofs were derived again | [theoretical framework](theory.md), [tests](verification.md) | verified |

## 3. Data

| Finding | Severity | Correction | Mathematical or empirical justification | Verification artifact | Status |
|---|---|---|---|---|---|
| The distance between groups of different partitions was unknown | major | distance in time and similarity of the photographs measured on the original files | 21.9% of the test groups have a group of the same class within 30 seconds in the selection or calibration partition; no pair of photographs across partitions reaches a correlation of 0.85 | `research/results/neighbours.json`, Section 11 of the [data audit](audit.md) | unresolved for the existing collections, excluded by the [prospective protocol](prospective.md) |
| The documents did not distinguish published identifiers of plants from inferred groups | major | statement for every collection | only PlantVillage contains an identifier of the leaf | Section 12 of the data audit | corrected |
| The effect of the sampling and of equal class proportions on the estimated quantities was not stated | major | table of all sampling steps with their effect | the selective risk is an average of the risks of the classes with the proportions of the sample | Section 13 of the data audit, `test_the_risk_for_other_class_proportions_is_an_average_of_the_risks_of_the_classes` | corrected |
| The chain from a claim to its data was distributed over several files | minor | one record for every principal claim with value, file, checksum, command, inputs and executions | | `research/provenance.json`, `test_claims.py` | corrected |
| Exact copies, contents with several labels and near-duplicates | | none | all files of the collections were compared | Sections 3 to 5 of the data audit | verified |
| The results of the field study are exploratory for new models, because its photographs were examined | | the registry refuses them for a release | Assumption 3 | `test_photographs_that_were_examined_cannot_support_a_release` | verified |

## 4. Programs and deployment

| Finding | Severity | Correction | Mathematical or empirical justification | Verification artifact | Status |
|---|---|---|---|---|---|
| The administrative port answered predictions, without the token and outside of the network policy of the public port | critical | separate application with the health check and the metrics only | | `test_the_administrative_port_has_two_addresses_and_no_other`, `check_kubernetes.py` | corrected |
| Clients that stopped during an upload held their places for ever | critical | time limit for a complete request | with a limit of 10 seconds, another client was answered after 12.1 seconds | `test_clients_that_stop_sending_cannot_hold_the_service`, [performance](../performance.md) | corrected |
| Above the capacity, the time of an answer increased without a limit | major | at most one second in the queue, then status 503 | at twice the capacity, 99% of the answers arrive within 1,032 ms, and the other requests are refused | `test_no_request_waits_long_under_more_load_than_the_service_can_take` | corrected |
| The end of a connection was awaited in the thread that accepts connections, so one client delayed all others | major | the thread of the request ends the connection | | `test_clients_that_keep_their_connection_open_after_the_answer_delay_nobody` | corrected |
| The history of the registry was protected against errors and not against a person who computes all checksums again | major | signature of an approver for every decision about the field | a checksum has no secret, a signature has | `test_a_line_about_the_field_without_a_valid_signature_is_refused` | corrected |
| A decision could be dated before the previous one, which permitted the use of an expired key | minor | times have to increase and may not lie in the future | | `test_decisions_are_dated_in_their_order_and_not_in_the_future` | corrected |
| The sensitivity of the statistical tests was unknown | major | insertion of faults into five modules, and further tests | 1,093 of 1,150 inserted faults are detected, and no other one changes a decision | `results/mutation.json`, [verification](verification.md) | corrected |
| The evidence of the monitor is lost if its process restarts | minor | the combined log of both processes gives the alarm at the original time | the alarm follows after 9 photographs with the combined log, and after 17 without it | [performance](../performance.md), [operations](../operations.md) | verified and documented |
| In one of two trials in the cluster, one request waited for 1.1 seconds while Prometheus and MLflow were stopped | minor | none | the delay is consistent with a repeated TCP packet; it did not recur, and the cause was not determined | Section 7 of the [performance document](../performance.md) | unresolved |
| The locked packages contain one published vulnerability, CVE-2026-137940 in Pillow | minor | excluded from the check, because the affected function `ImageMath` is not used | no corrected version exists on 2 January 2027 | job `packages` of the workflow Test | externally dependent |
| Files and images of a release carry an attestation that the workflow signs | | none | the attestation is created by the first public release | `release.yml`, Section 4 of the [security document](../security.md) | externally dependent |

## 5. Documents and reproduction

| Finding | Severity | Correction | Mathematical or empirical justification | Verification artifact | Status |
|---|---|---|---|---|---|
| The table of the machines in the report was written by hand and described an earlier execution | minor | the program writes the table from the stored results | | `test_the_report_quotes_the_tables` | corrected |
| The performance figures of the service had been measured with concurrent clients that wait for their answer, which hides the delay of an overload | major | arrivals that do not depend on the answers, with hardware, method and workload | a client that waits reduces the load when the service becomes slow | `tests/benchmark.py`, `results/benchmark.json`, `test_measurements_of_the_service` | corrected |
| Wording that praises the project or calls an empirical result proved | minor | neutral wording; a statement is called proved only if the framework contains its proof | | complete reading of all documents | corrected |
| Numbers of the article | | every number that results from data is inserted by a program | | `test_claims.py` | verified |
| References of the article | | each entry was compared with a public record of the publication | | `paper/references.bib` | verified |
| Repetition of the study from the published photographs and the declared weights | | none | no photograph is assigned to another class, and no result differs from the previous version by more than the last digits | `research/comparison_with_version_1.5.json`, Section 15 of the report | verified |
| The command that rebuilds the manifest of the field photographs accepted unknown options, so a misspelled `--verify` would have replaced the manifest | minor | unknown options are refused | | `test_manifest.py` | corrected |
| One result file of the study was not declared as an output of its step | minor | declared in `research/dvc.yaml` | | `test_every_result_of_the_study_has_a_stage` | corrected |

## 6. Requirements that depend on others

The following requirements of an external validation cannot be satisfied within the project. The third column states which claims remain unsupported until then.

| Requirement | What is prepared | What remains unsupported |
|---|---|---|
| Classification of the reference labels by plant pathologists | random sample, answer forms, criteria and program of the [review](labels.md) | every statement about the true disease; the results refer to the published labels |
| New photographs from farms that were not examined, with identified plants and many days | [protocol](prospective.md) with sample sizes, endpoints, checks of the manifest and the decision of the registry | accuracy and selective risk on another farm, day, region or season; a release for the field |
| Repetition of the study by another group | locked packages, checksums, one workflow for the complete study, comparison of every number | independence of the results from the author and from the machines of one provider |
| Examination of the proofs by another person | complete proofs, exact tests of finite cases | independent confirmation of the derived propositions |
| Examination of the security by a specialist | [security document](../security.md) with threats, mechanisms and remaining risks | resistance to attacks that the author did not consider |
| Permanent archive with a DOI | metadata in `CITATION.cff` and `.zenodo.json` | a citable version that does not depend on GitHub |
| Public release with signed files and images | workflow Release, which the owner of the repository starts | the public verification of an attestation |

## 7. Conclusion

All critical and major findings that the project can correct are corrected. Two findings remain unresolved. The independence of the acquisition groups in the existing collections cannot be established afterwards, because the partitions are fixed and the publishers recorded no identifier of the plants. Every certificate of the study is conditional on it, and the documents state this beside the results. The cause of a single delay of one second in one of two cluster trials is unknown.

The requirements of Section 6 need other persons. Until they are satisfied, the results support statements about the agreement with the published labels of two collections, and about the error probabilities of the release procedure under its stated assumptions. They do not support the use of the classifier in the field, and the registry contains no release for it.
