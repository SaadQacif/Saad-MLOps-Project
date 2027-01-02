# Verification of the statistical programs

A theorem of the [theoretical framework](theory.md) concerns a formula, and a release is decided by a program. This document describes how the agreement of the two is tested, which faults the tests detect, and what such tests do not show. The experiments with photographs are not part of it. Their reproduction is described in Section 15 of the [report](report.md).

## 1. Statements, programs and tests

The following table connects every guarantee on which a release, a rejection or an alarm depends with the function that computes it and with the tests. The tests in the third column compare the function with a second computation or with known values. The tests in the fourth column examine the probability statement itself, either exactly for a finite case or by simulation of a design in which the assumptions hold, and by a design in which one of them is violated.

| Statement | Program | Comparison of the computation | Examination of the probability |
|---|---|---|---|
| Test for sums over groups, Proposition 5 | `bets.evidence_of_gain` | `test_evidence_agrees_with_exact_arithmetic_and_does_not_depend_on_order_or_scale` | `test_expected_evidence_is_at_most_one_when_the_hypothesis_holds` |
| Groups that show the same plant, Proposition 12 | `bets.evidence_of_gain` | `test_the_evidence_of_a_threshold_allows_for_groups_of_one_plant` | `test_the_root_of_the_evidence_is_valid_for_groups_that_show_the_same_plant` |
| Certificate from drawn photographs, Propositions 6 and 7 | `selective.certified_threshold` | `test_the_certified_threshold_agrees_with_a_second_program` | `test_certificates_hold_for_fixed_strata_with_different_error_rates` |
| Certificate from sums over groups, Proposition 8 | `selective.certified_by_sums` | `test_the_certified_threshold_agrees_with_a_second_program` | `test_the_certificate_from_sums_holds_for_fixed_strata_and_groups_of_any_size` |
| Conformal sets, Propositions 9 and 10 | `summarise.conformal` | `test_the_conformal_sets_agree_with_a_second_program` | `test_conformal_sets_cover_with_fixed_strata` |
| Number of days, Proposition 11 | `days.days_needed` | `test_the_number_of_days_that_a_statement_about_other_days_needs` | analytical |
| Shift of a certificate, Proposition 13 | no program, the bound is stated in the documents | `test_a_certificate_loses_at_most_the_size_of_a_shift_over_the_coverage` | the same test, for random finite distributions |
| Confirmation of the labels, Proposition 15 | `review.lower_share` | `test_the_limit_of_the_share_agrees_with_exact_counting` | `test_the_limit_for_the_labels_is_exact_for_every_finite_population` |
| Decision about a release for the field, Theorem 4 | `gate.decide` | `test_the_decision_agrees_with_a_second_program` | `test_a_model_at_the_limit_is_rarely_accepted` |
| Decision about a release for the laboratory | `release.decide` | `test_the_decision_for_the_laboratory_agrees_with_a_second_program` | `test_repeated_proposals_need_more_evidence_and_never_spend_more_than_alpha` |
| Numbers of candidates and samples, Theorem 5 | `release.Registry` | `test_candidates_and_samples_are_numbered_through_all_declarations` | analytical |
| Monitor, Theorem 5 and Proposition 14 | `bets.Watch` | `test_the_monitor_follows_its_formula_and_restarts` | `test_watch_keeps_its_distance_between_false_alarms` |
| Several replicas | `bets.Watch` | `test_a_batch_counts_as_one_step_with_the_mean_of_its_factors` | `test_false_alarms_of_all_replicas_together_respect_the_bound_of_the_system` |
| Novelty test, conditional p-value | `novelty.simultaneous_bounds` | `test_the_exact_probability_of_the_bounds` | `test_the_bound_holds_for_all_photographs_of_most_training_sets` |

Assumptions are examined as well. `test_repeated_images_of_one_plant_break_the_bound`, `test_a_pooled_sample_hides_the_bad_labels_of_one_collection` and `test_the_uncertainty_of_the_calibration_cannot_be_left_out` contain designs in which a statement fails because one of its assumptions does not hold. They show that the assumption is necessary for the implemented procedure and not only convenient for the proof.

## 2. Second implementation

The file `tests/test_boundaries.py` computes every decision a second time. This second program uses loops, integers and fractions of Python without NumPy and without code of the package. The evidence is compared with a product in exact rational arithmetic, whose logarithm is taken only at the end, and the relative difference must be below $`10^{-12}`$. The limit for the confirmed labels is compared with exact binomial coefficients. The decision about a release is compared for random designs with one and with two collections, with and without units of several groups, and for thresholds that are taken from the scores themselves, so that equality occurs. Where a well-known library offers the same quantity, such as the area under a curve, the covariance estimate of Ledoit and Wolf or the coefficient of Cohen, the tests compare with this library.

## 3. Properties

Several tests state a relation between two results that holds for every input, and the library Hypothesis searches for an input that violates it. The evidence does not change if the observations are permuted, if all observations and the largest loss are multiplied by the same number, or if an observation of zero is added, and it does not decrease if an observation increases. The decision does not change if the rows of the evidence are permuted. An answer that is moved to another photograph loses its value. A state machine performs random sequences of proposals, releases, withdrawals and manipulations on a registry and verifies after each step that the history either is valid or is refused.

## 4. Numerical behaviour

The products of Proposition 5 are computed as sums of logarithms. They cannot overflow, because the logarithm is limited to 700, and this limit only reduces the evidence. A product that is smaller than the smallest positive number becomes zero, which is its correct interpretation as evidence. Observations below the largest permitted loss are refused, with a tolerance of $`10^{-12}`$ of this loss for the rounding of a difference of probabilities.

A decision compares a computed number with a limit, so the cases of equality need a rule. The evidence satisfies a criterion if it equals the requirement. The limit of Proposition 15 treats a probability that equals the error level up to a relative difference of $`10^{-9}`$ as above it, which can only make the statement weaker. All photographs with equal scores are answered or rejected together. Each rule is tested at the limit itself and at the next representable number.

The features of a network can differ between processors in their last digits. The classifiers are therefore computed at the minimum of their objective, and constant features are not transformed, as Section 15 of the report describes. The results of a repeated execution are compared with the limits that the same section states, and the last comparison used only a small part of them.

## 5. Inserted faults

A suite of tests can execute every line and still accept a wrong result. Its sensitivity is measured by inserting faults into the program, one at a time. Examples are a strict inequality in the place of a weak one, another constant, an exchanged operator or a missing argument. The program `tests/mutants.py` inserts every fault that the tool mutmut 3.10.0 generates into the five modules that decide about a release or an alarm, and runs the tests on each of them. Changes of the wording of a message are not inserted. The command is

```bash
uv run --with mutmut==3.10.0 python tests/mutants.py /tmp/mutants
```

| Module | Inserted faults | Detected | Not detected |
| --- | --- | --- | --- |
| `bets.py` | 130 | 125 | 5 |
| `signature.py` | 39 | 35 | 4 |
| `shift/gate.py` | 458 | 432 | 26 |
| `shift/review.py` | 169 | 158 | 11 |
| `shift/selective.py` | 354 | 343 | 11 |
| all | 1,150 | 1,093 | 57 |

The 57 faults that no test detected are stored in `results/mutation.json` with the changed lines. They were read individually and belong to four classes.

The first class consists of faults that remove the text of an error message but still raise the error. The program refuses the input in the same way, and only the explanation is lost.

The second class consists of arguments that state a default value explicitly or convert a type that the input already has. Examples are the encoding of a file on a system whose standard encoding is UTF-8 and the verification that two lists have the same length, which holds by construction.

The third class consists of faults that do not change any result. The limit for the confirmed labels is a minimum over the possible numbers of correct labels, and a search that also includes impossible numbers finds the same minimum. A rejected photograph receives a score of -1, and every other negative number has the same effect, because confidences are positive. An initial value for the maximum of an empty list is not used, because the registry refuses a manifest without photographs earlier. Another seed for the random draw of one photograph of each group selects other photographs with the same distribution, and the registry uses no such draw.

The fourth class consists of comparisons at a single point, such as a weak inequality in the place of a strict one for a tolerance of $`10^{-6}`$. They differ only if a computed number equals the tolerance exactly.

By this reading, no undetected fault changes a decision for an input that the registry accepts. This is a judgement about 57 changed lines and not a proof.

## 6. What these tests do not show

Tests with finitely many inputs do not prove that a program computes its formula for all inputs. The faults were generated by fixed rules, so an error in the understanding of a formula is not among them. The proofs, the second implementation and the exact examination of finite cases address this kind of error, and they have the same author as the program. The proofs have not been verified by a proof assistant or by an independent reader. No test of this document examines whether the assumptions hold for real photographs, which is the subject of Section 13 of the [theoretical framework](theory.md) and of the [protocol for a prospective validation](prospective.md).
