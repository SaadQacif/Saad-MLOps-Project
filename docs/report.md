# Technical report

This report describes what was measured, how, and what follows from it. Every number is in `results/`, the pipeline that produces them runs with one command, and a test compares this page with the files. The last section separates what has been measured from what has not.

## Question

A classifier for diseased leaves is easy to train to a high accuracy on PlantVillage, and the number says little about its use. This project asks what has to surround such a model so that its users can rely on it: an evaluation that finds its shortcuts, a rule for replacing it that cannot be fooled by a gain on average, and a service that notices when it is used on photographs it does not know.

## Data and design

The unit of observation is the leaf. The 2,152 photographs show 538 leaves, and all splits, intervals and tests treat a leaf as one observation. Results come from five repetitions of five-fold cross-validation. Each model is tested on the original photographs of held-out leaves and on four changes of them: a new background, a quarter turn, 40% less light, and blur. The settings in `params.yaml` are the same in every fold and were not searched for the best score. They were chosen by people who had seen these photographs, so the figures for PlantVillage may be slightly favourable. The [data sheet](data_sheet.md) describes the photographs, the [first notebook](../notebooks/01_data.ipynb) the measurements behind the design.

## Two models

The first model works on descriptors that are measured and can be named. The leaf is separated from the sheet by colour, lesions are defined relative to the green of the same leaf, and 36 numbers describe colour, lesions, texture and outline ([features.md](features.md)). A support vector machine classifies them. The second model is a network trained on ImageNet, used without change, with a logistic regression on top.

| Photographs of held-out leaves | Network, served (%) | Network, originals only (%) | Measured descriptors (%) |
|---|---|---|---|
| Original | 98.3 (97.6 to 98.9) | 98.7 (98.1 to 99.3) | 98.5 (97.8 to 99.1) |
| Turned by 90 degrees | 98.5 (97.8 to 99.1) | 98.7 (98.1 to 99.3) | 98.5 (97.8 to 99.1) |
| 40% less light | 97.3 (96.3 to 98.1) | 96.2 (95.0 to 97.3) | 94.6 (93.2 to 96.0) |
| Blurred | 97.0 (96.1 to 97.8) | 88.4 (86.7 to 90.2) | 97.0 (96.0 to 97.9) |
| New background | 96.7 (95.8 to 97.6) | 86.3 (84.6 to 88.0) | 78.3 (76.6 to 80.0) |

Three findings matter more than the first row. A network trained on original photographs loses 12.4 points when the sheet behind the leaf changes, so part of its accuracy came from the sheet. Training on changed versions removes nearly all of this loss and costs 0.4 points on originals. And 36 descriptors that can be explained to a farmer are level with the network on the laboratory photographs, which shows how easy these photographs are.

The way of splitting matters as well. The served recipe scores 99.0% when photographs of a leaf fall on both sides, 98.3% on held-out leaves and 97.3% on held-out stretches of the shooting sequence. The last figure is the most honest one for a new day of photography, and still for the same camera and the same place.

On 222 photographs from the web the network is right for 56.3% (49.6 to 62.6). Among leaves of the two blights a coin would reach 50%.

## Releasing

A new model has to show that it loses little on every class and every image condition, and that it gains on average ([promotion.md](promotion.md)). Each check is a test by betting that holds for any number of leaves ([statistics.md](statistics.md)). In 2,000 simulated comparisons, a model that lost exactly the forbidden 12 points of the recall of healthy leaves was released in 0.8% of the cases, against 99.7% for the rule that looks at the mean accuracy only. The caution has a price: a harmless model is released reliably only when it gains about 1.4 points, since smaller gains cannot be told from chance on 538 leaves.

Applied to five real recipes, the rules accept the served one and the same with a stronger penalty as a first release, and refuse the network trained on originals, the one without camera changes, and the measured descriptors.

## Watching

Each photograph gets a p-value that says how familiar it is. It is below 0.01 for 0.8% of photographs of new leaves and for 99.6% of those from the web. The monitor follows these values one by one. In streams of unchanged photographs it raised 0.2 false alarms per 10,000 on average and 1.95 in the worst of 25 folds. It noticed a stream from the web after a median of 4 photographs, new backgrounds after 6, blur after 7, and a stream with a quarter of web photographs after 16. Less light is noticed slowly, after a median of 314, and it also does little harm to the accuracy. Once labels arrive, a second test compares the accuracy with the promised 95%.

## Serving

With two processor cores the service answers a photograph of 256 pixels in 12 ms and about 161 of them per second, or 31 photographs of 12 megapixels per second. With 200 clients at once it stays below 450 MB of memory, and its health check answers within 30 ms. The library for matrix products is limited to one thread per request, because one thread per core cuts the throughput to a third. In a Kubernetes cluster under constant requests, a new version, a damaged model and a rollback lost no request. The damaged model never served one, because its checksum did not match. Killing a pod without warning lost 0 of 387 requests, and up to 3 of 300 in other runs, since requests in flight go down with the pod. Prometheus stayed quiet until photographs from the web arrived and raised the alert 13 seconds after them. MLflow kept its records when its pod was replaced. The cluster enforced the network policies: the pods of the service could not open connections, and Prometheus still reached their metrics. The cluster test ran on a machine of GitHub, the load test on another.

## What has not been measured

The accuracy in a potato field is unknown. The photographs from the web show that it would be much lower than on PlantVillage, and their doubtful labels do not allow a precise figure. The release rules have been tested with real training recipes and in simulation, and never with a stream of real new models. The monitor has been tested on streams drawn from held-out photographs, and never on real users. The load test ran on one machine with the client beside the service, and the cluster test on a cluster of one node, so nothing is known about networks or about the loss of a node. No person outside the project has reviewed the service's security.

## Next step

The model needs photographs from fields, taken by phones, with several leaves and real backgrounds, and enough healthy plants to test a loss of a few points. With them, the same pipeline would give a model worth releasing beyond a demonstration.
