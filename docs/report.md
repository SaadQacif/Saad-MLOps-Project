# Technical report

This report describes what was measured, how, and what follows from it. Every number is in `results/`, the pipeline that produces them runs with one command, and a test compares this page with the files. The last section separates what has been measured from what has not.

## Question

A classifier for diseased leaves is easy to train to a high accuracy on PlantVillage, and the number says little about its use. This project asks what has to surround such a model so that its users can rely on it: an evaluation that finds its shortcuts, a rule for replacing it that cannot be fooled by a gain on average, and a service that notices when it is used on photographs it does not know.

## Data and design

The unit of observation is the leaf. The 2,152 photographs show 538 leaves, and all splits, intervals and tests treat a leaf as one observation. Results come from five repetitions of five-fold cross-validation. Each model is tested on the original photographs of held-out leaves and on four changes of them: a new background, a quarter turn, 40% less light, and blur. The settings in `params.yaml` are the same in every fold and were not searched for the best score. They were chosen by people who had seen these photographs, so the figures for PlantVillage may be slightly favourable. The [data sheet](data_sheet.md) describes the photographs, the [first notebook](../notebooks/01_data.ipynb) the measurements behind the design.

## The models

The first model works on descriptors that are measured and can be named. The leaf is separated from the sheet by colour, lesions are defined relative to the green of the same leaf, and 36 numbers describe colour, lesions, texture and outline ([features.md](features.md)). The second model is MobileNetV3, a network trained on ImageNet and used without change, which turns a photograph into 1,280 numbers. Four kinds of classifier read such numbers: a linear layer, which is a multinomial logistic regression, a support vector machine, a multilayer perceptron and a random forest. The last three see the network's output through its first 64 principal components. The table shows the served linear layer, the same trained on originals only, and the support vector machine on the descriptors.

| Photographs of held-out leaves | Network, served (%) | Network, originals only (%) | Measured descriptors (%) |
|---|---|---|---|
| Original | 98.3 (97.6 to 98.9) | 98.7 (98.1 to 99.3) | 97.9 (97.1 to 98.6) |
| Turned by 90 degrees | 98.5 (97.8 to 99.1) | 98.7 (98.1 to 99.3) | 97.9 (97.1 to 98.6) |
| 40% less light | 97.3 (96.3 to 98.1) | 96.2 (95.0 to 97.3) | 94.2 (92.8 to 95.7) |
| Blurred | 97.0 (96.1 to 97.8) | 88.4 (86.7 to 90.2) | 96.2 (95.1 to 97.2) |
| New background | 96.7 (95.8 to 97.6) | 86.3 (84.6 to 88.0) | 74.3 (72.4 to 76.2) |

Three findings matter more than the first row. A network trained on original photographs loses 12.4 points when the sheet behind the leaf changes, so part of its accuracy came from the sheet. Training on changed versions removes nearly all of this loss and costs 0.4 points on originals. And 36 descriptors that can be explained to a farmer are level with the network on the laboratory photographs, which shows how easy these photographs are.

The choice of the classifier matters less than the choice of the training photographs. All of them were trained on the same versions of the same leaves.

| Model | New leaves (%) | New background (%) | Healthy leaves recognised (%) | From the web (%) |
|---|---|---|---|---|
| MobileNet with a linear layer (served) | 98.3 (97.6 to 98.9) | 96.7 (95.8 to 97.6) | 95.9 (92.2 to 99.0) | 56.3 (49.6 to 62.6) |
| MobileNet with an SVM | 98.0 (97.2 to 98.8) | 95.2 (94.0 to 96.3) | 97.5 (94.9 to 99.7) | 59.5 (53.2 to 65.8) |
| MobileNet with an MLP | 98.0 (97.3 to 98.7) | 95.9 (94.9 to 96.8) | 94.9 (89.9 to 98.8) | 56.8 (50.0 to 63.5) |
| MobileNet with a random forest | 96.4 (95.3 to 97.3) | 92.8 (91.5 to 94.0) | 87.8 (79.2 to 95.3) | 59.9 (53.6 to 66.7) |
| Descriptors with an SVM | 97.9 (97.1 to 98.6) | 74.3 (72.4 to 76.2) | 99.3 (98.3 to 100.0) | not measured |
| Descriptors with an MLP | 97.0 (95.9 to 98.0) | 78.1 (76.4 to 79.8) | 98.7 (96.5 to 100.0) | not measured |
| Descriptors with a random forest | 96.7 (95.6 to 97.7) | 81.2 (79.6 to 82.7) | 96.6 (90.8 to 99.9) | not measured |
| Eight border pixels with a random forest | 85.0 (83.5 to 86.4) | not measured | 10.4 (6.3 to 15.0) | not measured |

![Every classifier on new leaves, new backgrounds and web photographs](../results/classifiers.png)

On the network, the linear layer, the SVM and the MLP differ by a few tenths of a point on original photographs. On new backgrounds the linear layer keeps the most, and the random forest falls behind in every condition. The linear layer is the simplest of the four and a convex problem, so its fit does not depend on a random start. On the web photographs all four intervals overlap. The SVM on the descriptors recognises healthy leaves best of all, at 99.3%, as long as the sheet stays the same.

The way of splitting matters as well. The served recipe scores 99.0% when photographs of a leaf fall on both sides, 98.3% on held-out leaves and 97.3% on held-out stretches of the shooting sequence. The last figure is the most honest one for a new day of photography, and still for the same camera and the same place.

On 222 photographs from the web the network is right for 56.3% (49.6 to 62.6). Among leaves of the two blights a coin would reach 50%.

## Releasing

A new model has to show that it loses little on every class and every image condition, and that it gains on average ([promotion.md](promotion.md)). Each check is a test by betting that holds for any number of independent leaves, and every further proposal on the same leaves needs more evidence ([statistics.md](statistics.md)). In 2,000 simulated comparisons, a model that lost exactly the forbidden 15 points of the recall of healthy leaves was released in 0.2% of the cases, against 98.6% for the rule that looks at the mean accuracy only. The caution has a price: a harmless model is released reliably only when it gains about 1.9 points, since smaller gains cannot be told from chance on 538 leaves.

In those comparisons the leaves are independent. Under cross-validation they are not quite, because the models that score a leaf have learned from most of the others. The effect was measured on data sets drawn from a distribution fitted to the embeddings, with the protocol of this evaluation on each of them. A loss of accuracy of 3.0 points, taken as the forbidden one, passed the check at the level of 5% in 1.0% of 500 data sets, and a loss of 16.0 points of the recall of healthy leaves in 0.0%. The mean difference between two recipes varied by 1.09 and 0.78 times what independent leaves would give. The dependence is therefore small here, which is a finding about data like these and no theorem.

Applied to ten real recipes, the rules accept three as a first release: the linear layer on the network, the same with a stronger penalty, and the MLP. They refuse the SVM on the network by a small margin, on new backgrounds and on late blight, and the random forest, the three classifiers on descriptors, and the networks trained on fewer versions of the photographs by a wide one. No recipe may replace the served one.

## Watching

Each photograph gets a p-value that says how familiar it is. It is below 0.01 for 0.6% of photographs of new leaves and for 99.3% of those from the web. This p-value is right on average over all sets of training leaves. The monitor follows a larger one, which holds for the leaves at hand with 95% confidence, and it follows them one by one.

In 25 folds with 40 streams each, 20,000 unchanged photographs per stream raised no false alarm. The monitor noticed a stream from the web after a median of 10 photographs, new backgrounds after 14, blur after 14, and a stream with a quarter of web photographs after 123. Turned photographs and less light mostly pass unnoticed within 1,000 photographs, and they also do little harm to the accuracy. Once labels arrive, a second test compares the accuracy with the promised 95%.

## Serving

With two processor cores the service answers a photograph of 256 pixels in 9 ms and about 197 of them per second, or 37 photographs of 12 megapixels per second. With 200 clients at once it stays below 200 MB of memory, and with the most expensive uploads it accepts below 950 MB. Its health check answers within 40 ms. The library for matrix products is limited to one thread per request, because one thread per core cuts the throughput to a third. In a Kubernetes cluster under constant requests, a new version, a damaged model and a rollback lost no request. The damaged model never served one, because its checksum did not match. A photograph sent through the web application was counted and recorded by the service. Killing a pod without warning lost 0 of 287 requests, and up to 3 of 300 in other runs, since requests in flight go down with the pod. Prometheus stayed quiet until photographs from the web arrived and raised the alert 17 seconds after them. MLflow kept its records when its pod was replaced. The cluster enforced the network policies: the pods of the service could not open connections, the web application could reach the service and no other pod, and Prometheus still reached the metrics. The cluster test ran on a machine of GitHub, the load test on another.

## What has not been measured

The accuracy in a potato field is unknown. The photographs from the web show that it would be much lower than on PlantVillage, and their doubtful labels do not allow a precise figure. The release rules have been tested with real training recipes and in simulation, and never with a stream of real new models. The monitor has been tested on streams drawn from held-out photographs, and never on real users. The load test ran on one machine with the client beside the service, and the cluster test on a cluster of one node, so nothing is known about networks or about the loss of a node. No person outside the project has reviewed the service's security.

## Next step

The model needs photographs from fields, taken by phones, with several leaves and real backgrounds, and enough healthy plants to test a loss of a few points. With them, the same pipeline would give a model worth releasing beyond a demonstration.
