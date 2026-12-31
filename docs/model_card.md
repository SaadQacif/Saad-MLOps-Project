# Model card

## What it does

The model reads one photograph of a potato leaf and gives probabilities for early blight, late blight and healthy, together with a p-value that says how familiar the photograph is. The web application and the [public page](https://saadqacif.github.io/Saad-MLOps-Project/) show no diagnosis when the p-value is below 0.01. The model is meant for teaching and for work on reliable machine learning. It is not meant for decisions about a crop, and no such use has been tested.

## How it is made

A MobileNetV3 network trained on ImageNet turns the photograph into 1,280 numbers. It is not changed. A linear layer, which is a multinomial logistic regression with class weights fitted on 538 leaves of PlantVillage, turns them into probabilities. Each photograph enters the training in four versions: as it is, with its background removed, on a random background, and after random changes of light, contrast, sharpness and position. The settings are in `params.yaml` and are the same in every fold. The bundle holds the network as an ONNX file, the classifiers and the familiarity check as plain arrays, and a file with their checksums and origin.

A support vector machine, a multilayer perceptron and a random forest, trained on the same photographs, answer beside the linear layer. Their answers are in the log and in the metrics and never change the label. The [technical report](report.md) compares them.

## How well it works

All figures are for leaves that were held out of training, with 95% intervals from resampling leaves.

| Photographs | Accuracy (%) | Early blight (%) | Late blight (%) | Healthy (%) |
|---|---|---|---|---|
| New leaves, original photograph | 98.3 (97.6 to 98.9) | 99.2 (98.7 to 99.7) | 97.7 (96.3 to 98.9) | 95.9 (92.2 to 99.0) |
| New leaves, turned by 90 degrees | 98.5 (97.8 to 99.1) | 99.4 (99.0 to 99.8) | 97.9 (96.7 to 99.0) | 95.8 (91.6 to 99.1) |
| New leaves, 40% less light | 97.3 (96.3 to 98.1) | 97.4 (96.1 to 98.4) | 97.9 (96.5 to 99.0) | 93.0 (86.7 to 98.3) |
| New leaves, blurred | 97.0 (96.1 to 97.8) | 98.4 (97.6 to 99.1) | 95.5 (93.8 to 97.1) | 96.7 (93.8 to 99.1) |
| New leaves, new background | 96.7 (95.8 to 97.6) | 98.1 (97.1 to 98.9) | 95.7 (93.9 to 97.2) | 94.9 (90.4 to 98.6) |

On 222 photographs of diseased leaves from the web it is right for 56.3% (49.6 to 62.6). The labels of these photographs are not reliable enough for a finer statement.

When whole stretches of the shooting sequence are held out, the accuracy on original photographs is 97.3% (96.2 to 98.2). The calibration error is 0.0055, so on laboratory photographs the stated probabilities can be taken at their word.

## Where it fails

On photographs from elsewhere the model is little better than a guess between the two blights, and its probabilities stay high. The familiarity check catches almost all of these photographs, but it can only say that a photograph is unlike the training photographs, and never that a familiar one is read correctly. The model knows three classes and gives one of them for any other disease, pest or plant. On laboratory photographs the most frequent serious error is late blight with a small patch that is read as healthy.

## Who could be harmed

Late blight can destroy a field within days, and a diagnosis of "healthy" that is wrong delays the treatment. A false alarm costs a needless treatment. The model was measured on leaves from research stations in the USA, and nothing is known about its errors for the varieties, light and cameras of other regions. A person who grows potatoes should have a suspicious plant examined.

## Licence

The code is under the MIT licence. The authors of PlantVillage extend CC BY-SA 3.0 to models trained on their photographs, so a trained bundle is under that licence.
