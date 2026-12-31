# Image descriptors

`potato_leaf.features.describe` turns a photograph of a leaf into 36 numbers. Each descriptor has an explicit definition, which `tests/test_features.py` verifies on synthetic leaves with known lesions, colours and outlines. The descriptors characterize the differences between the classes and provide an interpretable baseline for the neural representation.

## Leaf segmentation

The photograph is converted to CIELAB, where $`L^*`$ is lightness, $`a^*`$ runs from green to red, $`b^*`$ runs from blue to yellow, and Euclidean distances approximate perceptual differences. The median chromaticity $`(a_0, b_0)`$ along the border of the photograph estimates the colour of the background. A pixel is assigned to the leaf when its chromatic distance from the background,

```math
d = \sqrt{(a^* - a_0)^2 + (b^* - b_0)^2},
```

exceeds 0.6 times the threshold of Otsu for that photograph. Lightness is excluded from the distance, because shadows reduce the lightness of the background with little effect on its chromaticity. Holes are filled, the largest connected component is retained, and the petiole is removed by a morphological opening with a disk whose radius is 3% of the square root of the leaf area.

The method assumes a uniform background whose chromaticity differs from that of the leaf. The results below show that the descriptors are not reliable when this assumption is violated.

## Lesion segmentation

A fixed colour threshold is sensitive to illumination. Lesions are therefore defined relative to the remaining tissue of the same leaf. With the hue angle $`h = \operatorname{atan2}(b^*, a^*)`$ and the chroma $`C = \sqrt{a^{*2} + b^{*2}}`$, a pixel is assigned to a lesion when

```math
h < Q_{0.8}(h) - 16^\circ \qquad \text{or} \qquad C < 0.35 \, \operatorname{median}(C),
```

where the quantile and the median are taken over the leaf. The first condition identifies tissue whose hue has shifted from green towards yellow and brown, and the second identifies grey necrotic tissue. The outermost two pixels of the leaf, which contain a mixture of leaf and background, are excluded, and regions smaller than 0.05% of the leaf area are discarded.

## Texture

Texture descriptors are computed on lightness ranks, which are invariant under monotone changes of the illumination. The pixels of the leaf are divided by lightness into 32 groups of equal size, and the descriptors of Haralick are computed from the co-occurrence frequencies of neighbouring groups, averaged over four directions. Local binary patterns compare each pixel with its eight neighbours. They have the same invariance and are also invariant under rotation by 90 degrees.

## Definitions

| Family | Name | Definition |
|---|---|---|
| Colour | `lightness_mean` | mean lightness L* of the blade |
| Colour | `lightness_std` | standard deviation of L* |
| Colour | `lightness_skew` | skewness of L* |
| Colour | `red_green_mean` | mean of a*, negative for green |
| Colour | `red_green_std` | standard deviation of a* |
| Colour | `red_green_skew` | skewness of a* |
| Colour | `yellow_blue_mean` | mean of b*, positive for yellow |
| Colour | `yellow_blue_std` | standard deviation of b* |
| Colour | `yellow_blue_skew` | skewness of b* |
| Lesions | `lesion_share` | area of all lesions divided by the area of the blade |
| Lesions | `lesion_count` | number of lesions, as log(1 + n) |
| Lesions | `lesion_largest` | area of the largest lesion divided by the area of the blade |
| Lesions | `lesion_evenness` | entropy of the shares of the lesions divided by log(n), 0 for fewer than two |
| Lesions | `lesion_at_margin` | share of the lesion area in the outer tenth of the blade |
| Lesions | `lesion_spread` | distance of lesion pixels from their common centre, in units of the blade's size |
| Lesions | `lesion_darkness` | mean L* of healthy tissue minus mean L* of the lesions |
| Lesions | `lesion_browning` | mean a* of the lesions minus mean a* of healthy tissue |
| Lesions | `edge_yellowness` | mean b* of a narrow band along the edge of the lesions minus mean b* of healthy tissue |
| Texture | `contrast` | mean squared difference of the grey ranks of neighbouring pixels |
| Texture | `homogeneity` | mean of 1 / (1 + squared difference) |
| Texture | `energy` | root of the summed squares of the pair frequencies |
| Texture | `correlation` | correlation of the grey ranks of neighbouring pixels |
| Texture | `contrast_growth` | contrast at a distance of four pixels divided by contrast at one |
| Texture | `pattern_0` | share of local binary patterns of rotation class 0 |
| Shape | `solidity` | area divided by the area of the convex hull |
| Shape | `circularity` | 4 pi area / perimeter squared |
| Shape | `margin_roughness` | perimeter divided by the perimeter of the convex hull |

The remaining patterns, `pattern_1` to `pattern_9`, are defined in the same way as `pattern_0`.

## Results

The four photographs of each leaf allow the variance of a descriptor to be separated into a component between leaves and a component between photographs of the same leaf. The intraclass correlation is 0.93 for the lesion area fraction and 0.94 for the mean of $`a^*`$. The elongation of the leaf had an intraclass correlation below 0.1 and was excluded.

| Input of the support vector machine | Accuracy on held-out leaves (%) |
|---|---|
| All 36 descriptors | 98.4 (97.7 to 99.0) |
| Excluding colour | 97.0 (96.1 to 97.8) |
| Excluding lesions | 95.8 (94.7 to 96.8) |
| Excluding texture | 98.3 (97.7 to 98.9) |
| Excluding shape | 98.4 (97.7 to 99.0) |
| Colour only | 94.1 (92.8 to 95.2) |
| Lesions only | 94.3 (92.9 to 95.5) |
| Texture only | 84.0 (82.2 to 85.8) |
| Shape only | 53.8 (51.0 to 56.5) |
| Histogram of oriented gradients, 1,764 values | 85.7 (84.0 to 87.3) |

Colour and lesion descriptors carry most of the discriminative information, and the removal of either family reduces the accuracy by at most 2.6 percentage points. With the segmentation masks provided by the authors of the data set, the accuracy is 99.1% instead of 98.4%. This difference is the cost of automatic segmentation.

A reduction of the illumination by 40% shifts the lesion descriptors by 0.28 standard deviations and the colour descriptors by 1.02. The support vector machine trained on original and photometrically augmented images attains 97.9% on original images, 96.2% on blurred images, 94.2% under reduced illumination and 74.3% on replaced backgrounds, where the segmentation fails. The MobileNetV3 classifier attains 96.7% in the last condition. Concatenating the descriptors with the network representation yields an e-value of 2.7 for an improvement, whereas a value of 40 is required.
