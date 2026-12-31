# The measured descriptors

`potato_leaf.features.describe` turns a photograph of a leaf into 36 numbers. Each one has a definition that can be checked by hand, and `tests/test_features.py` checks them on drawn leaves whose lesions, colours and outline are known. The descriptors serve two purposes. They explain what separates the classes, and they are a strong and simple model against which the neural network has to prove itself.

## Finding the leaf

The colour of the photograph is expressed in CIELAB, where $`L^*`$ is lightness, $`a^*`$ runs from green to red, $`b^*`$ runs from blue to yellow, and equal distances look about equally different. The median colour along the border of the photograph is the colour $`(a_0, b_0)`$ of the sheet. A pixel belongs to the leaf when its distance from the sheet,

```math
d = \sqrt{(a^* - a_0)^2 + (b^* - b_0)^2},
```

exceeds 0.6 times Otsu's threshold for that photograph. Lightness is left out of the distance, because shadows darken the sheet and hardly change its colour. Holes are filled, the largest part is kept, and the stem is removed by an opening with a disk whose radius is 3% of the square root of the leaf's area.

This needs a plain sheet that differs in colour from the leaf. It is the weak point of the whole approach, as the results show.

## Finding the lesions

A fixed definition of brown fails, since the same tissue looks different in shade and in sun. The reference is therefore the leaf itself. With the hue angle $`h = \operatorname{atan2}(b^*, a^*)`$ and the colourfulness $`C = \sqrt{a^{*2} + b^{*2}}`$, a pixel belongs to a lesion when

```math
h < Q_{0.8}(h) - 16^\circ \qquad \text{or} \qquad C < 0.35 \, \operatorname{median}(C),
```

where the quantile and the median are taken over the leaf. The first condition finds tissue that turned from green towards yellow and brown, the second finds grey, dead tissue. The outermost two pixels of the leaf mix with the sheet and are left out, and spots below 0.05% of the leaf are ignored.

## Texture without light

Texture is computed on ranks and not on grey values. The pixels of the leaf are sorted by lightness into 32 groups of equal size, and Haralick's values are taken from the frequencies with which two groups are neighbours, averaged over four directions. A darker photograph of the same leaf has the same ranks. Local binary patterns, which compare each pixel with its eight neighbours, have the same property and do not change when the leaf is turned by a quarter.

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

Each leaf was photographed four times, so one can measure which share of a descriptor's variance belongs to the leaf and which to the photograph. The share of diseased area reaches 0.93 and the mean of $`a^*`$ 0.94, out of a possible 1. The elongation of the leaf had less than 0.1 and was left out.

| Input of the support vector machine | Accuracy on held-out leaves (%) |
|---|---|
| All 36 descriptors | 98.4 (97.7 to 99.0) |
| Without colour | 97.0 (96.1 to 97.8) |
| Without lesions | 95.8 (94.7 to 96.8) |
| Without texture | 98.3 (97.7 to 98.9) |
| Without shape | 98.4 (97.7 to 99.0) |
| Only colour | 94.1 (92.8 to 95.2) |
| Only lesions | 94.3 (92.9 to 95.5) |
| Only texture | 84.0 (82.2 to 85.8) |
| Only shape | 53.8 (51.0 to 56.5) |
| Histogram of oriented gradients, 1,764 values | 85.7 (84.0 to 87.3) |

Colour and lesions carry the diagnosis, and neither is indispensable. With the outline that the authors of the data set drew, the accuracy is 99.1% instead of 98.4%, which is the price of finding the leaf automatically.

When 40% of the light is taken away, the lesion descriptors move by 0.28 of their standard deviation and the colours by 1.02. Trained on originals and on photographs with random changes, the support vector machine on the descriptors reaches 97.9% on original photographs, 96.2% on blurred ones, 94.2% in less light, and 74.3% on new backgrounds, where the leaf is no longer found. The network keeps 96.7% there. Adding the descriptors to the network brings evidence of 2.7 for a gain, and at least 40 would be needed.
