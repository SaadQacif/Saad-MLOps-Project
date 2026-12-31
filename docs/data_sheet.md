# Data sheet

This page documents the photographs used in this project, their acquisition, their composition and the conclusions that they do not support. The measurements are given in the notebook `notebooks/01_data.ipynb`.

## Origin

The training data are the potato subset of PlantVillage, collected by D. P. Hughes and M. Salathé and published in 2015 with 38 classes of crops and diseases. According to the authors, leaves were removed from plants at research stations of universities in the United States, placed on a grey or black paper background, and photographed outdoors in full light with a compact camera in automatic mode. The photographs were cropped and rotated so that the tip of the leaf points upwards, and plant pathologists determined the disease. The data are downloaded from the repository of the authors at commit `7f7ecc7`. The manifest `data/manifest.csv` lists each file with its class, its leaf and the SHA-256 checksums of the original and of the version segmented by the authors. The pipeline terminates if a file differs.

The external data are the potato subset of PlantDoc, collected by D. Singh and co-authors in 2020 from search engines. The images were labelled according to the web pages on which they appeared. They are downloaded at commit `5467f60`.

## Composition

| Class | PlantVillage photographs | PlantVillage leaves | PlantDoc images |
|---|---|---|---|
| Early blight (*Alternaria solani*) | 1,000 | 250 | 117 |
| Late blight (*Phytophthora infestans*) | 1,000 | 250 | 105 |
| Healthy | 152 | 38 | 0 |

Every leaf in PlantVillage was photographed four times, so the number of independent observations is 538 and not 2,152. No two files are identical. The most similar photographs of two different leaves show leaves with a similar outline and different veins and lesions. All PlantVillage photographs have 256 by 256 pixels. The elongation of a leaf is not reproducible between its four photographs, which suggests that the photographs were resized to a square without preserving the aspect ratio.

## Limitations

The classes were photographed in separate sessions, as the file numbers of the camera show, and the background differs between them. Eight border pixels are sufficient to predict the class of most photographs. The evaluation therefore includes replaced backgrounds and the exclusion of contiguous blocks of the acquisition sequence.

The healthy class contains 38 leaves. Every estimate for this class has an uncertainty of several percentage points, independently of the model.

The photographs show single leaves on a uniform background. Other potato diseases, pests and nutrient deficiencies are not represented, and a model trained on these data cannot indicate a class outside the training set. The variety and the stage of the disease are not recorded.

PlantDoc contains no healthy potato leaves, and its labels are unreliable. Among the 222 images, seven photographs occur in both classes, and a further three occur twice in the same class. This count is conservative, since copies with a different crop are not detected. The file names of 13 images in the class early blight refer to late blight, and one image in the class late blight has a file name that refers to early blight. At least six images in the class early blight show tomato leaves according to their file names. PlantDoc is therefore used only to demonstrate the effect of a distribution shift and not to estimate the accuracy in the field.

## Use and licence

The photographs are used for training and evaluation under the terms set by their authors. PlantVillage is distributed under CC BY-SA 3.0, and its authors extend the licence to models trained on it. PlantDoc is distributed under CC BY 4.0. Neither data set is stored in this repository, with the exception of the photographs displayed in the notebook outputs. The photographs show leaves and no persons.

## References

D. P. Hughes and M. Salathé, An open access repository of images on plant health to enable the development of mobile disease diagnostics, arXiv:1511.08060, 2015. S. P. Mohanty, D. P. Hughes and M. Salathé, Using deep learning for image-based plant disease detection, *Frontiers in Plant Science* 7:1419, 2016. D. Singh, N. Jain, P. Jain, P. Kayal, S. Kumawat and N. Batra, PlantDoc: a dataset for visual plant disease detection, *CoDS-COMAD*, 2020.
