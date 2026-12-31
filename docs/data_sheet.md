# Data sheet

This page describes the photographs used in this project: where they come from, what they show, and what they cannot support. The first notebook, `notebooks/01_data.ipynb`, contains the measurements behind it.

## Origin

The training photographs are the potato part of PlantVillage, collected by D. P. Hughes and M. Salathé and published in 2015 with 38 classes of crops and diseases. The authors describe how they were made. Leaves were removed from plants at research stations of universities in the USA, laid on a grey or black paper sheet, turned, and photographed outside in full light with a compact camera on its automatic mode. The photographs were then cropped and turned so that the tip of the leaf points upwards, and plant pathologists determined the disease. The photographs are downloaded from the authors' repository at commit `7f7ecc7`, and `data/manifest.csv` lists each file with its class, its leaf and the SHA-256 checksum of the original and of the version that the authors cut out. The pipeline stops if a file differs.

The photographs from the web are the potato part of PlantDoc, collected by D. Singh and co-authors in 2020 from search engines and labelled by reading the pages they came from. They are fetched at commit `5467f60`.

## Composition

| Class | Photographs | Leaves | From the web |
|---|---|---|---|
| Early blight (*Alternaria*) | 1,000 | 250 | 117 |
| Late blight (*Phytophthora infestans*) | 1,000 | 250 | 105 |
| Healthy | 152 | 38 | 0 |

Every leaf in PlantVillage was photographed four times, so the number of independent observations is 538 and not 2,152. All files have different contents. The most similar photographs of two different leaves show leaves with a similar outline and different veins and spots. PlantVillage photographs are 256 pixels wide and high. They were probably squeezed into squares after the cropping, since the elongation of a leaf is not reproducible between its four photographs.

## Known limits

The classes were photographed in separate stretches, as the camera's file numbers show. The sheet differs with them, and eight pixels on the border of a photograph are enough to name the class in most cases. The evaluation answers this with changed backgrounds and by holding out whole stretches of the sequence.

There are only 38 healthy leaves. Every statement about healthy leaves is therefore uncertain by several points, whatever the model.

The photographs show single leaves on a plain sheet. They contain no other potato disease, no pest and no lack of nutrients, and a model trained on them has no way to say "something else". The variety and the stage of the disease are not recorded for a photograph. Some labels of PlantDoc are doubtful, because they come from web pages and not from an examination.

## Use and licence

The photographs are used for training and testing under the terms their authors set. PlantVillage is published under CC BY-SA 3.0, and its authors extend the licence to models trained on it. PlantDoc is published under CC BY 4.0. Neither data set is stored in this repository, apart from the few photographs visible in the outputs of the notebooks. The photographs show leaves and no people.

## References

D. P. Hughes and M. Salathé, An open access repository of images on plant health to enable the development of mobile disease diagnostics, arXiv:1511.08060, 2015. S. P. Mohanty, D. P. Hughes and M. Salathé, Using deep learning for image-based plant disease detection, *Frontiers in Plant Science* 7:1419, 2016. D. Singh, N. Jain, P. Jain, P. Kayal, S. Kumawat and N. Batra, PlantDoc: a dataset for visual plant disease detection, *CoDS-COMAD*, 2020.
