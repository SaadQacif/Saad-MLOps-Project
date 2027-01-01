"""Write the files of a release: python release.py TESTED IMAGES OUT < manifests

TESTED is the folder that the test workflow kept, and IMAGES lists the published images with their digests.
"""

import hashlib
import json
import re
import shutil
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).parents[1]
REPOSITORY = "https://github.com/SaadQacif/Saad-MLOps-Project"
NOTES = """This release contains the model `{model}` for potato leaf photographs, its service and the web application.
The accuracy of the model is {new}% under leaf-grouped cross-validation on PlantVillage and {web}% on 222 PlantDoc
images, which were collected from the web. On two collections of field photographs from Tanzania, its balanced accuracy
is {first}% and {second}%.

The model is released with the scope `laboratory`, under the [promotion rules]({docs}/promotion.md). It does not satisfy
the [external criteria]({docs}/research/promotion.md) for the scope `field` and is not suitable for diagnosis in the
field. The [online demonstration](https://saadqacif.github.io/Saad-MLOps-Project/) executes the same model in the
browser.

The following commands start the service, which contains the model, and request a prediction for a photograph:

```bash
docker run --rm -p 8000:8000 {api}
curl -F "image=@leaf.jpg" http://localhost:8000/predict
```

With `kubectl apply -f`, the file `kubernetes.yaml` starts the service, the web application, Prometheus and MLflow in a
cluster. It names every image by its digest. The archive `{bundle}` contains the model without the service, and
`SHA256SUMS` contains the checksums of the files.

The images and the files were built and tested by the release workflow of this repository. GitHub signed an attestation
of their provenance, which the following command verifies:

```bash
gh attestation verify oci://{api} --repo SaadQacif/Saad-MLOps-Project
```

The code is under the MIT licence. The model is under CC BY-SA 3.0, the licence of the PlantVillage photographs.
"""


def write(tested, images, out, manifests):
    tested, out = Path(tested), Path(out)
    images = {line.split("@")[0].rsplit("/", 1)[1]: line for line in Path(images).read_text().split()}
    out.mkdir()

    def named(match):
        return f"image: {images[match[1]]}"

    manifests, count = re.subn(r"image: (potato-leaf-(?:api|app|mlflow)):\S+", named, manifests)
    assert count == len(images) == 3, f"{count} images in the manifests"
    assert all("@sha256:" in line for line in re.findall(r"image: .*", manifests)), "An image has no digest."
    (out / "kubernetes.yaml").write_text(manifests)
    (bundle,) = tested.glob("potato-leaf-model-*.tar.gz")
    shutil.copy(bundle, out)

    evaluation = json.loads((tested / "evaluation.json").read_text())
    name = "network, all versions"
    field = json.loads((ROOT / "research/results/matrix.json").read_text())["mobilenet/all/none/linear"]
    values = {
        "new": 100 * evaluation["models"][name]["color"]["accuracy"]["value"],
        "web": 100 * evaluation["field"][name]["accuracy"]["value"],
        "first": 100 * field["test"]["balanced_accuracy"],
        "second": 100 * field["replication"]["balanced_accuracy"],
    }
    values = {k: f"{v + 1e-9:.1f}" for k, v in values.items()}
    model = (tested / "model").read_text().strip()
    version = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["version"]
    docs = f"{REPOSITORY}/blob/v{version}/docs"
    notes = NOTES.format(model=model, api=images["potato-leaf-api"], bundle=bundle.name, docs=docs, **values)
    # GitHub shows every line break of a release note, so each paragraph becomes one line
    blocks = [b if b.startswith("```") else b.replace("\n", " ") for b in notes.strip().split("\n\n")]
    (out / "notes.md").write_text("\n\n".join(blocks) + "\n")

    files = [out / "kubernetes.yaml", out / bundle.name]
    sums = "".join(f"{hashlib.sha256(f.read_bytes()).hexdigest()}  {f.name}\n" for f in files)
    (out / "SHA256SUMS").write_text(sums)
    subjects = "".join("{1}  {0}\n".format(*line.split("@sha256:")) for line in images.values())
    (out / "subjects.txt").write_text(sums + subjects)


if __name__ == "__main__":
    write(*sys.argv[1:], sys.stdin.read())
