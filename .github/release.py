"""Write the files of a release: python release.py TESTED IMAGES OUT < manifests

TESTED is the folder that the test workflow kept, and IMAGES lists the published images with their digests.
"""

import hashlib
import json
import re
import shutil
import sys
from pathlib import Path

NOTES = """The model `{model}` is right for {new}% of photographs of new leaves on a plain sheet and for {web}% of
222 photographs from the web, so it is a demonstration and not a tool for decisions about a crop. It was released by
the rules in `docs/promotion.md`. The same model runs in the browser at https://saadqacif.github.io/Saad-MLOps-Project/.

Start the service, which holds the model, and ask it about a photograph:

```bash
docker run --rm -p 8000:8000 {api}
curl -F "image=@leaf.jpg" http://localhost:8000/predict
```

`kubernetes.yaml` starts the service, the web app, Prometheus and MLflow in a cluster with `kubectl apply -f`, and names
every image by its digest. `{bundle}` holds the model without the service. `SHA256SUMS` has the checksums of the files.

The images and files were built and tested by the workflow in this repository, and GitHub signed a statement of that:

```bash
gh attestation verify oci://{api} --repo SaadQacif/Saad-MLOps-Project
```

The code is under the MIT licence and the model under CC BY-SA 3.0, as the authors of PlantVillage ask.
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
    values = {
        "new": 100 * evaluation["models"][name]["color"]["accuracy"]["value"],
        "web": 100 * evaluation["field"][name]["accuracy"]["value"],
    }
    values = {k: f"{v + 1e-9:.1f}" for k, v in values.items()}
    model = (tested / "model").read_text().strip()
    notes = NOTES.format(model=model, api=images["potato-leaf-api"], bundle=bundle.name, **values)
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
