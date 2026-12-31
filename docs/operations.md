# Running the service

This page covers what an operator needs: how a model reaches users, how to go back, what the alerts mean, and how the service behaves when something breaks. Each behaviour described here is exercised by a test, named in brackets.

## From a trained model to a running service

```bash
dvc repro                                  # train and evaluate
python -m potato_leaf.release propose      # compare with the served model and release or reject
docker compose up --build                  # build and start the released model
```

The second command writes the identifier of the served model to `.env`. Compose builds the image of the service from the copy in the registry and tags it with that identifier. The container compares this name with the model it finds and does not start with another one. The identifier is computed from the content of the model, so it changes with the last digit of any number. A model that is trained again on another kind of processor can therefore carry another identifier, while CI checks that the measured results agree. The web app holds no model. It asks the service about every photograph, so the log, the metrics and the monitor miss nothing. The images install the exact packages of `uv.lock`, whose checksums are compared, on a base image named by its digest.

On Kubernetes the same tag goes into `k8s/kustomization.yaml`, and `kubectl apply -k k8s` rolls it out. The same command starts the web app, Prometheus and MLflow. The images have to be in a registry that the cluster can read, and `images` in the same file takes its address. Two pods of the service answer requests, and an old pod stops only when a new one has answered its health check for five seconds. The pods run without root, on a read-only disk and without a service account. A network policy forbids the pods of the service to open connections, and lets the web app look up addresses and reach the service, but no other pod and nothing outside the cluster. Kubernetes always lets a pod reach the node it runs on. The cluster must have a network plugin that enforces such policies.

## A public release

The workflow Release, started by hand under Actions, repeats every check on the chosen commit. It then publishes the very images and the model that were tested, together with `kubernetes.yaml`, in which every image is named by its digest, and with checksums. GitHub signs a statement of which workflow and which commit built them, and `gh attestation verify` checks it. The version comes from `pyproject.toml`, and a version that exists already is refused. Every action used on the way is pinned to a commit.

The page at https://saadqacif.github.io/Saad-MLOps-Project/ runs the released model in the visitor's browser. CI writes it with `python -m potato_leaf.page`, tries it in Chrome against the answers of the service, and publishes it when all other checks have passed. It has no server that could fail or be flooded, and it sees no photograph. Its button Explain covers one square of the photograph after the other with the mean colour, measures how far the log odds of the answer fall, and leaves the parts bright whose loss costs the answer most.

## Going back

`python -m potato_leaf.release rollback --reason "..."` serves the model that was served before and withdraws the present one for good. The images are then built and rolled out as above. When minutes matter, `kubectl rollout undo deployment/potato-leaf-api -n potato-leaf` returns to the previous pods at once, and the registry follows afterwards. [`tests/test_release.py`, `tests/check_kubernetes.py`]

## Settings

| Variable | Meaning | In the container |
|---|---|---|
| `POTATO_LEAF_LOG` | file for one line per answer, or `-` for the standard output | a volume in Compose, `-` in Kubernetes |
| `POTATO_LEAF_TOKEN` | when set, `/predict` asks for it as a bearer token | unset |
| `POTATO_LEAF_SLOTS` | photographs handled at the same time | 2 |
| `POTATO_LEAF_THREADS` | processor threads for each photograph | 1 |
| `POTATO_LEAF_ADMIN_PORT` | second port for `/health` and `/metrics` | 9000 |
| `POTATO_LEAF_MODEL` | the only model that the service may start with | the model that the image was built for |
| `POTATO_LEAF_API` | for the web app, the address of the service | `http://api:8000` in Compose, `http://potato-leaf-api` in Kubernetes |

The service has no encryption of its own. Outside a private network it belongs behind a proxy that provides HTTPS and limits the number of requests from one address, and the token should be set. The web app reads the same token and sends it along.

## Memory

The memory of the service has a limit that follows from the largest uploads. The size and the shape of a photograph are checked before any pixel is decoded. A JPEG may have 50 megapixels, and a PNG or WebP 16. One side may be at most eight times as long as the other. Only the centre square is resized, so no image on the way is larger than the photograph. Decoding then takes at most 400 MB, for a progressive JPEG with four colours, or 250 MB for a WebP. Two photographs at a time make 800 MB. The process itself needs about 150 MB, and sixteen uploads of 15 MB that wait in `/tmp`, which counts as memory, another 240 MB. The sum is about 1,200 MB, and the container may use 1,536.

This works only if the memory of a photograph is given back when its answer is sent. The C library keeps large blocks for each thread by default, so the image sets `MALLOC_MMAP_THRESHOLD_`, which makes it return every block above 1 MB. The load test sends the most expensive uploads from 200 clients at once. The process then stayed below 950 MB, and no request was left without an answer. [`benchmark.py`, `test_service.py`]

## Alerts

Prometheus comes with Docker Compose, on port 9090 of the same machine, and with Kubernetes, where `kubectl port-forward -n potato-leaf deployment/potato-leaf-prometheus 9090` opens it. It asks every instance of the service for its numbers four times a minute. `monitoring/alerts.yaml` holds the rules, and `promtool test rules monitoring/alerts_test.yaml` tests them. An alert is shown on the server's page. To send it to people, name your Alertmanager in `monitoring/prometheus.yml` and allow the connection in `monitoring/server.yaml`.

| Alert | What it means | What to do |
|---|---|---|
| Down | no instance is reachable | read the log of the pods; a bundle that fails its checksum or its test image names the reason and stops |
| Photographs changed | recent photographs do not look like the training photographs | look at who sends what; collect labels and run `python -m potato_leaf.monitor --log ... --labels ...`; retrain if the new kind is here to stay |
| Failing | errors while predicting or while writing the log | read the log; answers continue when only the log fails |
| Busy | more than 1% of the photographs are refused | add pods |
| Slow | one answer in twenty takes longer than a second | add pods or processor time |

Every pod follows the photographs that it receives itself, so two pods together need about twice as many for an alarm as one. A change of the photographs is not proof of a loss of accuracy. Only labels show that, and the monitor tests them against the promised 95%.

The service also counts how often the SVM, the MLP and the random forest give another label than the answer, as `potato_leaf_disagreements_total`. There is no alert on it. A share that rises tells the operator which photographs to look at, and it shows on real traffic how the candidates compare before one of them is proposed.

## When things break

| What breaks | What happens |
|---|---|
| A file of the model is damaged | the service refuses to start, and Kubernetes keeps the old pods [`check_kubernetes.py`] |
| A library or processor changes the model's answers | the answer to a drawn test image differs from the stored one, and the service refuses to start [`test_service.py`] |
| The registry is locked, damaged, cut short or unreachable | the release command stops with exit code 2 and the service continues [`test_release.py`] |
| The disk fails during a release | the history holds the whole decision or none of it [`test_release.py`] |
| More requests arrive than can be handled | a photograph waits for at most a second and is then refused with status 503 and a time to try again [`test_service.py`, `benchmark.py`] |
| An upload is cut off, is no photograph, is too large or is a long thin strip | status 400; size and shape are checked before the pixels are decoded [`test_service.py`] |
| The service stops while the web app runs | the web app says that the service cannot be reached and answers again when it is back [`test_app.py`] |
| The log cannot be written | the answer is given and the failure is counted [`test_service.py`] |
| A prediction hangs for 30 seconds | the health check fails, and Kubernetes restarts the pod [`test_service.py`] |
| A pod is killed without warning | the other pod answers; requests in flight are lost and should be repeated [`check_kubernetes.py`] |
| Prometheus or MLflow stops | the service and the releases continue, since neither needs them; both keep their records on a volume [`check_kubernetes.py` for MLflow] |
| The log has a line of another form | the monitor stops with exit code 2 and gives no verdict [`test_monitor.py`] |
