# Running the service

This page covers what an operator needs: how a model reaches users, how to go back, what the alerts mean, and how the service behaves when something breaks. Each behaviour described here is exercised by a test, named in brackets.

## From a trained model to a running service

```bash
dvc repro                                  # train and evaluate
python -m potato_leaf.release propose      # compare with the served model and release or reject
docker compose up --build                  # build and start the released model
```

The second command writes the identifier of the served model to `.env`. Compose builds the images from the copy in the registry and tags them with that identifier, so the tag of a running container names its model. The images install the exact packages of `uv.lock`, whose checksums are compared, on a base image named by its digest.

On Kubernetes the same tag goes into `k8s/kustomization.yaml`, and `kubectl apply -k k8s` rolls it out. The same command starts the web app, Prometheus and MLflow. The images have to be in a registry that the cluster can read, and `images` in the same file takes its address. Two pods of the service answer requests, and an old pod stops only when a new one has answered its health check for five seconds. The pods run without root, on a read-only disk, without a service account, and a network policy forbids them to open connections. The cluster must have a network plugin that enforces such policies.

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

The service has no encryption of its own. Outside a private network it belongs behind a proxy that provides HTTPS and limits the number of requests from one address, and the token should be set.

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

## When things break

| What breaks | What happens |
|---|---|
| A file of the model is damaged | the service refuses to start, and Kubernetes keeps the old pods [`check_kubernetes.py`] |
| A library or processor changes the model's answers | the answer to a drawn test image differs from the stored one, and the service refuses to start [`test_service.py`] |
| The registry is locked, damaged or unreachable | the release command stops with exit code 2 and the service continues [`test_release.py`] |
| The disk fails during a release | the history holds the whole decision or none of it [`test_release.py`] |
| More requests arrive than can be handled | a photograph waits for at most a second and is then refused with status 503 and a time to try again [`test_service.py`, `benchmark.py`] |
| An upload is cut off, is no photograph, or has more than 50 megapixels | status 400, before its pixels are decoded [`test_service.py`] |
| The log cannot be written | the answer is given and the failure is counted [`test_service.py`] |
| A prediction hangs for 30 seconds | the health check fails, and Kubernetes restarts the pod [`test_service.py`] |
| A pod is killed without warning | the other pod answers; requests in flight are lost and should be repeated [`check_kubernetes.py`] |
| Prometheus or MLflow stops | the service and the releases continue, since neither needs them; both keep their records on a volume [`check_kubernetes.py` for MLflow] |
| The log has a line of another form | the monitor stops with exit code 2 and gives no verdict [`test_monitor.py`] |
