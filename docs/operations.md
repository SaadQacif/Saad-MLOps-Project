# Operations

This page describes the deployment of a model, the promotion of a release, rollback, alerting and the behaviour of the service under faults. Each behaviour is verified by an automated test, whose file is given in brackets. The [measured performance](performance.md) and the [security measures](security.md) are described separately.

## Build and deployment

```bash
dvc repro                                  # training and evaluation
python -m potato_leaf.release propose      # promotion decision against the served model
docker compose up --build                  # build and start the released model
```

The second command writes the identifier of the served model and its scope to `.env`, and the record of its release to `registry/served.json`. Docker Compose builds the service image from the copy of the model in the registry, adds this record and tags the image with the identifier. At startup the container verifies that the identifier matches the model it contains and terminates otherwise. The identifier is a checksum of the model content and depends on every stored value. Training on a different processor architecture may therefore produce a different identifier, while continuous integration verifies that the evaluation results agree. The scope is `laboratory` unless the registry has released the model for photographs from farms. With the scope `field` the service reads the record of the release, compares it with its model, and terminates if the record does not permit this use. Setting `POTATO_LEAF_SCOPE=field` by hand is therefore without effect for a model that lacks the [external evidence](research/promotion.md). [`tests/test_field.py`, `.github/workflows/test.yml`] The web application does not contain a model and obtains every prediction from the service, so the logs, the metrics and the monitor include all requests. The images install the exact package versions of `uv.lock`, whose checksums are verified, on a base image that is identified by its digest.

For Kubernetes, the identifier is entered in `k8s/kustomization.yaml`, and `kubectl apply -k k8s` deploys the inference service, the web application, Prometheus and MLflow. The images must be available in a registry that is accessible to the cluster, whose address is set under `images` in the same file. Two replicas of the inference service process requests. During an update, a pod is terminated only after its replacement has passed its health check for five seconds. The pods run without root privileges, with a read-only file system and without a service account. Network policies prevent the inference service from opening connections and restrict the web application to name resolution and the inference service. Kubernetes always permits traffic between a pod and its node. The policies require a network plugin that enforces them.

## Public release

The workflow Release is started manually under Actions and repeats all tests on the selected commit. It then publishes the tested images and the tested model, together with checksums and a file `kubernetes.yaml` in which every image is identified by its digest. The release also contains an archive of the research evidence: the manifests of the photographs, the settings, the stored predictions, all results, the evidence of the evaluated bundles and the record of the repeated execution. Artifacts of a workflow are deleted after a limited time, and the files of a release are kept. GitHub signs a provenance attestation for the images and for every file, which records the workflow and the commit, and `gh attestation verify` verifies it. The version is defined in `pyproject.toml`, from which the package reads it, and an existing version is not overwritten. All actions used by the workflows are pinned to a commit.

The demonstration at https://saadqacif.github.io/Saad-MLOps-Project/ executes the released model in the browser of the visitor. Continuous integration generates it with `python -m potato_leaf.page`, compares its predictions in Chrome with those of the service, and publishes it after all other tests have passed. It has no server component and does not transmit images. The function Explain computes an occlusion sensitivity map. It replaces one square of the image at a time by the mean colour and displays the resulting decrease in the log odds of the predicted class.

## Answers without a diagnosis

The service gives a diagnosis if the novelty test accepts the image and, in the scope `field`, the probability of the most likely class reaches the threshold of the release. Otherwise the answer has `answered` equal to `false`, states the reason in `withheld` as `unfamiliar` or `unsure`, and contains neither a class nor a probability of any classifier. A client cannot display a prediction that the release does not support. The web application, the demonstration and the model in MLflow behave in the same way. [`tests/test_service.py`, `tests/test_app.py`, `web/browser.mjs`, `tests/test_track.py`]

For research, the service can offer a second address. With `POTATO_LEAF_DIAGNOSTICS=1`, a request to `/diagnostics` returns the same answer and the outputs of all classifiers in a separate object. The address does not exist without this setting, which no configuration in this repository activates. The log of the service contains the outputs in every case, because the operator needs them to measure the accuracy after labels have been collected. Access to the log has to be restricted accordingly.

## Rollback

The command `python -m potato_leaf.release rollback --reason "..."` restores the previously served model and withdraws the current one permanently. The images are then built and deployed as described above. For an immediate rollback, `kubectl rollout undo deployment/potato-leaf-api -n potato-leaf` restores the previous pods, and the registry is updated afterwards. [`tests/test_release.py`, `tests/check_kubernetes.py`]

## Configuration

| Variable | Definition | Value in the container |
|---|---|---|
| `POTATO_LEAF_LOG` | file for one record per prediction, or `-` for standard output | a volume in Compose, `-` in Kubernetes |
| `POTATO_LEAF_TOKEN` | bearer token required by `/predict` and `/diagnostics`, if set | unset |
| `POTATO_LEAF_SLOTS` | number of images processed concurrently | 2 |
| `POTATO_LEAF_THREADS` | processor threads per image | 1 |
| `POTATO_LEAF_ADMIN_PORT` | second port, which offers `/health` and `/metrics` and no other address | 9000 |
| `POTATO_LEAF_UPLOAD_SECONDS` | time in which a client has to send its complete request | 60 |
| `POTATO_LEAF_MODEL` | identifier of the only model that the service accepts | the model for which the image was built |
| `POTATO_LEAF_SCOPE` | `laboratory`, or `field` for photographs from farms | the scope in `.env` in Compose, `laboratory` in Kubernetes |
| `POTATO_LEAF_DIAGNOSTICS` | `1` adds the address `/diagnostics` for research | unset |
| `POTATO_LEAF_API` | address of the inference service, for the web application | `http://api:8000` in Compose, `http://potato-leaf-api` in Kubernetes |

The service does not provide transport encryption. Outside a private network it should be deployed behind a reverse proxy that provides HTTPS and limits the request rate, and the token should be set. The web application reads the same token and includes it in its requests.

## Memory requirements

The memory limit is derived from the largest accepted inputs. The dimensions of an image are validated before its pixels are decoded. JPEG images are limited to 50 megapixels, PNG and WebP images to 16 megapixels, and the aspect ratio to 8. Only the central square is resampled, so no intermediate image exceeds the size of the input. Decoding requires at most 400 MB for a progressive JPEG with four colour channels and 250 MB for a WebP image. Two concurrent images require 800 MB, the process itself about 150 MB, and sixteen pending uploads of 15 MB, which are stored in memory under `/tmp`, another 240 MB. The total is approximately 1,200 MB, and the limit of the container is 1,536 MB.

This calculation assumes that the memory of an image is released after its prediction. By default the C library retains large blocks for each thread. The image therefore sets `MALLOC_MMAP_THRESHOLD_`, so that blocks above 1 MB are returned to the operating system. In a load test with the most expensive inputs, the memory of the container remained below the limit, as the [measurements](performance.md) show. [`benchmark.py`, `test_service.py`]

## Alerts

Prometheus is included in the Docker Compose configuration on port 9090 and in the Kubernetes deployment, where `kubectl port-forward -n potato-leaf deployment/potato-leaf-prometheus 9090` provides access. It collects the metrics of every instance four times per minute. The alerting rules are defined in `monitoring/alerts.yaml` and tested with `promtool test rules monitoring/alerts_test.yaml`. Alerts are displayed by the Prometheus server. Notifications require the address of an Alertmanager in `monitoring/prometheus.yml` and a corresponding network permission in `monitoring/server.yaml`.

| Alert | Condition | Response |
|---|---|---|
| Down | no instance is reachable | inspect the logs of the pods; a model that fails its checksum or its reference prediction reports the reason and terminates |
| Photographs changed | the sequential test has detected a distribution shift | determine the origin of the images; collect labels and run `python -m potato_leaf.monitor --log ... --labels ...`; retrain if the shift is persistent |
| Failing | errors during prediction or logging | inspect the logs; predictions continue if only logging fails |
| Busy | more than 1% of the requests are rejected because of load | increase the number of replicas |
| Slow | the 95th percentile of the latency exceeds one second | increase the number of replicas or the processor limit |

Each replica monitors only the images that it receives. The bound on false alarms holds for the traffic of the complete system, while the detection delay in images of the system increases approximately in proportion to the number of replicas and a restart discards the evidence of a replica. Many images of the same plant violate the assumptions of the test and can cause an alarm by themselves. [statistics.md](statistics.md) proves these statements and describes the analysis of the combined logs. A detected shift does not imply a decrease in accuracy. The accuracy can be assessed only with labels, for which the monitor tests the hypothesis that the accuracy of the diagnoses is at least 95%. Images without a diagnosis are counted separately and do not enter this test.

The metric `potato_leaf_disagreements_total` counts the images for which the support vector machine, the multilayer perceptron or the random forest disagrees with the served prediction. No alert is defined for it. An increase identifies images that merit inspection and provides a comparison of the candidate models on production traffic.

## Incident response and recovery

| Fault | System behaviour |
|---|---|
| Corrupted model file | the service terminates at startup, and Kubernetes retains the previous pods [`check_kubernetes.py`] |
| Numerical deviation caused by a library or processor | the prediction for a synthetic reference image differs from the stored value, and the service terminates at startup [`test_service.py`] |
| Registry locked, corrupted, truncated or unreachable | the release command terminates with exit code 2, and the service is not affected [`test_release.py`] |
| Disk failure during a release | the history contains either the complete decision or no part of it [`test_release.py`] |
| Request rate above capacity | a request waits for at most one second in total and is then rejected with status 503 and a retry interval [`test_server.py`, `test_service.py`, `benchmark.py`] |
| Clients that stop sending, or that do not close their connection | the connection ends after the time limit of an upload, or 0.5 seconds after the answer, and other clients are served again [`test_server.py`, `benchmark.py`] |
| Truncated, invalid or oversized upload, or an extreme aspect ratio | the request is rejected with status 400 or 413; the dimensions are validated before decoding [`test_service.py`] |
| Inference service unavailable while the web application is running | the web application reports the failure and resumes operation when the service is available [`test_app.py`] |
| Log not writable | the prediction is returned, and the failure is counted [`test_service.py`] |
| Prediction not completed within 30 seconds | the health check fails, and Kubernetes restarts the pod [`test_service.py`] |
| Pod terminated without notice | the other replica processes new requests; requests in progress are lost and must be repeated [`check_kubernetes.py`] |
| Prometheus or MLflow unavailable | predictions and releases are not affected; both components store their records on a volume [`check_kubernetes.py`] |
| Restart of the service during a change of the photographs | the evidence of the monitor is lost and the alarm is delayed; the same test on the combined logs is not affected [`benchmark.py`] |
| Malformed record in the prediction log | the monitor terminates with exit code 2 and does not return a result [`test_monitor.py`] |
