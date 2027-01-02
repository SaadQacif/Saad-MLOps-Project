# Security, integrity and authenticity

This document states which attacks and errors the project considers, which mechanism addresses each of them, and what remains. It distinguishes two properties. Integrity means that a record or a file has not changed since it was written. Authenticity means that a known person or a known workflow produced it. A checksum provides the first property only, because anybody who changes a file can compute its new checksum.

## 1. Assets and assumptions

The assets are the decision which model is served, the evidence for this decision, the released files and images, the photographs that users send, and the availability of the service. The registry is a directory with a history file, the stored models and the stored evidence. Persons with write access to the repository or to this directory can delete it. The mechanisms below make a false record detectable and do not prevent the destruction of a true one. The private keys of the approvers, the account at GitHub and the cluster are assumed to be under the control of their owners.

## 2. Integrity of records and files

Every event in the history contains the SHA-256 checksum of the previous event, so a changed, inserted or removed event in the middle of the history invalidates all later ones. A second file, the checkpoint, contains the last position and its checksum. The name of a model is a checksum of its description, which lists the checksums of all of its files. Evidence is stored under the checksum of its content with unrounded numbers, and every later command loads the evidence of the served release, recomputes its name and repeats the decision. The declaration contains the checksums of the candidates, the manifest, the limits and the review. The service compares the checksum of every file with the description of the model and the model with the name for which the image was built, and terminates if one of them differs.

These mechanisms detect errors of storage and inconsistent manipulation. A person with write access to the registry who recomputes all checksums would pass every one of them.

## 3. Authenticity of decisions about the field

Every event that concerns photographs from farms therefore carries the signature of a person. These events are the draw of the sample for the experts, the declaration of the candidates with the review, the release or the rejection, and the withdrawal. The signature is made by OpenSSH with the program `ssh-keygen -Y sign`, which Git also uses for signed commits. It covers the complete event including the checksum of the previous one, and it is bound to the namespace `potato-leaf-registry`, so a signature for another purpose is not valid here. Every command of the registry verifies all signatures again. An event without a signature, with the signature of a person who is not listed, with a signature of another event or with a changed name is refused, and so is the complete history that contains it.

The file `research/approvers` lists the public keys in the format `allowed_signers` of OpenSSH. It is part of the repository, and its changes are reviewed like changes of the code. The repository lists no person, so no decision about the field can be recorded in its present state. A person becomes an approver in two steps.

```bash
ssh-keygen -t ed25519 -f ~/.ssh/potato-leaf -C NAME
echo "NAME namespaces=\"potato-leaf-registry\",valid-after=\"20270101\" $(cut -d' ' -f1,2 ~/.ssh/potato-leaf.pub)" >> research/approvers
```

The option `valid-before` ends the validity of a key and keeps the decisions that were signed earlier, because a signature is verified at the time of its event. The time is stated by the signer. The registry therefore refuses an event that is older than the one before it or that lies in the future, so an expired key cannot sign behind a later decision. A key that is known to be compromised should be removed completely, which invalidates all of its decisions.

Decisions that concern the laboratory carry no signature, because continuous integration repeats them from the original photographs for every change.

The answers of the experts are protected by the signature of the approver, whose declaration contains the checksum of the review. The experts do not sign themselves. The registry verifies that the answers refer to the photographs that it has drawn, that at least three names answered each of them, and that the criteria are satisfied. It cannot verify that the named persons gave these answers. The approver is responsible for this statement and keeps the original forms.

## 4. Authenticity of releases

The workflow Release signs a provenance attestation for every file and every container image. The signature is made with a certificate that Sigstore issues to the workflow for a few minutes, so no private key exists that could be lost. The attestation states the repository, the workflow, the commit and the checksum of the file, and it is recorded in a public transparency log. It is verified with the command

```bash
gh attestation verify FILE --repo SaadQacif/Saad-MLOps-Project
```

An attestation shows that the workflow of this repository produced the file from a certain commit. It does not show that the commit is correct. The packages of the images are installed from `uv.lock` with their checksums, the base image and all further images are identified by their digests, and the actions of the workflows are identified by commits. Each change triggers a comparison of the locked packages with the public list of vulnerabilities. One vulnerability of Pillow without a corrected version is excluded from this check, because it concerns a function that the project does not use.

## 5. Interfaces of the service

The service has two ports. The public port offers the prediction and a health check. The administrative port offers the health check and the metrics and nothing else. It is a separate application without the address for predictions, and it has its own threads, so it answers while the public port is saturated. In Kubernetes only Prometheus and the node can reach it, and Docker Compose publishes it on the local machine only.

| Limit | Value | Purpose |
|---|---|---|
| Size of a request | 15 MB | memory |
| Dimensions of an image | 50 megapixels for JPEG, 16 megapixels for PNG and WebP, aspect ratio 8 | memory, verified before the pixels are decoded |
| Simultaneous predictions | 2 | memory and processor |
| Time in the queue | 1 second in total, then status 503 | latency under overload |
| Time for a complete request | 60 seconds, `POTATO_LEAF_UPLOAD_SECONDS` | clients that stop sending |
| Time for the rest of a refused upload and for the end of a connection | 0.5 seconds | clients that do not close their connection |
| Connections of the administrative port | 64, each closed after 5 seconds of silence | availability of the probes |

The token `POTATO_LEAF_TOKEN` protects the addresses for predictions and is compared in constant time. It is one shared secret and does not distinguish users. The service has no transport encryption, no limit for the rate of a single client and no user accounts. Outside a private network these functions belong to a reverse proxy in front of it. A client that opens many connections and sends slowly can still reduce the capacity for the time limit of the table, and only a limit for each address at the proxy prevents this.

Uploaded photographs are processed in memory and never stored. The log contains the outputs of the model, the time and a random identifier. An image is decoded by Pillow with the formats JPEG, PNG and WebP only. The models are stored as NumPy arrays and as an ONNX graph and are loaded without the execution of code.

## 6. Kubernetes

The containers run as an unprivileged user with a read-only file system, without capabilities and without a token of a service account. The network policy of the inference service permits connections to the public port, permits connections to the administrative port from Prometheus only, and permits no outgoing connection. The web application can reach the name server and the inference service, Prometheus can reach the name server and the service, and MLflow accepts no connection from other pods. The policies are effective only with a network plugin that enforces them, which the test in the cluster verifies for the outgoing connections.

## 7. Threats, mechanisms and tests

| Threat | Mechanism | Test |
|---|---|---|
| Changed or removed event in the history | chain of checksums and checkpoint | `test_release.py`, `test_field.py` |
| Consistently recomputed history with a false release for the field | signature of an approver | `test_field.py` |
| Signature copied from another event, by another person or for another purpose | signature of the complete event, list of approvers, namespace | `test_field.py` |
| Evidence of another model, altered or incomplete evidence | identifier from the content, repeated decision | `test_field.py` |
| Selection of easy photographs for the experts | random draw by the registry after the manifest is stored | `test_field.py` |
| Repetition of a review or of an evaluation until it succeeds | first complete review decides, one evaluation for each candidate | `test_field.py` |
| Damaged or exchanged model in the service | checksums at startup, reference prediction | `test_service.py`, `check_kubernetes.py` |
| Prediction through the administrative port | separate application | `test_server.py` |
| Clients that stall an upload or keep a connection open | time limits of Section 5 | `test_server.py` |
| More requests than the capacity | limited queue | `test_server.py`, `benchmark.py` |
| Image that decodes to an extreme size | limits before decoding | `test_service.py` |

## 8. Remaining risks

A person with write access can delete the latest events together with the checkpoint, and a reader without an external copy cannot notice it. The attested archive of a release contains the history at that time and supplies such a copy, and MLflow stores every decision in a second place. An approver can sign a false statement, and the signature then identifies this person. The registry is a local directory, and its lock protects only processes that use the same file system. The project has not been examined by an external security specialist.
