# Measured performance and behaviour under faults

This page reports the latency, the capacity and the memory of the prediction service and its behaviour when a part of the system fails. All values are measurements of one machine, which the next section describes. They are stored in `results/benchmark.json` and `results/kubernetes.json`, and a test compares every table of this page with these files. Another processor leads to other values, so the tables describe the order of magnitude and the shape of the response to load, and they are no promise for another installation.

## 1. Method

**Hardware and software.** The measurements were made on a hosted machine of GitHub with 4 virtual processors of the type Intel(R) Xeon(R) 6973P-C and 15.6 GB of memory, under Ubuntu 26.04.1 LTS with the kernel 7.0.0-1024-azure and Docker 29.4.2. The service ran in the container image of the release with the limits of `k8s/api.yaml`, which are 2 processors and 1,536 MB. The clients ran on the other two processors of the same machine, so the times contain no network. The commit was `e53678723ac2`, which has the identifier `d4fa4f1f77dd` since 2 January 2027 (Section 15 of the [report](research/report.md)).

**Workload.** Three sets of photographs were sent to the address `/predict`, each on a new connection. The first consists of 16 PlantVillage photographs of 256 by 256 pixels and 18 kB on average. The second consists of four of them, enlarged to 12 megapixels. The third contains the largest files that the service accepts, which are progressive JPEG files with four colour channels and 50 megapixels, and WebP and PNG files with 16 megapixels. An answer requires the decoding, the network, four classifiers, the novelty test, the monitor and the record in the log.

**Two forms of load.** A closed-loop client sends the next photograph when it has received the previous answer. This measures the capacity. It underestimates the waiting time of independent users, because a slow service receives fewer requests (Schroeder, Wierman and Harchol-Balter, 2006). In the second form, requests arrive at the times of a Poisson process whatever the service does, and the latency is counted from the planned time of the request. The clients kept this plan with a delay of at most 0.2 ms for 99% of the requests.

**Repetition.** For photographs of 256 pixels and 12 megapixels, each number of clients was applied three times for ten seconds. The table contains the medians of the three values and the sums of the counts, and the result file also contains the smallest and the largest value. The largest files were sent once for 15 seconds, and each rate of the Poisson process was applied for 30 seconds. The percentiles refer to answered requests. The peak memory is the largest value that the control group of the container reported, which includes the files that it holds in memory.

The command is `python tests/benchmark.py IMAGE`, and the workflow Measure executes it on a machine of GitHub.

## 2. Start

In 20 starts, the health check succeeded after a median of 1.12 seconds and at most 2.83 seconds. During this time the service verifies the checksums of the model and its prediction for a reference image. The first answer after a start took 52 ms, compared with 10 ms for later ones.

## 3. Latency, capacity and memory

| Photographs | Clients | Answers per second | Median (ms) | 95% (ms) | 99% (ms) | Answered | Refused, 503 | Other errors | Peak memory (MB) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 256 pixels | 1 | 102.4 | 10 | 11 | 12 | 3,073 | 0 | 0 | 138 |
| 256 pixels | 2 | 131.2 | 15 | 18 | 19 | 3,908 | 0 | 0 | 141 |
| 256 pixels | 4 | 136.2 | 29 | 44 | 56 | 4,051 | 0 | 0 | 145 |
| 256 pixels | 8 | 138.2 | 57 | 99 | 116 | 4,171 | 0 | 0 | 148 |
| 256 pixels | 16 | 143.3 | 110 | 209 | 301 | 4,341 | 0 | 0 | 150 |
| 256 pixels | 32 | 141.9 | 220 | 354 | 445 | 4,281 | 0 | 0 | 154 |
| 256 pixels | 64 | 141.3 | 444 | 597 | 690 | 4,401 | 0 | 0 | 158 |
| 12 megapixels | 1 | 19.9 | 50 | 56 | 58 | 595 | 0 | 0 | 145 |
| 12 megapixels | 8 | 26.9 | 292 | 324 | 427 | 827 | 0 | 0 | 173 |
| 12 megapixels | 64 | 24.9 | 1,034 | 1,129 | 1,172 | 825 | 1,045 | 0 | 189 |
| largest accepted | 1 | 2.5 | 362 | 643 | 657 | 37 | 0 | 0 | 916 |
| largest accepted | 16 | 3.4 | 1,394 | 2,052 | 2,089 | 55 | 150 | 0 | 994 |
| largest accepted | 64 | 2.4 | 1,654 | 2,648 | 2,915 | 40 | 742 | 0 | 1,038 |

Two photographs are processed at the same time, one on each processor. Two clients therefore reach 92% of the largest throughput, which is 143 answers per second, and further clients mostly wait. With one client, 95% of the answers arrived within 11 ms. Photographs with 12 megapixels require 5 times as long, and most of this time is spent on decoding. The largest accepted files led to a peak of 1,038 MB, which is below the limit of 1,536 MB of the container. No request was lost or answered with an error other than the refusal under load.

## 4. Independent arrivals and overload

| Share of the capacity | Sent per second | Answers per second | Median (ms) | 95% (ms) | 99% (ms) | Answered | Refused, 503 | Other errors |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 25% | 34.9 | 34.9 | 12 | 21 | 32 | 1,046 | 0 | 0 |
| 50% | 70.7 | 70.7 | 16 | 39 | 70 | 2,120 | 0 | 0 |
| 75% | 105.9 | 105.9 | 22 | 76 | 108 | 3,178 | 0 | 0 |
| 90% | 126.3 | 126.3 | 66 | 240 | 331 | 3,790 | 0 | 0 |
| 120% | 169.5 | 133.4 | 950 | 1,017 | 1,023 | 4,002 | 1,082 | 0 |
| 200% | 289.5 | 121.4 | 1,012 | 1,026 | 1,032 | 3,643 | 5,042 | 0 |

Up to three quarters of the capacity, 99% of the requests were answered within 108 ms. Above the capacity, a request waits for at most one second and is then refused with the status 503 and a retry interval. The latency of the answered requests consequently remained near one second when twice the capacity arrived, and 5,042 of 8,685 requests were refused. The service then answered 121 requests per second, 85% of its capacity, because refusals also require processor time. The health check on the administrative port was answered within 22 ms at every load, so Kubernetes does not restart a service that is only busy. After the end of the overload, the first request was answered without delay.

## 5. Constant load

For 15 minutes, 86 photographs per second arrived, which is 60% of the capacity. All 77,457 requests were answered. The median latency of each minute lay between 16 and 18 ms without a trend, the 99th percentile between 58 and 87 ms, and the resident memory of the process changed by 0.1 MB.

## 6. Faults of one service

| Fault | Observation |
|---|---|
| 64 clients send a part of a photograph and stop | with a time limit of 10 seconds for an upload, another client received its first answer after 12.1 seconds and the following ones in 9 ms; the health check was answered within 2 ms |
| every write to the log fails | 500 of 500 photographs were answered, and 500 failures were counted |
| SIGTERM under load from 8 clients | the service ended after 0.49 seconds, and 0 requests that were sent before the signal were lost |
| SIGKILL under load from 8 clients | the service ended at once, and 5 requests that were sent before the signal were lost |
| restart during a change of the population | the monitor lost its evidence of 0.6626, and the alarm followed after 17 instead of 9 photographs; the command `potato_leaf.monitor` on the combined logs raised it after 9 |

The first and the last row describe limits of the design. Clients that stop sending occupy connections until the time limit ends, which is 60 seconds in the delivered configuration. The evidence of the monitor is held in the memory of one process, so a restart delays an alarm, and the log is the complete record.

## 7. Faults in a cluster

`tests/check_kubernetes.py` deploys the manifests of `k8s/` in a cluster with one node on the same type of machine. One client sends photographs without interruption, each on a new connection, while one event after the other occurs.

| Event | Seconds | Answered | Failed | Longest time without an answer (s) |
| --- | --- | --- | --- | --- |
| none | 5 | 255 | 0 | 0.03 |
| rolling update to another model | 16 | 598 | 0 | 0.08 |
| update to a model with one changed bit | 31 | 1,089 | 0 | 0.04 |
| rollback | 0 | 98 | 0 | 0.05 |
| Prometheus and MLflow stopped | 5 | 250 | 0 | 0.05 |
| 5 pods terminated without notice | 15 | 550 | 0 | 0.09 |

No request failed in any of the events. The damaged model was never served, because its service verifies the checksums before it becomes ready. A terminated pod was replaced and ready after 2.8 to 3.1 seconds, while the second replica answered. The longest interval between two answers was 0.09 seconds. In an [earlier trial](https://github.com/SaadQacif/Saad-MLOps-Project/actions/runs/53221447694) with the same service code, one answer arrived 1.1 seconds after the previous one while Prometheus and MLflow were stopped. This interval is consistent with the repetition of a lost packet by the operating system, which occurs after one second. It did not recur, and its cause was not determined. The alert for a change of the photographs was raised 19 seconds after the first image from the web and not before, compared with 11 seconds in the earlier trial, and the records of MLflow agreed with the registry after the replacement of its pod.

## 8. Scope

The measurements do not include a network, transport encryption, several nodes or a shared load balancer. They were made on virtual processors whose speed other users of the same hardware can influence. In the earlier trial of Section 7, a machine with the same type of processor reached 131 answers per second. A request in progress is lost if its pod is terminated without notice, and the number of such requests is random, so zero failures in one trial are no guarantee. The capacity of an installation has to be measured on its own hardware with the same command.

## Reference

B. Schroeder, A. Wierman and M. Harchol-Balter, Open versus closed: a cautionary tale, *USENIX Symposium on Networked Systems Design and Implementation*, 2006.
