# Measured performance and behaviour under faults

This page reports the latency, the capacity and the memory of the prediction service and its behaviour when a part of the system fails. All values are measurements of one machine, which the next section describes. They are stored in `results/benchmark.json` and `results/kubernetes.json`, and a test compares every table of this page with these files. Another processor leads to other values, so the tables describe the order of magnitude and the shape of the response to load, and they are no promise for another installation.

## 1. Method

**Hardware and software.** The measurements were made on a hosted machine of GitHub with 4 virtual processors of the type Intel(R) Xeon(R) 6973P-C and 15.6 GB of memory, under Ubuntu 26.04.1 LTS with the kernel 7.0.0-1024-azure and Docker 29.4.2. The service ran in the container image of the release with the limits of `k8s/api.yaml`, which are 2 processors and 1,536 MB. The clients ran on the other two processors of the same machine, so the times contain no network. The commit was `76a76ef79d78`.

**Workload.** Three sets of photographs were sent to the address `/predict`, each on a new connection. The first consists of 16 PlantVillage photographs of 256 by 256 pixels and 18 kB on average. The second consists of four of them, enlarged to 12 megapixels. The third contains the largest files that the service accepts, which are progressive JPEG files with four colour channels and 50 megapixels, and WebP and PNG files with 16 megapixels. An answer requires the decoding, the network, four classifiers, the novelty test, the monitor and the record in the log.

**Two forms of load.** A closed-loop client sends the next photograph when it has received the previous answer. This measures the capacity. It underestimates the waiting time of independent users, because a slow service receives fewer requests (Schroeder, Wierman and Harchol-Balter, 2006). In the second form, requests arrive at the times of a Poisson process whatever the service does, and the latency is counted from the planned time of the request. The clients kept this plan with a delay of at most 0.3 ms for 99% of the requests.

**Repetition.** For photographs of 256 pixels and 12 megapixels, each number of clients was applied three times for ten seconds. The table contains the medians of the three values and the sums of the counts, and the result file also contains the smallest and the largest value. The largest files were sent once for 15 seconds, and each rate of the Poisson process was applied for 30 seconds. The percentiles refer to answered requests. The peak memory is the largest value that the control group of the container reported, which includes the files that it holds in memory.

The command is `python tests/benchmark.py IMAGE`, and the workflow Measure executes it on a machine of GitHub.

## 2. Start

In 20 starts, the health check succeeded after a median of 1.19 seconds and at most 2.89 seconds. During this time the service verifies the checksums of the model and its prediction for a reference image. The first answer after a start took 56 ms, compared with 10 ms for later ones.

## 3. Latency, capacity and memory

| Photographs | Clients | Answers per second | Median (ms) | 95% (ms) | 99% (ms) | Answered | Refused, 503 | Other errors | Peak memory (MB) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 256 pixels | 1 | 102.6 | 10 | 10 | 11 | 3,069 | 0 | 0 | 138 |
| 256 pixels | 2 | 129.8 | 15 | 17 | 19 | 3,873 | 0 | 0 | 142 |
| 256 pixels | 4 | 128.2 | 31 | 45 | 54 | 3,858 | 0 | 0 | 144 |
| 256 pixels | 8 | 129.3 | 62 | 108 | 114 | 3,876 | 0 | 0 | 147 |
| 256 pixels | 16 | 130.0 | 122 | 230 | 327 | 3,936 | 0 | 0 | 149 |
| 256 pixels | 32 | 131.4 | 243 | 354 | 456 | 4,015 | 0 | 0 | 152 |
| 256 pixels | 64 | 131.0 | 486 | 603 | 705 | 4,093 | 0 | 0 | 156 |
| 12 megapixels | 1 | 18.2 | 55 | 58 | 60 | 545 | 0 | 0 | 144 |
| 12 megapixels | 8 | 25.0 | 319 | 332 | 542 | 766 | 0 | 0 | 173 |
| 12 megapixels | 64 | 23.2 | 1,045 | 1,126 | 1,146 | 766 | 1,098 | 0 | 194 |
| largest accepted | 1 | 2.4 | 387 | 649 | 654 | 36 | 0 | 0 | 901 |
| largest accepted | 16 | 2.8 | 1,558 | 2,050 | 2,256 | 46 | 155 | 0 | 1,020 |
| largest accepted | 64 | 2.0 | 2,175 | 3,249 | 3,435 | 33 | 753 | 0 | 1,053 |

Two photographs are processed at the same time, one on each processor. Two clients therefore reach 99% of the largest throughput, which is 131 answers per second, and further clients only wait. With one client, 95% of the answers arrived within 10 ms. Photographs with 12 megapixels require 6 times as long, and most of this time is spent on decoding. The largest accepted files led to a peak of 1,053 MB, which is below the limit of 1,536 MB of the container. No request was lost or answered with an error other than the refusal under load.

## 4. Independent arrivals and overload

| Share of the capacity | Sent per second | Answers per second | Median (ms) | 95% (ms) | 99% (ms) | Answered | Refused, 503 | Other errors |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 25% | 31.7 | 31.7 | 13 | 22 | 31 | 951 | 0 | 0 |
| 50% | 64.8 | 64.8 | 17 | 36 | 46 | 1,944 | 0 | 0 |
| 75% | 96.7 | 96.7 | 23 | 72 | 97 | 2,900 | 0 | 0 |
| 90% | 115.6 | 115.6 | 50 | 203 | 313 | 3,467 | 0 | 0 |
| 120% | 155.0 | 131.6 | 916 | 1,010 | 1,021 | 3,948 | 701 | 0 |
| 200% | 265.2 | 111.7 | 1,013 | 1,029 | 1,034 | 3,350 | 4,605 | 0 |

Up to three quarters of the capacity, 99% of the requests were answered within 97 ms. Above the capacity, a request waits for at most one second and is then refused with the status 503 and a retry interval. The latency of the answered requests consequently remained near one second when twice the capacity arrived, and 4,605 of 7,955 requests were refused. The service then answered 112 requests per second, 85% of its capacity, because refusals also require processor time. The health check on the administrative port was answered within 16 ms at every load, so Kubernetes does not restart a service that is only busy. After the end of the overload, the first request was answered without delay.

## 5. Constant load

For 15 minutes, 79 photographs per second arrived, which is 60% of the capacity. All 71,197 requests were answered. The median latency of each minute lay between 17 and 19 ms without a trend, the 99th percentile between 56 and 129 ms, and the resident memory of the process changed by 0.1 MB.

## 6. Faults of one service

| Fault | Observation |
|---|---|
| 64 clients send a part of a photograph and stop | with a time limit of 10 seconds for an upload, another client received its first answer after 12.1 seconds and the following ones in 10 ms; the health check was answered within 2 ms |
| every write to the log fails | 500 of 500 photographs were answered, and 500 failures were counted |
| SIGTERM under load from 8 clients | the service ended after 0.49 seconds, and 0 requests that were sent before the signal were lost |
| SIGKILL under load from 8 clients | the service ended at once, and 5 requests that were sent before the signal were lost |
| restart during a change of the population | the monitor lost its evidence of 0.6626, and the alarm followed after 17 instead of 9 photographs; the command `potato_leaf.monitor` on the combined logs raised it after 9 |

The first and the last row describe limits of the design. Clients that stop sending occupy connections until the time limit ends, which is 60 seconds in the delivered configuration. The evidence of the monitor is held in the memory of one process, so a restart delays an alarm, and the log is the complete record.

## 7. Faults in a cluster

`tests/check_kubernetes.py` deploys the manifests of `k8s/` in a cluster with one node on the same type of machine. One client sends photographs without interruption, each on a new connection, while one event after the other occurs.

| Event | Seconds | Answered | Failed | Longest time without an answer (s) |
| --- | --- | --- | --- | --- |
| none | 5 | 240 | 0 | 0.04 |
| rolling update to another model | 15 | 519 | 0 | 0.09 |
| update to a model with one changed bit | 31 | 996 | 0 | 0.11 |
| rollback | 0 | 92 | 0 | 0.06 |
| Prometheus and MLflow stopped | 5 | 200 | 0 | 1.08 |
| 5 pods terminated without notice | 16 | 481 | 0 | 0.11 |

No request failed in any of the events. The damaged model was never served, because its service verifies the checksums before it becomes ready. A terminated pod was replaced and ready after 2.9 to 3.5 seconds, while the second replica answered. When Prometheus and MLflow were stopped, one answer arrived 1.1 seconds after the previous one. This interval is consistent with the repetition of a lost packet by the operating system, which occurs after one second. It was observed once, and its cause was not determined. The alert for a change of the photographs was raised 11 seconds after the first image from the web and not before, and the records of MLflow agreed with the registry after the replacement of its pod.

## 8. Scope

The measurements do not include a network, transport encryption, several nodes or a shared load balancer. They were made on virtual processors whose speed other users of the same hardware can influence. A request in progress is lost if its pod is terminated without notice, and the number of such requests is random, so zero failures in one trial are no guarantee. The capacity of an installation has to be measured on its own hardware with the same command.

## Reference

B. Schroeder, A. Wierman and M. Harchol-Balter, Open versus closed: a cautionary tale, *USENIX Symposium on Networked Systems Design and Implementation*, 2006.
