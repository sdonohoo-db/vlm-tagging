# Video Tagging with a VLM and a Hierarchical Taxonomy

This project shows how to turn raw industrial video into searchable, structured tags on Databricks. It uses two stages:

1. **Describe:** a vision-language model (VLM), Qwen2.5-VL served with vLLM on Ray Data, watches sampled frames from each video on Serverless GPU and writes a structured, evidence-based scene description. It reports what is visible: scene context, time-stamped observations of people, vehicles, and equipment, and visual limitations. It does not assign labels.
2. **Classify:** an LLM called through `ai_query` maps each description onto a hierarchical, multi-label taxonomy. The LLM returns strict JSON with a confidence score and supporting evidence for every label.

Keeping the two stages separate means you can change the taxonomy and reclassify without re-running GPU inference. It also lets you evaluate description quality and classification quality separately.

## Workflow

| Step | Notebook | Compute | Output table |
| --- | --- | --- | --- |
| 1 | `src/00 - Index Videos` | Serverless CPU | `video_file_reference` |
| 2 (optional) | `src/01 - Register Qwen Model` | Serverless CPU | UC model `qwen2_5_vl-32b@production` |
| 3 | `src/02 - Describe Videos` | Serverless GPU, 1x H100, Databricks AI v6 | `video_descriptions` |
| 4 | `src/03 - Classify Taxonomy Labels` | Serverless CPU | `video_taxonomy_labels` |

* **Index:** lists the MP4 files in a Unity Catalog volume and records duration, resolution, and codec metadata.
* **Register model (optional):** a one-time step that downloads Qwen2.5-VL weights from Hugging Face and registers them as a governed Unity Catalog model. Skip it if the model is already registered.
* **Describe:** samples up to 64 frames per clip at about 1 fps and runs batch VLM inference.
* **Classify:** applies the taxonomy and writes level-1, level-2, and leaf label paths, plus evidence, confidence, and review flags.

## Compute selection

Serverless GPU jobs do not attach to an interactive notebook's compute resource. Match the notebook by configuring the same accelerator class, AI environment, dependencies, and model settings on the job task:

| Interactive notebook setting | Bundle setting |
| --- | --- |
| **1xH100 Medium** | `gpu_accelerator=GPU_1xH100` |
| **1xRTX PRO 6000** | `accelerator_type=GPU_1xRTX6000` in an AI Runtime workload |
| **8xH100 Large** | `gpu_accelerator=GPU_8xH100` |
| Databricks AI environment | `gpu_base_environment=<workspace base-environment path>` |
| Additional Python packages | `environments[].spec.dependencies` |
| vLLM GPUs per model replica | `tensor_parallel` |
| vLLM quantization | `quantization` |

The job does not need an interactive compute ID, node type, Spark version, worker count, or autoscaling block. `compute.hardware_accelerator` selects the serverless GPU shape, while the job environment supplies the software stack. The GPU task ignores the job-level `performance_target` setting.

This bundle declares the tested AI Runtime environment and compute explicitly in `databricks.yml`:

```yaml
variables:
  gpu_base_environment:
    description: Databricks AI Runtime base environment
    default: workspace-base-environments/databricks_ai_v6
  gpu_accelerator:
    description: Serverless GPU accelerator
    default: GPU_1xH100
```

The job resource applies those values to the environment and GPU task:

```yaml
environments:
  - environment_key: gpu
    spec:
      base_environment: ${var.gpu_base_environment}

tasks:
  - task_key: describe_videos
    environment_key: gpu
    compute:
      hardware_accelerator: ${var.gpu_accelerator}
```

The defaults make the deployed job use Databricks AI Runtime v6 on one H100 without command-line environment or compute arguments. Override them only when the target workspace and workload require another supported environment or accelerator, for example `--var gpu_accelerator=GPU_8xH100`.

List the accelerator types currently available in the target workspace before deploying:

```bash
databricks air run -h config.compute -p <profile>
```

The [AI Runtime hardware matrix](https://docs.databricks.com/aws/en/machine-learning/ai-runtime/overview#hardware) lists the accelerator families supported by the product. The AI Runtime CLI reports the subset currently available to the target workspace. Availability depends on cloud, region, workspace enablement, preview enrollment, and capacity. As of December 2026, the documented identifiers are `GPU_1xA10`, `GPU_1xH100`, `GPU_1xRTX6000`, `GPU_8xH100`, and `GPU_8xB300`. Use only a value reported by the CLI for the target workspace. `GPU_8xB300` is an AWS Public Preview under a waitlist and is not a general Azure option.

Hardware availability and orchestration support are separate checks. A newly available accelerator can appear in `databricks air run -h config.compute` before the installed Jobs/DAB schema accepts it. With Databricks CLI 1.29.0, an RTX PRO 6000 AI Runtime workload passes workspace dry-run validation, but strict bundle validation rejects `GPU_1xRTX6000` for both scheduled notebook compute and `ai_runtime_task`. Until the bundle schema adds that enum, keep this DAB on H100 or run RTX through an AI Runtime workload YAML. Do not bypass strict bundle validation for a production job.

### Recommended configurations

| Workload | Accelerator | `tensor_parallel` | `quantization` | Guidance |
| --- | --- | ---: | --- | --- |
| Qwen2.5-VL-32B baseline | `GPU_1xH100` | `1` | `fp8` | Recommended starting point. This is the configuration validated by this project. |
| More single-GPU memory | `GPU_1xRTX6000` | `1` | `fp8` | 96 GB of GPU memory versus 80 GB on H100. Test through an AI Runtime workload YAML until DAB validation supports the SKU. Do not assume it is faster than H100 without benchmarking this workload. |
| Higher throughput over many videos | `GPU_8xH100` | `1` | `fp8` | Runs independent model replicas on separate GPUs. Startup can dominate small batches, so benchmark with representative volume before adopting it. |
| Model too large for one GPU | `GPU_8xH100` | `8` | Model-dependent | Shards one model replica across all eight GPUs. Use this for memory requirements, not as the default way to accelerate short videos. |
| Smaller VLM | `GPU_1xA10` | `1` | Model-dependent | Do not use A10 for this 32B configuration. Select a smaller model and validate memory use, output quality, and latency. |

With `tensor_parallel=1`, notebook 02 creates up to one vLLM actor per available GPU. With `tensor_parallel=8`, it creates one actor whose model is sharded across all eight GPUs. RTX PRO 6000 is a single-GPU node, so use `tensor_parallel=1`. For the four-video smoke test, 8xH100 is intentionally over-provisioned.

### Ray templates

This bundle is the Lakeflow Job version of the Ray Data and vLLM batch-inference pattern. The Databricks AI Runtime Cookbook has additional runnable workload templates:

* [Qwen3-VL-8B multimodal batch inference with Ray Data and vLLM](https://github.com/databricks-solutions/ai-runtime-cookbook/tree/main/multimodal/ray-data-batch-inference-qwen3-vl-8b-vllm)
* [Qwen2.5-7B batch inference with Ray Data and vLLM](https://github.com/databricks-solutions/ai-runtime-cookbook/tree/main/language-models/ray-data-batch-inference-qwen2.5-7b-instruct-vllm)
* [Ray Core, Data, Train, and Tune getting-started templates](https://github.com/databricks-solutions/ai-runtime-cookbook/tree/main/getting-started/ray)

The cookbook examples use `databricks air` workload YAML. This repository uses the same Ray execution pattern inside a Lakeflow Job and DAB so indexing, inference, classification, retries, and scheduling remain one workflow.

## The taxonomy

The taxonomy is defined as a Python dictionary (`TAXONOMY`) in `03 - Classify Taxonomy Labels`. The included taxonomy is an illustrative industrial example and should be replaced with the vocabulary approved for the target use case:

* **Environmental conditions:** lighting, cloudiness, precipitation, particulates
* **Site context:** loading, unloading, storage, service, and processing areas
* **Static elements:** surface type, travel-path geometry, boundaries, signage and markings, infrastructure
* **Dynamic actors:** common industrial vehicles and mobile equipment
* **People presence:** recorded as a separate observation

How the classification works:

* Every level-2 branch is returned for every video.
* A branch can have more than one leaf.
* Choosing a leaf also applies its level-1 and level-2 parents.
* When the description doesn't support a concrete leaf, the branch gets an explicit `UNDETERMINED` leaf instead of a guess.
* The notebook checks that every branch is present, that each leaf sits under the right parent, that no leaf is duplicated, and that `UNDETERMINED` never appears alongside a concrete leaf in the same branch.

To adapt the demo to another domain, edit `TAXONOMY`, the classification instructions in notebook 03, and the description prompt (`QUERY`) in notebook 02.

## Running it

The project is packaged as a Declarative Automation Bundle with one job, `vlm_tagging`, that chains the four notebooks.

### Required configuration

`databricks.yml` declares four required environment-specific variables without defaults so workspace values do not enter source control. It also declares the tested Databricks AI Runtime v6 and `GPU_1xH100` defaults:

| Variable | Required value |
| --- | --- |
| `catalog` | Unity Catalog catalog for the model and workflow tables |
| `schema` | Schema for the model and workflow tables |
| `volume` | Unity Catalog volume containing source MP4 files |
| `gpu_base_environment` | Optional runtime override. Defaults to `workspace-base-environments/databricks_ai_v6`. |
| `gpu_accelerator` | Optional compute override. Defaults to `GPU_1xH100`. |
| `llm_endpoint` | Foundation Model API endpoint used for taxonomy classification |

Supply the four required values with `--var`, target-specific values in `databricks.yml`, environment variables named `BUNDLE_VAR_<variable>`, or a gitignored local variable file. Bundle validation fails until they are set. The runtime and compute defaults can be changed directly in `databricks.yml` or overridden through the same mechanisms.

The optional `tensor_parallel` and `quantization` variables default to `1` and `fp8`. Override them only when changing the accelerator or model layout.

### Deployment

1. Authenticate the Databricks CLI and select the intended workspace profile.
2. Confirm that the catalog, schema, volume, base environment, GPU shape, and classification endpoint exist in that workspace.
3. Validate the bundle:

   ```bash
   databricks bundle validate --strict --target dev --profile <profile> \
     --var "catalog=<catalog>,schema=<schema>,volume=<volume>,llm_endpoint=<endpoint>"
   ```

4. Deploy the job with the same profile and variable values:

   ```bash
   databricks bundle deploy --target dev --profile <profile> \
     --var "catalog=<catalog>,schema=<schema>,volume=<volume>,llm_endpoint=<endpoint>"
   ```

5. Run the workflow:

   ```bash
   databricks bundle run vlm_tagging --target dev --profile <profile> \
     --var "catalog=<catalog>,schema=<schema>,volume=<volume>,llm_endpoint=<endpoint>"
   ```

To include the one-time model registration, set the `register_model` job parameter to `true` when starting the run.

Notebook 02 processes at most 5 videos by default (the `MAX_VIDEOS` widget). Set it to `0` to process all videos.

## Validation

1. Notebook 00 finds every MP4 in the volume.
2. Notebook 02 writes one non-empty description per video with `finish_reason = stop`.
3. Notebook 03 writes one label row per description, and every concrete label has evidence.
4. Before reporting accuracy, have a person review each video and record the expected labels.

Model confidence is not calibrated. Treat the labels as candidates for human review, not ground truth.

## GPU provisioning diagnostics

The first executable line in the GPU notebook writes `GPU task user code started` to the task output. If that marker is absent, the task did not reach user code.

### Current run

Inspect the GPU task run rather than only the parent run. In the job run UI, open the task and hover over **Duration** to separate **Queued**, **Waiting for resources**, **Library installation**, and **Running**.

The Jobs API exposes the current task state before notebook output exists:

```bash
databricks jobs get-run <TASK_RUN_ID> --profile <PROFILE> --output json \
  | jq '{state: .state, setup_duration, execution_duration}'
```

`PENDING` with `state_message: "Waiting for cluster"`, zero setup and execution duration, and `No output is available until the task begins` from `jobs get-run-output` confirms that compute has not been assigned and the notebook has not started. It does not identify whether the cause is GPU capacity, environment preparation, quota, policy, or another serverless provisioning condition.

After the task starts, retrieve the task output to distinguish provisioning from user-code failures:

```bash
databricks jobs get-run-output <TASK_RUN_ID> --profile <PROFILE> --output json \
  | jq '{error, error_trace}'
```

A generic parent-run message such as `Workload failed` can hide the actual import, dependency, or notebook exception returned by the task output.

Serverless GPU tasks do not expose a customer-managed cluster event log or driver log before compute assignment. Record the parent run ID, task run ID, requested accelerator, region, and time window before cancelling or retrying the run.

### Historical review

Use `system.lakeflow.job_task_run_timeline` and `system.lakeflow.job_run_timeline` to compare task result states, termination details, setup duration, and execution duration across runs. Use `system.access.audit` with Jobs service events to reconstruct when runs were started, repaired, cancelled, or terminated.

These records can show whether a task never received compute or failed after startup. They do not expose the internal capacity decision behind a serverless provisioning wait.

Genie ZeroOps is a beta feature and must be enabled for the workspace before it can investigate these runs. After it is enabled, open the Genie ZeroOps inbox, select **Configure**, and add this job for monitoring. Use it to investigate failed or unusually long runs. Its findings supplement the Jobs API and system tables but may still return no diagnosed insight for a pure provisioning wait.

### Alerts and escalation

The GPU task disables automatic retries and has a one-hour timeout while diagnosing startup. Add job notifications or duration health rules so a pending task is surfaced without waiting for someone to inspect the run. Test whether the configured task timeout covers time spent waiting for compute in the target workspace.

If compute is never assigned and the task has no useful termination message, open a Databricks Support case with the workspace ID, job ID, parent run ID, task run ID, requested accelerator, cloud region, and exact time window. Databricks-side telemetry is required to confirm a capacity failure.
