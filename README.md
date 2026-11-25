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

`databricks.yml` declares six required variables without defaults so workspace-specific values do not enter source control:

| Variable | Required value |
| --- | --- |
| `catalog` | Unity Catalog catalog for the model and workflow tables |
| `schema` | Schema for the model and workflow tables |
| `volume` | Unity Catalog volume containing source MP4 files |
| `gpu_base_environment` | Workspace base-environment path containing the tested CUDA, PyTorch, Ray, vLLM, and Transformers stack |
| `gpu_accelerator` | Serverless GPU shape available in the target workspace, such as `GPU_1xH100` |
| `llm_endpoint` | Foundation Model API endpoint used for taxonomy classification |

Supply these variables with `--var`, target-specific values in `databricks.yml`, environment variables named `BUNDLE_VAR_<variable>`, or a gitignored local variable file. Bundle validation fails until all six are set.

### Deployment

1. Authenticate the Databricks CLI and select the intended workspace profile.
2. Confirm that the catalog, schema, volume, base environment, GPU shape, and classification endpoint exist in that workspace.
3. Validate the bundle:

   ```bash
   databricks bundle validate --strict --target dev --profile <profile> \
     --var "catalog=<catalog>,schema=<schema>,volume=<volume>,gpu_base_environment=<base-environment-path>,gpu_accelerator=<accelerator>,llm_endpoint=<endpoint>"
   ```

4. Deploy the job with the same profile and variable values:

   ```bash
   databricks bundle deploy --target dev --profile <profile> \
     --var "catalog=<catalog>,schema=<schema>,volume=<volume>,gpu_base_environment=<base-environment-path>,gpu_accelerator=<accelerator>,llm_endpoint=<endpoint>"
   ```

5. Run the workflow:

   ```bash
   databricks bundle run vlm_tagging --target dev --profile <profile> \
     --var "catalog=<catalog>,schema=<schema>,volume=<volume>,gpu_base_environment=<base-environment-path>,gpu_accelerator=<accelerator>,llm_endpoint=<endpoint>"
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
