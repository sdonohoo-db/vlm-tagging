# Databricks notebook source
# /// script
# [tool.databricks.environment]
# base_environment = "databricks_ai_v6"
# environment_version = "6"
# ///
# DBTITLE 1,Overview
# MAGIC %md
# MAGIC # 02 - Describe Videos
# MAGIC
# MAGIC Samples frames from each industrial video and uses Qwen2.5-VL through Ray Data and vLLM to produce a reusable, evidence-based scene description. This stage does not assign taxonomy labels.
# MAGIC
# MAGIC **Compute:** Serverless GPU with one H100 and Databricks AI v6.

# COMMAND ----------

from datetime import datetime, timezone

USER_CODE_STARTED_AT = datetime.now(timezone.utc)
print(f"GPU task user code started at {USER_CODE_STARTED_AT.isoformat()}", flush=True)

# COMMAND ----------

import av
import ray
import torch
import transformers
import vllm

assert torch.cuda.is_available(), "No GPU visible. Attach Serverless GPU with an H100."
NUM_GPUS = torch.cuda.device_count()
assert int(transformers.__version__.split(".")[0]) >= 5, "Use Databricks AI v6 with transformers 5.x."
print(f"GPUs: {NUM_GPUS} x {torch.cuda.get_device_name(0)}")
print(f"torch {torch.__version__} | vllm {vllm.__version__} | ray {ray.__version__} | transformers {transformers.__version__} | av {av.__version__}")

# COMMAND ----------

# DBTITLE 1,Configure inputs, model, and sampling
dbutils.widgets.text("CATALOG", "", label="CATALOG")
dbutils.widgets.text("SCHEMA", "", label="SCHEMA")
dbutils.widgets.text("VOLUME", "", label="VOLUME")
dbutils.widgets.text("MODEL_NAME", "qwen2_5_vl-32b", label="MODEL_NAME")
dbutils.widgets.text("MODEL_ALIAS", "production", label="MODEL_ALIAS")
dbutils.widgets.text("INPUT_TABLE", "video_file_reference", label="INPUT_TABLE")
dbutils.widgets.text("OUTPUT_TABLE", "video_descriptions", label="OUTPUT_TABLE")
dbutils.widgets.text("MAX_DURATION_SECONDS", "1200", label="MAX_DURATION_SECONDS")
dbutils.widgets.text("MAX_VIDEOS", "5", label="MAX_VIDEOS")
dbutils.widgets.text("TARGET_FPS", "1", label="TARGET_FPS")
dbutils.widgets.text("MAX_FRAMES", "64", label="MAX_FRAMES")
dbutils.widgets.text("TENSOR_PARALLEL", "1", label="TENSOR_PARALLEL")
dbutils.widgets.dropdown("QUANTIZATION", "fp8", ["fp8", "none"], label="QUANTIZATION")

CATALOG = dbutils.widgets.get("CATALOG")
SCHEMA = dbutils.widgets.get("SCHEMA")
VOLUME = dbutils.widgets.get("VOLUME")
MODEL_NAME = dbutils.widgets.get("MODEL_NAME")
MODEL_ALIAS = dbutils.widgets.get("MODEL_ALIAS")
INPUT_TABLE = dbutils.widgets.get("INPUT_TABLE")
OUTPUT_TABLE = dbutils.widgets.get("OUTPUT_TABLE")
MAX_DURATION_SECONDS = float(dbutils.widgets.get("MAX_DURATION_SECONDS"))
MAX_VIDEOS = int(dbutils.widgets.get("MAX_VIDEOS"))
TARGET_FPS = float(dbutils.widgets.get("TARGET_FPS"))
MAX_FRAMES = int(dbutils.widgets.get("MAX_FRAMES"))
TENSOR_PARALLEL = int(dbutils.widgets.get("TENSOR_PARALLEL"))
QUANTIZATION = dbutils.widgets.get("QUANTIZATION")

assert CATALOG and SCHEMA and VOLUME, "CATALOG, SCHEMA, and VOLUME are required"

UC_MODEL = f"{CATALOG}.{SCHEMA}.{MODEL_NAME}"
INPUT_FQN = f"{CATALOG}.{SCHEMA}.{INPUT_TABLE}"
OUTPUT_FQN = f"{CATALOG}.{SCHEMA}.{OUTPUT_TABLE}"
PARQUET_OUTPUT_PATH = f"/Volumes/{CATALOG}/{SCHEMA}/{VOLUME}/inference_output/{OUTPUT_TABLE}"
print(f"{UC_MODEL}@{MODEL_ALIAS}: {INPUT_FQN} -> {OUTPUT_FQN}")


# COMMAND ----------

import os
import json
import time
import mlflow
from mlflow import MlflowClient

mlflow.set_registry_uri("databricks-uc")
model_version = MlflowClient().get_model_version_by_alias(UC_MODEL, MODEL_ALIAS)
stage_root = f"/tmp/models/{MODEL_NAME}_v{model_version.version}"


def find_hf_model_path(root):
    if not os.path.exists(root):
        return None
    for directory, _, files in os.walk(root):
        if "config.json" in files and "model.safetensors.index.json" in files:
            return directory
    return None


MODEL_PATH = find_hf_model_path(stage_root)
if MODEL_PATH is None:
    t0 = time.time()
    downloaded_root = mlflow.artifacts.download_artifacts(
        artifact_uri=f"models:/{UC_MODEL}@{MODEL_ALIAS}",
        dst_path=stage_root,
    )
    MODEL_PATH = find_hf_model_path(downloaded_root) or find_hf_model_path(stage_root)
    assert MODEL_PATH is not None, f"No Hugging Face weight directory found under {downloaded_root}"
    print(f"Downloaded model weights in {(time.time() - t0) / 60:.1f} min")

processor_config_path = os.path.join(MODEL_PATH, "preprocessor_config.json")
with open(processor_config_path) as processor_config_file:
    processor_config = json.load(processor_config_file)
expected_processor_metadata = {
    "image_processor_type": "Qwen2VLImageProcessor",
    "processor_class": "Qwen2_5_VLProcessor",
}
if any(processor_config.get(key) != value for key, value in expected_processor_metadata.items()):
    processor_config.update(expected_processor_metadata)
    with open(processor_config_path, "w") as processor_config_file:
        json.dump(processor_config, processor_config_file, indent=2)
    print(f"Normalized Qwen2.5-VL processor metadata in {processor_config_path}")

from transformers import AutoProcessor

processor = AutoProcessor.from_pretrained(MODEL_PATH)
print(f"Validated processor: {type(processor).__name__} / {type(processor.image_processor).__name__}")
del processor

size_gb = sum(os.path.getsize(os.path.join(dp, f)) for dp, _, fs in os.walk(MODEL_PATH) for f in fs) / 1e9
print(f"Staged {UC_MODEL} v{model_version.version} at {MODEL_PATH} ({size_gb:.1f} GB)")

# COMMAND ----------

import pyspark.sql.functions as F

videos_df = (
    spark.table(INPUT_FQN)
    .filter(F.col("duration_seconds") <= MAX_DURATION_SECONDS)
    .select("path", "name", "file_path", "size", "duration_seconds", "category")
    .orderBy("name")
)
if MAX_VIDEOS > 0:
    videos_df = videos_df.limit(MAX_VIDEOS)

rows = videos_df.toPandas().to_dict("records")
assert rows, f"No videos found in {INPUT_FQN} with duration <= {MAX_DURATION_SECONDS} seconds"
print(f"{len(rows)} videos, {sum(row['size'] for row in rows) / 1e9:.2f} GB, {sum(row['duration_seconds'] for row in rows) / 60:.1f} min")

# COMMAND ----------

# DBTITLE 1,Define VLM prompt and video preprocessing
import json
import numpy as np

QUERY = """
Describe only the visual evidence in this video. Do not assign taxonomy labels, classify the scene, assess risk, or decide whether an operating condition is safe.

Use this exact organization:

SCENE CONTEXT
Summarize persistent visual facts that remain generally stable across the video. Look specifically for:
- Camera viewpoint and the visible operating environment.
- Illumination, shadows, cloud cover, precipitation, airborne dust, fog, mist, smoke, and resulting visibility.
- Ground or road material and condition, roadway shape, width, grade, curves, intersections, ramps, shoulders, and boundaries.
- Barriers, fences, guardrails, walls, signs, buildings, poles, pipes, and other fixed structures.
- People, animals, vehicles, mobile equipment, and other relevant objects present at the start.
Include a fact only when it is visually supported. Describe the observed attributes without mapping them to a taxonomy value.

CHRONOLOGICAL OBSERVATIONS
Describe the video in time order. Start every entry with an estimated seconds-from-start interval in the form `[start_s-end_s]`. Track each visible person, animal, vehicle, or piece of mobile equipment consistently across entries. Record appearances, disappearances, positions, direction of travel, stops, turns, relative movement, interactions, and meaningful changes in illumination, weather evidence, visibility, surface appearance, road geometry, or fixed surroundings. Create a new entry whenever an actor's state or an observable scene condition changes. Do not group observations later by topic.

VISUAL LIMITATIONS
Describe blur, glare, occlusion, distance, resolution, sampled-frame gaps, or other limitations that affect what can be observed.

Use specific equipment terms only when the visual evidence supports them. Distinguish direct observation from uncertain interpretation. Do not invent equipment models, site names, weather, hazards, intent, or activity between sampled frames. Use UNKNOWN when a requested fact cannot be determined. Times are estimates based on the sampled frames.
"""


def sample_frames(path, target_fps=1.0, max_frames=64, min_frames=4, max_side=448):
    import av

    with av.open(path) as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        if stream.duration is not None:
            duration = float(stream.duration * stream.time_base)
        elif container.duration is not None:
            duration = container.duration / 1e6
        else:
            raise ValueError("Video duration is unavailable")

        frame_count = max(min_frames, min(max_frames, int(round(duration * target_fps))))
        frame_count -= frame_count % 2
        targets = [(index + 0.5) * duration / frame_count for index in range(frame_count)]
        width, height = stream.codec_context.width, stream.codec_context.height
        scale = min(1.0, max_side / max(width, height))
        output_width = max(2, int(width * scale) // 2 * 2)
        output_height = max(2, int(height * scale) // 2 * 2)

        frames, timestamps, target_index = [], [], 0
        for frame in container.decode(stream):
            if frame.time is None:
                continue
            while target_index < frame_count and frame.time >= targets[target_index]:
                frames.append(frame.to_ndarray(format="rgb24", width=output_width, height=output_height))
                timestamps.append(round(float(frame.time), 2))
                target_index += 1
            if target_index >= frame_count:
                break

    if len(frames) < min_frames:
        raise ValueError(f"Decoded only {len(frames)} frames")
    if len(frames) % 2:
        frames, timestamps = frames[:-1], timestamps[:-1]
    return np.stack(frames), len(frames) / duration, timestamps, duration


def build_prompt(question, frame_count, duration, effective_fps):
    timing = (
        f"The video is {duration:.1f} seconds long and is represented by {frame_count} uniformly sampled frames, "
        f"approximately one every {1 / effective_fps:.1f} seconds. Give event times as seconds from video start, "
        f"from 0 to {duration:.1f}. Do not treat the sampled frame rate as the source recording rate."
    )
    return (
        "<|im_start|>system\nYou are a careful industrial-video analyst. Report evidence and uncertainty explicitly.<|im_end|>\n"
        "<|im_start|>user\n<|vision_start|><|video_pad|><|vision_end|>"
        f"{timing}\n{question}<|im_end|>\n"
        "<|im_start|>assistant\n"
    )


class PrepareVideo:
    def __init__(self, query, target_fps, max_frames):
        self.query = query
        self.target_fps = target_fps
        self.max_frames = max_frames

    def __call__(self, row):
        try:
            frames, effective_fps, timestamps, duration = sample_frames(row["file_path"], self.target_fps, self.max_frames)
            row.update(
                frames=frames,
                decode_ok=True,
                decode_error="",
                num_frames=len(timestamps),
                sample_fps=float(effective_fps),
                frame_timestamps=json.dumps(timestamps),
                prompt=build_prompt(self.query, len(timestamps), duration, effective_fps),
            )
        except Exception as error:
            row.update(
                frames=np.zeros((0, 1, 1, 3), dtype=np.uint8),
                decode_ok=False,
                decode_error=str(error)[:500],
                num_frames=0,
                sample_fps=0.0,
                frame_timestamps="[]",
                prompt="",
            )
        return row


class VLMPredictor:
    def __init__(self, model_path, engine_kwargs, sampling_kwargs):
        from vllm import LLM, SamplingParams

        self.llm = LLM(model=model_path, **engine_kwargs)
        self.sampling_params = SamplingParams(**sampling_kwargs)

    def __call__(self, batch):
        prompts = []
        for prompt, frames, fps in zip(batch["prompt"], batch["frames"], batch["sample_fps"]):
            frame_count = len(frames)
            prompts.append({
                "prompt": prompt,
                "multi_modal_data": {"video": np.asarray(frames)},
                "mm_processor_kwargs": {
                    "video_metadata": [{
                        "fps": float(fps),
                        "total_num_frames": frame_count,
                        "frames_indices": list(range(frame_count)),
                        "duration": frame_count / float(fps),
                    }]
                },
            })

        outputs = self.llm.generate(prompts, self.sampling_params, use_tqdm=False)
        batch.pop("frames")
        batch["generated_text"] = np.array([output.outputs[0].text for output in outputs], dtype=object)
        batch["finish_reason"] = np.array([output.outputs[0].finish_reason for output in outputs], dtype=object)
        batch["prompt_tokens"] = np.array([len(output.prompt_token_ids) for output in outputs])
        batch["output_tokens"] = np.array([len(output.outputs[0].token_ids) for output in outputs])
        return batch

# COMMAND ----------

assert TENSOR_PARALLEL <= NUM_GPUS, f"TENSOR_PARALLEL={TENSOR_PARALLEL} but only {NUM_GPUS} GPU(s) are attached"
ENGINE_KWARGS = {
    "dtype": "bfloat16",
    "tensor_parallel_size": TENSOR_PARALLEL,
    "max_model_len": 16384,
    "max_num_seqs": 8,
    "gpu_memory_utilization": 0.90,
    "limit_mm_per_prompt": {"image": 0, "video": 1},
    "mm_processor_cache_gb": 0,
}
if TENSOR_PARALLEL > 1:
    ENGINE_KWARGS["distributed_executor_backend"] = "mp"
if QUANTIZATION != "none":
    ENGINE_KWARGS["quantization"] = QUANTIZATION

SAMPLING_KWARGS = {
    "temperature": 0.1,
    "top_p": 1.0,
    "repetition_penalty": 1.05,
    "max_tokens": 1200,
}
BATCH_SIZE = 4
GPU_ACTORS = max(1, min(len(rows), NUM_GPUS // TENSOR_PARALLEL))

# COMMAND ----------

import sys
from ray.data import ActorPoolStrategy

os.environ["RAY_TMPDIR"] = "/tmp/ray"
os.makedirs(os.environ["RAY_TMPDIR"], exist_ok=True)
env_bin = os.path.dirname(os.path.realpath(sys.executable)) if "databricks-environments" in os.path.realpath(sys.executable) else "/opt/databricks-environments/databricks-ai/bin"
WORKER_ENV = {
    "PATH": f"{env_bin}:{os.environ['PATH']}",
    "VLLM_USE_FLASHINFER_SAMPLER": "0",
}
os.environ.update(WORKER_ENV)
if ray.is_initialized():
    ray.shutdown()
ray.init(include_dashboard=False, runtime_env={"env_vars": WORKER_ENV})

t0 = time.time()
dataset = (
    ray.data.from_items(rows)
    .repartition(len(rows))
    .map(
        PrepareVideo,
        fn_constructor_kwargs={"query": QUERY, "target_fps": TARGET_FPS, "max_frames": MAX_FRAMES},
        compute=ActorPoolStrategy(min_size=1, max_size=min(8, len(rows))),
        num_cpus=1,
    )
    .filter(lambda row: row["decode_ok"])
    .map_batches(
        VLMPredictor,
        fn_constructor_kwargs={"model_path": MODEL_PATH, "engine_kwargs": ENGINE_KWARGS, "sampling_kwargs": SAMPLING_KWARGS},
        batch_size=BATCH_SIZE,
        compute=ActorPoolStrategy(size=GPU_ACTORS),
        num_gpus=TENSOR_PARALLEL,
    )
)
dataset.write_parquet(PARQUET_OUTPUT_PATH, mode="overwrite")
print(f"Inference finished in {(time.time() - t0) / 60:.1f} min -> {PARQUET_OUTPUT_PATH}")

# COMMAND ----------

results_df = spark.read.parquet(PARQUET_OUTPUT_PATH)
(
    results_df.write.format("delta")
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .saveAsTable(OUTPUT_FQN)
)

output_df = spark.table(OUTPUT_FQN)
output_count = output_df.count()
assert output_count == len(rows), f"Expected {len(rows)} descriptions but wrote {output_count}. Check decode failures."
display(
    output_df.select("name", "duration_seconds", "num_frames", "finish_reason", "output_tokens", "generated_text")
    .orderBy("name")
)
