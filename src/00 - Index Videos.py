# Databricks notebook source
# DBTITLE 1,Overview
# MAGIC %md
# MAGIC # 00 - Index Videos
# MAGIC
# MAGIC Indexes MP4 files already uploaded to the Unity Catalog volume and records duration metadata. This notebook does not copy or download video data.
# MAGIC
# MAGIC **Compute:** serverless CPU, environment version 4 or later.

# COMMAND ----------

# The PyAV wheel bundles the required FFmpeg libraries and works on serverless compute.
%pip install -q "av==14.0.1"
dbutils.library.restartPython()

# COMMAND ----------

# DBTITLE 1,Configure catalog, schema, and volume
dbutils.widgets.text("CATALOG", "", label="CATALOG")
dbutils.widgets.text("SCHEMA", "", label="SCHEMA")
dbutils.widgets.text("VOLUME", "", label="VOLUME")
dbutils.widgets.text("OUTPUT_TABLE", "video_file_reference", label="OUTPUT_TABLE")

CATALOG = dbutils.widgets.get("CATALOG")
SCHEMA = dbutils.widgets.get("SCHEMA")
VOLUME = dbutils.widgets.get("VOLUME")
OUTPUT_TABLE = dbutils.widgets.get("OUTPUT_TABLE")

assert CATALOG and SCHEMA and VOLUME, "CATALOG, SCHEMA, and VOLUME are required"

VOLUME_PATH = f"/Volumes/{CATALOG}/{SCHEMA}/{VOLUME}"
OUTPUT_FQN = f"{CATALOG}.{SCHEMA}.{OUTPUT_TABLE}"
print(f"{VOLUME_PATH} -> {OUTPUT_FQN}")

# COMMAND ----------

# DBTITLE 1,Read video metadata
import av
from datetime import datetime, timezone


def list_mp4_files(root):
    files = []
    pending = [root]
    while pending:
        current = pending.pop()
        for item in dbutils.fs.ls(current):
            if item.path.endswith("/"):
                pending.append(item.path)
            elif item.name.lower().endswith(".mp4"):
                files.append(item)
    return sorted(files, key=lambda item: item.path)


def local_volume_path(path):
    return path[5:] if path.startswith("dbfs:") else path


def video_metadata(item):
    file_path = local_volume_path(item.path)
    with av.open(file_path) as container:
        stream = container.streams.video[0]
        if stream.duration is not None:
            duration = float(stream.duration * stream.time_base)
        elif container.duration is not None:
            duration = container.duration / 1e6
        else:
            duration = None
        width = stream.codec_context.width
        height = stream.codec_context.height
        fps = float(stream.average_rate) if stream.average_rate else None
        codec = stream.codec_context.name

    modification_time = datetime.fromtimestamp(item.modificationTime / 1000, tz=timezone.utc)
    return {
        "path": file_path,
        "name": item.name,
        "file_path": file_path,
        "size": item.size,
        "modification_time": modification_time,
        "duration_seconds": duration,
        "width": width,
        "height": height,
        "fps": fps,
        "codec": codec,
        "category": "industrial_video",
    }


files = list_mp4_files(VOLUME_PATH)
assert files, f"No MP4 files found under {VOLUME_PATH}"
rows = [video_metadata(item) for item in files]
display(spark.createDataFrame(rows).orderBy("name"))

# COMMAND ----------

reference_df = spark.createDataFrame(rows)
(
    reference_df.write.format("delta")
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .saveAsTable(OUTPUT_FQN)
)

count = spark.table(OUTPUT_FQN).count()
assert count == len(rows), f"Expected {len(rows)} rows but wrote {count}"
print(f"Indexed {count} videos in {OUTPUT_FQN}")
display(spark.table(OUTPUT_FQN).select("name", "duration_seconds", "width", "height", "fps", "size").orderBy("name"))
