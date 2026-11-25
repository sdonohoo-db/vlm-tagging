# Databricks notebook source
# MAGIC %md
# MAGIC # 01 - Register Qwen2.5-VL
# MAGIC
# MAGIC Downloads the public Qwen2.5-VL-32B weights without loading the model and registers them as a governed Unity Catalog model. Notebook 02 stages the registered weight artifact and loads it directly with vLLM.
# MAGIC
# MAGIC **Compute:** serverless CPU, environment version 4 or later. Skip this notebook when the `production` alias already exists.

# COMMAND ----------

# MAGIC %pip install -q "huggingface_hub>=0.30"
# MAGIC dbutils.library.restartPython()

# COMMAND ----------

# DBTITLE 1,Configure model registration
dbutils.widgets.text("CATALOG", "", label="CATALOG")
dbutils.widgets.text("SCHEMA", "", label="SCHEMA")
dbutils.widgets.text("HF_MODEL_ID", "Qwen/Qwen2.5-VL-32B-Instruct", label="HF_MODEL_ID")
dbutils.widgets.text("MODEL_NAME", "qwen2_5_vl-32b", label="MODEL_NAME")
dbutils.widgets.text("MODEL_ALIAS", "production", label="MODEL_ALIAS")
dbutils.widgets.text("HF_SECRET_SCOPE", "", label="HF_SECRET_SCOPE")
dbutils.widgets.text("HF_SECRET_KEY", "", label="HF_SECRET_KEY")

CATALOG = dbutils.widgets.get("CATALOG")
SCHEMA = dbutils.widgets.get("SCHEMA")
HF_MODEL_ID = dbutils.widgets.get("HF_MODEL_ID")
MODEL_NAME = dbutils.widgets.get("MODEL_NAME")
MODEL_ALIAS = dbutils.widgets.get("MODEL_ALIAS")
HF_SECRET_SCOPE = dbutils.widgets.get("HF_SECRET_SCOPE")
HF_SECRET_KEY = dbutils.widgets.get("HF_SECRET_KEY")
assert CATALOG and SCHEMA, "CATALOG and SCHEMA are required"
UC_MODEL = f"{CATALOG}.{SCHEMA}.{MODEL_NAME}"
print(f"{HF_MODEL_ID} -> {UC_MODEL}@{MODEL_ALIAS}")

# COMMAND ----------

# DBTITLE 1,Download model weights
import json
import os
import shutil
import tempfile
import time
from huggingface_hub import snapshot_download

if HF_SECRET_SCOPE and HF_SECRET_KEY:
    os.environ["HF_TOKEN"] = dbutils.secrets.get(scope=HF_SECRET_SCOPE, key=HF_SECRET_KEY)

local_root = os.path.join(tempfile.gettempdir(), "vlm_register")
weights_dir = f"{local_root}/weights"
os.makedirs(weights_dir, exist_ok=True)

t0 = time.time()
snapshot_download(
    repo_id=HF_MODEL_ID,
    local_dir=weights_dir,
    allow_patterns=["*.safetensors", "*.json", "*.txt", "*.model", "*.tiktoken", "*.jinja"],
)
shutil.rmtree(os.path.join(weights_dir, ".cache"), ignore_errors=True)
size_gb = sum(os.path.getsize(os.path.join(dp, f)) for dp, _, fs in os.walk(weights_dir) for f in fs) / 1e9
print(f"Downloaded {size_gb:.1f} GB in {(time.time() - t0) / 60:.1f} min")

config = json.load(open(f"{weights_dir}/config.json"))
index = json.load(open(f"{weights_dir}/model.safetensors.index.json"))
expected_shards = sorted(set(index["weight_map"].values()))
missing = [name for name in expected_shards if not os.path.exists(f"{weights_dir}/{name}")]
missing += [name for name in ["config.json", "preprocessor_config.json", "tokenizer_config.json"] if not os.path.exists(f"{weights_dir}/{name}")]
assert not missing, f"Incomplete download, missing: {missing}"
assert "Qwen2_5_VLForConditionalGeneration" in config.get("architectures", []), "Unexpected model architecture"

# COMMAND ----------

import mlflow
from mlflow import MlflowClient
from mlflow.models.signature import ModelSignature
from mlflow.types.schema import ColSpec, Schema

mlflow.set_registry_uri("databricks-uc")
client = MlflowClient()


class VLMWeights(mlflow.pyfunc.PythonModel):
    def load_context(self, context):
        self.weights_dir = context.artifacts["weights"]

    def predict(self, context, model_input, params=None):
        raise NotImplementedError("Load these governed weights with vLLM in notebook 02.")


signature = ModelSignature(
    inputs=Schema([ColSpec("string", "text_input"), ColSpec("string", "video_path")]),
    outputs=Schema([ColSpec("string", "generated_text")]),
)

with mlflow.start_run(run_name=f"{MODEL_NAME}-register"):
    mlflow.log_params({"hf_model_id": HF_MODEL_ID, "weights_gb": round(size_gb, 1)})
    model_info = mlflow.pyfunc.log_model(
        name="vlm",
        python_model=VLMWeights(),
        artifacts={"weights": weights_dir},
        signature=signature,
        pip_requirements=["mlflow"],
        registered_model_name=UC_MODEL,
    )

version = model_info.registered_model_version
for attempt in range(10):
    try:
        client.set_registered_model_alias(name=UC_MODEL, alias=MODEL_ALIAS, version=version)
        break
    except Exception as error:
        print(f"Alias attempt {attempt + 1} failed: {str(error)[:120]}")
        time.sleep(5)

resolved = client.get_model_version_by_alias(UC_MODEL, MODEL_ALIAS)
assert str(resolved.version) == str(version), f"Alias points to v{resolved.version}, expected v{version}"
print(f"{UC_MODEL}@{MODEL_ALIAS} -> version {resolved.version}")
shutil.rmtree(local_root, ignore_errors=True)
