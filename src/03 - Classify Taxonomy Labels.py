# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# DBTITLE 1,Overview
# MAGIC %md
# MAGIC # 03 - Classify Taxonomy Labels
# MAGIC
# MAGIC Maps each reusable VLM scene description to a complete, multi-level scene taxonomy defined in this notebook. Every level-2 branch is represented for every video and contains one or more leaf labels. Ambiguous branches use an explicit `UNDETERMINED` leaf.
# MAGIC
# MAGIC **Compute:** serverless CPU or a SQL warehouse. The classification runs through a Foundation Model API endpoint.

# COMMAND ----------

# DBTITLE 1,Configure inputs, outputs, and LLM endpoint
dbutils.widgets.text("CATALOG", "", label="CATALOG")
dbutils.widgets.text("SCHEMA", "", label="SCHEMA")
dbutils.widgets.text("INPUT_TABLE", "video_descriptions", label="INPUT_TABLE")
dbutils.widgets.text("OUTPUT_TABLE", "video_taxonomy_labels", label="OUTPUT_TABLE")
dbutils.widgets.text("LLM_ENDPOINT", "", label="LLM_ENDPOINT")

CATALOG = dbutils.widgets.get("CATALOG")
SCHEMA = dbutils.widgets.get("SCHEMA")
INPUT_TABLE = dbutils.widgets.get("INPUT_TABLE")
OUTPUT_TABLE = dbutils.widgets.get("OUTPUT_TABLE")
LLM_ENDPOINT = dbutils.widgets.get("LLM_ENDPOINT")

assert CATALOG and SCHEMA and LLM_ENDPOINT, "CATALOG, SCHEMA, and LLM_ENDPOINT are required"

INPUT_FQN = f"{CATALOG}.{SCHEMA}.{INPUT_TABLE}"
OUTPUT_FQN = f"{CATALOG}.{SCHEMA}.{OUTPUT_TABLE}"
TAXONOMY_VERSION = "industrial_scene_taxonomy_v1"
print(f"{INPUT_FQN} -> {OUTPUT_FQN} via {LLM_ENDPOINT}, taxonomy {TAXONOMY_VERSION}")

# COMMAND ----------

# DBTITLE 1,Define taxonomy, response schema, and prompt
import json
import pyspark.sql.functions as F

TAXONOMY = {
    "ENVIRONMENTAL_CONDITIONS": {
        "LIGHTING": ["DAYLIGHT", "TRANSITIONAL", "NIGHT"],
        "CLOUDINESS": ["CLEAR", "PARTLY_CLOUDY", "OVERCAST"],
        "PRECIPITATION": ["NONE", "RAIN", "SNOW", "SLEET", "HAIL"],
        "PARTICULATES": ["NONE", "FOG", "DUST", "MIST", "SMOKE"],
    },
    "SITE_CONTEXT": {
        "SITE_AREA": ["LOADING_AREA", "UNLOADING_AREA", "STORAGE_AREA", "SERVICE_AREA", "PROCESSING_AREA"],
    },
    "STATIC_ELEMENTS": {
        "GROUND_SURFACE": ["DIRT", "GRAVEL", "CONCRETE", "ASPHALT", "SNOW"],
        "TRAVEL_PATH_GEOMETRY": ["FLAT_STRAIGHT", "CURVE", "NARROW_PASSAGE", "INTERSECTION", "INCLINE_DECLINE"],
        "BOUNDARIES": ["FENCE", "GUARDRAIL", "BARRIER", "WALL"],
        "SIGNAGE_MARKINGS": ["STOP", "YIELD", "SPEED_LIMIT_SIGNS", "INFORMATIONAL", "TEMPORARY_ROAD_BARRIERS", "CONES"],
        "INFRASTRUCTURE": ["BUILDING", "POWER_POLES", "PIPES"],
    },
    "DYNAMIC_ACTORS": {
        "MOBILE_EQUIPMENT": ["FORKLIFT", "WHEEL_LOADER", "TRUCK", "LIGHT_VEHICLE", "EXCAVATOR", "CRANE"],
    },
}

VALID_BRANCHES = [
    f"{level_1}/{level_2}"
    for level_1, level_2_nodes in TAXONOMY.items()
    for level_2 in level_2_nodes
]
VALID_LEAF_PATHS = [
    f"{level_1}/{level_2}/{level_3}"
    for level_1, level_2_nodes in TAXONOMY.items()
    for level_2, level_3_nodes in level_2_nodes.items()
    for level_3 in level_3_nodes
]
VALID_CLASSIFICATION_PATHS = VALID_LEAF_PATHS + [f"{branch}/UNDETERMINED" for branch in VALID_BRANCHES]

label_assignment = {
    "type": "object",
    "properties": {
        "path": {"type": "string", "enum": VALID_CLASSIFICATION_PATHS},
        "confidence": {"type": "number", "minimum": 0, "maximum": 1},
        "evidence": {"type": "string"},
    },
    "required": ["path", "confidence", "evidence"],
    "additionalProperties": False,
}

branch_classification = {
    "type": "object",
    "properties": {
        "branch": {"type": "string", "enum": VALID_BRANCHES},
        "labels": {"type": "array", "items": label_assignment, "minItems": 1},
    },
    "required": ["branch", "labels"],
    "additionalProperties": False,
}

people_presence = {
    "type": "object",
    "properties": {
        "value": {"type": "string", "enum": ["YES", "NO", "UNKNOWN"]},
        "confidence": {"type": "number", "minimum": 0, "maximum": 1},
        "evidence": {"type": "string"},
    },
    "required": ["value", "confidence", "evidence"],
    "additionalProperties": False,
}

properties = {
    "taxonomy_version": {"type": "string", "enum": [TAXONOMY_VERSION]},
    "scene_summary": {"type": "string"},
    "branch_classifications": {
        "type": "array",
        "items": branch_classification,
        "minItems": len(VALID_BRANCHES),
        "maxItems": len(VALID_BRANCHES),
    },
    "people_presence": people_presence,
    "video_quality_notes": {"type": "string"},
    "review_required": {"type": "boolean"},
    "review_reasons": {"type": "array", "items": {"type": "string"}},
}

response_format = {
    "type": "json_schema",
    "json_schema": {
        "name": "hierarchical_taxonomy_labels",
        "schema": {
            "type": "object",
            "properties": properties,
            "required": list(properties),
            "additionalProperties": False,
        },
        "strict": True,
    },
}

RESULT_STRUCT = (
    "STRUCT<"
    "taxonomy_version:STRING, scene_summary:STRING, "
    "branch_classifications:ARRAY<STRUCT<branch:STRING,labels:ARRAY<STRUCT<path:STRING,confidence:DOUBLE,evidence:STRING>>>>, "
    "people_presence:STRUCT<value:STRING,confidence:DOUBLE,evidence:STRING>, "
    "video_quality_notes:STRING, review_required:BOOLEAN, review_reasons:ARRAY<STRING>"
    ">"
)

taxonomy_branches = "\n".join(
    f"- {level_1}/{level_2}: " + ", ".join([*level_3_nodes, "UNDETERMINED"])
    for level_1, level_2_nodes in TAXONOMY.items()
    for level_2, level_3_nodes in level_2_nodes.items()
)
INSTRUCTION = f"""
You apply hierarchical, multi-label industrial scene taxonomy version {TAXONOMY_VERSION}.

A video can receive multiple leaves under the same branch. Each selected leaf automatically applies its level-1 and level-2 parents.

Return every branch below exactly once in branch_classifications. Each branch must contain one or more labels. Use an exact full path ending in one of that branch's allowed leaves. When the description does not contain enough evidence to select a concrete leaf, return only that branch's UNDETERMINED path. Never combine UNDETERMINED with a concrete leaf in the same branch.

Use only facts stated in the video description. Do not infer a zone, weather condition, road geometry, object, or equipment type from weak context. Evidence must be a short quote or close paraphrase from the description. For UNDETERMINED, state what evidence is missing. Confidence measures support in the description, not general plausibility. Use confidence 1.0 only for explicit, unambiguous evidence.

Use multiple concrete leaves only when the description independently supports each one. Do not resolve ambiguous alternatives such as "dirt or gravel" to either leaf; use UNDETERMINED. NONE is a concrete taxonomy leaf for precipitation and particulates; use it only when the description affirmatively supports absence. "No mention of precipitation" and "no mention of particulates" require UNDETERMINED, not NONE. A dusty surface alone does not establish airborne DUST or the absence of particulates. Trucks, pallets, or an industrial setting alone do not establish a specific SITE_AREA. An industrial structure, plant, or conveyor alone does not establish BUILDING. Visible items outside this taxonomy belong in review_reasons.

Conservative examples:
- "dirt or gravel" -> GROUND_SURFACE/UNDETERMINED
- "no precipitation is visible" -> PRECIPITATION/NONE
- precipitation is not discussed -> PRECIPITATION/UNDETERMINED
- "no mention of particulates" -> PARTICULATES/UNDETERMINED
- trucks moving across a flat industrial area without an identified site function -> SITE_AREA/UNDETERMINED
- "industrial structures, including what appears to be a conveyor system or processing plant" without an explicit building -> INFRASTRUCTURE/UNDETERMINED
- a large expanse of flat ground without an identified travel path -> TRAVEL_PATH_GEOMETRY/UNDETERMINED

Set review_required when any branch is UNDETERMINED, any concrete label has confidence below 0.70, equipment identity is ambiguous, or video quality limits classification. Add a concise review reason for each such condition.

People presence is an auxiliary observation because finding scenes with or without people is a common search use case, but it is not a branch of this taxonomy. Return YES only when the description explicitly reports a person. Return NO only when it explicitly states that no people are visible. If the description does not mention people, return UNKNOWN; absence of a mention is not evidence of absence.

Required branches and allowed leaves:
{taxonomy_branches}

Video description:
""".strip()

response_format_sql = json.dumps(response_format, separators=(",", ":")).replace("'", "''")
instruction_sql = INSTRUCTION.replace("'", "''")
expected_branches_sql = "array(" + ",".join(f"'{branch}'" for branch in VALID_BRANCHES) + ")"


# COMMAND ----------

# DBTITLE 1,Classify descriptions with ai_query
sql = f"""
CREATE OR REPLACE TABLE {OUTPUT_FQN} AS
SELECT
  source.* EXCEPT (parsed, normalized_branch_classifications),
  parsed.taxonomy_version,
  parsed.scene_summary,
  normalized_branch_classifications AS branch_classifications,
  flatten(transform(normalized_branch_classifications, branch -> branch.labels)) AS all_label_assignments,
  filter(
    flatten(transform(normalized_branch_classifications, branch -> branch.labels)),
    label -> NOT endswith(label.path, '/UNDETERMINED')
  ) AS observed_labels,
  filter(
    flatten(transform(normalized_branch_classifications, branch -> branch.labels)),
    label -> endswith(label.path, '/UNDETERMINED')
  ) AS undetermined_labels,
  array_sort(array_distinct(transform(
    normalized_branch_classifications,
    branch -> element_at(split(branch.branch, '/'), 1)
  ))) AS level_1_labels,
  array_sort(array_distinct(transform(
    normalized_branch_classifications,
    branch -> branch.branch
  ))) AS level_2_label_paths,
  array_sort(array_distinct(transform(
    flatten(transform(normalized_branch_classifications, branch -> branch.labels)),
    label -> label.path
  ))) AS leaf_label_paths,
  CASE
    WHEN parsed.people_presence.value = 'NO' AND lower(parsed.people_presence.evidence) RLIKE 'description|no mention|not mention|does not mention'
    THEN named_struct(
      'value', 'UNKNOWN',
      'confidence', parsed.people_presence.confidence,
      'evidence', 'The description does not explicitly establish whether people are visible.'
    )
    ELSE parsed.people_presence
  END AS people_presence,
  parsed.video_quality_notes,
  parsed.review_required OR exists(
    flatten(transform(normalized_branch_classifications, branch -> branch.labels)),
    label -> endswith(label.path, '/UNDETERMINED') OR label.confidence < 0.70
  ) OR exists(
    parsed.branch_classifications,
    branch -> exists(branch.labels, label -> endswith(label.path, '/UNDETERMINED')) AND size(branch.labels) > 1
  ) OR parsed.people_presence.value = 'UNKNOWN' OR (
    parsed.people_presence.value = 'NO' AND lower(parsed.people_presence.evidence) RLIKE 'description|no mention|not mention|does not mention'
  ) AS review_required,
  array_distinct(concat(
    parsed.review_reasons,
    transform(
      filter(
        flatten(transform(normalized_branch_classifications, branch -> branch.labels)),
        label -> endswith(label.path, '/UNDETERMINED') OR label.confidence < 0.70
      ),
      label -> CASE
        WHEN endswith(label.path, '/UNDETERMINED') THEN concat('Undetermined branch: ', label.path, ' - ', label.evidence)
        ELSE concat('Low-confidence label: ', label.path, ' - ', cast(label.confidence AS STRING))
      END
    ),
    transform(
      filter(
        parsed.branch_classifications,
        branch -> exists(branch.labels, label -> endswith(label.path, '/UNDETERMINED')) AND size(branch.labels) > 1
      ),
      branch -> concat('Removed UNDETERMINED from branch with concrete labels: ', branch.branch)
    ),
    CASE
      WHEN parsed.people_presence.value = 'UNKNOWN' OR (
        parsed.people_presence.value = 'NO' AND lower(parsed.people_presence.evidence) RLIKE 'description|no mention|not mention|does not mention'
      ) THEN array('People presence is unknown because the description does not explicitly establish presence or absence.')
      ELSE cast(array() AS ARRAY<STRING>)
    END
  )) AS review_reasons
FROM (
  SELECT
    parsed_source.*,
    transform(
      {expected_branches_sql},
      expected_branch -> named_struct(
        'branch', expected_branch,
        'labels', CASE
          WHEN size(filter(
            parsed_source.parsed.branch_classifications,
            branch -> branch.branch = expected_branch
          )) = 1
          THEN CASE
            WHEN exists(
              element_at(filter(
                parsed_source.parsed.branch_classifications,
                branch -> branch.branch = expected_branch
              ), 1).labels,
              label -> NOT endswith(label.path, '/UNDETERMINED')
            )
            THEN filter(
              element_at(filter(
                parsed_source.parsed.branch_classifications,
                branch -> branch.branch = expected_branch
              ), 1).labels,
              label -> NOT endswith(label.path, '/UNDETERMINED')
            )
            ELSE element_at(filter(
              parsed_source.parsed.branch_classifications,
              branch -> branch.branch = expected_branch
            ), 1).labels
          END
          ELSE array(named_struct(
            'path', concat(expected_branch, '/UNDETERMINED'),
            'confidence', cast(0.0 AS DOUBLE),
            'evidence', CASE
              WHEN size(filter(
                parsed_source.parsed.branch_classifications,
                branch -> branch.branch = expected_branch
              )) = 0
              THEN 'The classifier omitted this required branch.'
              ELSE 'The classifier returned this required branch more than once.'
            END
          ))
        END
      )
    ) AS normalized_branch_classifications
  FROM (
    SELECT
      *,
      from_json(
        ai_query(
          '{LLM_ENDPOINT}',
          CONCAT('{instruction_sql}', generated_text),
          responseFormat => '{response_format_sql}',
          modelParameters => named_struct(
            'temperature', cast(0.0 AS DOUBLE),
            'max_tokens', 4096
          )
        ),
        '{RESULT_STRUCT}'
      ) AS parsed
    FROM {INPUT_FQN}
  ) parsed_source
) source
"""

spark.sql(sql)
print(f"Wrote hierarchical taxonomy label candidates to {OUTPUT_FQN}")


# COMMAND ----------

result_df = spark.table(OUTPUT_FQN)
null_count = result_df.filter(F.col("taxonomy_version").isNull()).count()
assert null_count == 0, f"{null_count} rows returned no structured classification"

duplicate_count = result_df.filter(
    F.expr("size(all_label_assignments) != size(array_distinct(transform(all_label_assignments, label -> label.path)))")
).count()
assert duplicate_count == 0, f"{duplicate_count} rows contain duplicate leaf paths"

incomplete_count = result_df.filter(
    F.expr(
        f"size(branch_classifications) != {len(VALID_BRANCHES)} OR "
        "size(array_distinct(transform(branch_classifications, branch -> branch.branch))) "
        f"!= {len(VALID_BRANCHES)} OR "
        f"size(array_except({expected_branches_sql}, transform(branch_classifications, branch -> branch.branch))) > 0 OR "
        "exists(branch_classifications, branch -> size(branch.labels) = 0)"
    )
).count()
assert incomplete_count == 0, f"{incomplete_count} rows do not represent every taxonomy branch exactly once"

mismatched_path_count = result_df.filter(
    F.expr(
        "exists(branch_classifications, branch -> "
        "exists(branch.labels, label -> NOT startswith(label.path, concat(branch.branch, '/'))))"
    )
).count()
assert mismatched_path_count == 0, f"{mismatched_path_count} rows contain a leaf assigned to the wrong branch"

mixed_undetermined_count = result_df.filter(
    F.expr(
        "exists(branch_classifications, branch -> "
        "exists(branch.labels, label -> endswith(label.path, '/UNDETERMINED')) AND size(branch.labels) > 1)"
    )
).count()
assert mixed_undetermined_count == 0, f"{mixed_undetermined_count} rows combine UNDETERMINED with concrete leaves"

display(
    result_df.select(
        "name",
        "scene_summary",
        "level_1_labels",
        "level_2_label_paths",
        "leaf_label_paths",
        F.col("people_presence.value").alias("people_presence"),
        F.transform("undetermined_labels", lambda label: label.path).alias("undetermined_branch_paths"),
        "review_required",
    ).orderBy("name")
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Label evidence
# MAGIC
# MAGIC Each row below is one leaf assignment. `UNDETERMINED` rows explicitly identify branches that need more evidence or human review.

# COMMAND ----------

display(
    result_df.select(
        "name",
        F.explode_outer("all_label_assignments").alias("label"),
    ).select(
        "name",
        F.element_at(F.split("label.path", "/"), 1).alias("level_1"),
        F.element_at(F.split("label.path", "/"), 2).alias("level_2"),
        F.element_at(F.split("label.path", "/"), 3).alias("level_3"),
        F.col("label.confidence").alias("confidence"),
        F.col("label.evidence").alias("evidence"),
    ).orderBy("name", "level_1", "level_2", "level_3")
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Full review context
# MAGIC
# MAGIC Review the source description, label evidence, unresolved branches, and model-reported confidence together.

# COMMAND ----------

display(
    result_df.select(
        "name",
        "generated_text",
        "scene_summary",
        "branch_classifications",
        "observed_labels",
        "undetermined_labels",
        "people_presence",
        "video_quality_notes",
        "review_reasons",
    ).orderBy("name")
)
