# Databricks notebook source
# MAGIC %pip install splink==2.1.14

# COMMAND ----------

import warnings
warnings.filterwarnings("ignore")

# COMMAND ----------

def tear_down():
  import shutil
  try:
    shutil.rmtree(temp_directory)
  except:
    pass
  _ = sql("DROP DATABASE IF EXISTS {} CASCADE".format(f"{SCHEMA}.{DATABASE}"))
  dbutils.fs.rm(home_directory, True)

# COMMAND ----------

import re
from pathlib import Path

# We ensure that all objects created in that notebooks will be registered in a user specific database. 
useremail = dbutils.notebook.entry_point.getDbutils().notebook().getContext().userName().get()
username = useremail.split('@')[0]

# Similar to database, we will store actual content on a given path
home_directory = '/home/{}/aml'.format(username)
dbutils.fs.mkdirs(home_directory)

# Please replace this cell should you want to store data somewhere else.
# database_name = '{}_aml'.format(re.sub('\W', '_', username))
SCHEMA = "liangcheng_dev"
DATABASE = "aml"

# Where we might store temporary data on local disk
temp_directory = "/tmp/{}/aml".format(username)

# COMMAND ----------

temp_directory

# COMMAND ----------

tear_down()

# COMMAND ----------

_ = sql(f"CREATE DATABASE IF NOT EXISTS {SCHEMA}.{DATABASE}")
Path(temp_directory).mkdir(parents=True, exist_ok=True)

# COMMAND ----------

import re

config = {
  'db_transactions': f"{SCHEMA}.{DATABASE}.transactions",
  'db_entities': f"{SCHEMA}.{DATABASE}.entities",
  'db_dedupe': f"{SCHEMA}.{DATABASE}.dedupe",
  'db_synth_scores': f"{SCHEMA}.{DATABASE}.synth_scores",
  'db_structuring': f"{SCHEMA}.{DATABASE}.structuring",
  'db_structuring_levels': f"{SCHEMA}.{DATABASE}.structuring_levels",
  'db_roundtrips': f"{SCHEMA}.{DATABASE}.roundtrips",
  'db_risk_propagation': f"{SCHEMA}.{DATABASE}.risk_propagation",
  'db_streetview': f"{SCHEMA}.{DATABASE}.streetview",
  'db_dedupe_records': f"{SCHEMA}.{DATABASE}.dedupe_splink",
}

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT *
# MAGIC FROM parquet.`s3://db-gtm-industry-solutions/data/fsi/aml_introduction/txns.parquet`;

# COMMAND ----------

tables = set(sql("SHOW TABLES IN {}".format(f"{SCHEMA}.{DATABASE}")).toPandas().set_index("tableName").index)

if len(tables) == 0:
  
  print("Creating input tables {} and {}".format(config['db_transactions'], config['db_entities']))
  # populate table with sample records
  spark \
    .read \
    .format("parquet") \
    .load("s3://db-gtm-industry-solutions/data/fsi/aml_introduction/txns.parquet") \
    .write \
    .saveAsTable(config['db_transactions'])
  
  spark \
    .read \
    .format("parquet") \
    .load("s3://db-gtm-industry-solutions/data/fsi/aml_introduction/entities.parquet") \
    .write \
    .saveAsTable(config['db_entities'])

  spark \
    .read \
    .format("csv") \
    .option("header", True) \
    .option("inferSchema", True) \
    .load("s3://db-gtm-industry-solutions/data/fsi/aml_introduction/dedupe.csv") \
    .write \
    .saveAsTable(config['db_dedupe'])

# COMMAND ----------

import mlflow
experiment_name = f"/Users/{useremail}/aml_experiment"
mlflow.set_experiment(experiment_name) 