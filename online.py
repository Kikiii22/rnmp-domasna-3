import os

os.environ['JAVA_HOME'] = '/opt/homebrew/Cellar/openjdk@17/17.0.17/libexec/openjdk.jdk/Contents/Home'

from pyspark.sql import SparkSession
from pyspark.sql.functions import from_json, col, struct, to_json, current_timestamp
from pyspark.sql.types import StructType, StructField, DoubleType, IntegerType, StringType, LongType
from pyspark.ml import PipelineModel
import json

spark = SparkSession.builder \
    .appName("DiabetesClassification_Online") \
    .config("spark.driver.memory", "4g") \
    .config(
    "spark.jars.packages",
    "org.apache.spark:spark-sql-kafka-0-10_2.12:3.5.3"  # ← Spark 3.5.3 + Scala 2.12
).getOrCreate()

spark.sparkContext.setLogLevel("WARN")
model_path = 'models/best_diabetes_model'

try:
    model = PipelineModel.load(model_path)
except Exception as e:
    print(f" Грешка при вчитување на моделот: {e}")
    print(f"Детали: {type(e).__name__}")

    if os.path.exists(model_path):
        print(f"Директориумот постои: {model_path}")
    else:
        print(f"Директориумот НЕ постои: {model_path}")
    spark.stop()
    exit(1)

with open('models/feature_info.json', 'r') as f:
    feature_info = json.load(f)
    feature_cols = feature_info['feature_columns']
    print(f"Вчитани {len(feature_cols)} фичери")

data_fields = [StructField(col_name, DoubleType(), True) for col_name in feature_cols]
data_schema = StructType(data_fields)

message_schema = StructType([
    StructField("record_id", LongType(), True),
    StructField("timestamp", DoubleType(), True),
    StructField("data", data_schema, True)
])
KAFKA_BROKER = "localhost:9092"
KAFKA_INPUT_TOPIC = "health_data"
KAFKA_OUTPUT_TOPIC = "health_data_predicted"

try:
    df_stream = spark \
        .readStream \
        .format("kafka") \
        .option("kafka.bootstrap.servers", KAFKA_BROKER) \
        .option("subscribe", KAFKA_INPUT_TOPIC) \
        .option("startingOffsets", "earliest") \
        .load()
except Exception as e:
    print(f"Грешка при поврзување со Kafka: {e}")
    spark.stop()
    exit(1)

df_parsed = df_stream.selectExpr("CAST(value AS STRING) as json_string")

df_data = df_parsed.select(
    from_json(col("json_string"), message_schema).alias("message")
).select("message.*")

df_features = df_data.select(
    col("record_id"),
    col("timestamp"),
    col("data.*")
)

df_predictions = model.transform(df_features)

df_output = df_predictions.select(
    col("record_id"),
    col("timestamp"),
    col("prediction").cast("integer").alias("predicted_diabetes"),
    col("probability"),
    *feature_cols
)
df_kafka_output = df_output.select(
    to_json(struct(
        col("record_id"),
        col("timestamp"),
        col("predicted_diabetes"),
        col("probability").cast("string").alias("probability"),
        struct(*feature_cols).alias("features")
    )).alias("value")
)

query = df_kafka_output \
    .writeStream \
    .format("kafka") \
    .option("kafka.bootstrap.servers", KAFKA_BROKER) \
    .option("topic", KAFKA_OUTPUT_TOPIC) \
    .option("checkpointLocation", "/tmp/kafka-checkpoint") \
    .outputMode("append") \
    .start()

console_query = df_output \
    .writeStream \
    .outputMode("append") \
    .format("console") \
    .option("truncate", False) \
    .option("numRows", 5) \
    .start()

print(f"  • Input topic: {KAFKA_INPUT_TOPIC}")
print(f"  • Output topic: {KAFKA_OUTPUT_TOPIC}")
print(f"  • Модел: {feature_info['best_model']}")
print(f"  • F1 Score: {feature_info['best_f1']:.4f}")

try:
    query.awaitTermination()
    console_query.awaitTermination()
except KeyboardInterrupt:
    query.stop()
    console_query.stop()

spark.stop()
