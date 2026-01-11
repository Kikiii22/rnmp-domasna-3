import os
import pandas as pd
import json

os.environ['JAVA_HOME'] = '/opt/homebrew/Cellar/openjdk@17/17.0.17/libexec/openjdk.jdk/Contents/Home'

from pyspark.sql import SparkSession
from pyspark.ml.feature import VectorAssembler, StandardScaler
from pyspark.ml.classification import LogisticRegression, RandomForestClassifier, GBTClassifier
from pyspark.ml.evaluation import MulticlassClassificationEvaluator, BinaryClassificationEvaluator
from pyspark.ml import Pipeline
import time

spark = SparkSession.builder \
    .appName("DiabetesClassification_Offline") \
    .config("spark.driver.memory", "4g") \
    .getOrCreate()

spark.sparkContext.setLogLevel("ERROR")
df = spark.read.csv('data/offline.csv', header=True, inferSchema=True)
df.show(5)
df.printSchema()

def prepare_features(dataframe, label_col='Diabetes_binary'):
    feature_cols = [c for c in dataframe.columns if c != label_col]
    assembler = VectorAssembler(
        inputCols=feature_cols,
        outputCol="features_raw"
    )
    scaler = StandardScaler(
        inputCol="features_raw",
        outputCol="features",
        withStd=True,
        withMean=True
    )

    return assembler, scaler, feature_cols


assembler, scaler, feature_cols = prepare_features(df)
train_df, test_df = df.randomSplit([0.8, 0.2], seed=42)
print("ТРЕНИРАЊЕ НА МОДЕЛИ")
# metriki
evaluator_f1 = MulticlassClassificationEvaluator(
    labelCol="Diabetes_binary",
    predictionCol="prediction",
    metricName="f1"
)

evaluator_accuracy = MulticlassClassificationEvaluator(
    labelCol="Diabetes_binary",
    predictionCol="prediction",
    metricName="accuracy"
)

evaluator_auc = BinaryClassificationEvaluator(
    labelCol="Diabetes_binary",
    rawPredictionCol="rawPrediction",
    metricName="areaUnderROC"
)

results = []
lr_configs = [
    {"maxIter": 10, "regParam": 0.01, "elasticNetParam": 0.0},
    {"maxIter": 20, "regParam": 0.1, "elasticNetParam": 0.5},
    {"maxIter": 30, "regParam": 0.3, "elasticNetParam": 1.0}
]

for i, config in enumerate(lr_configs, 1):
    print(f"\nЛР Конфигурација {i}: {config}")
    start_time = time.time()

    lr = LogisticRegression(
        featuresCol="features",
        labelCol="Diabetes_binary",
        **config
    )

    pipeline = Pipeline(stages=[assembler, scaler, lr])
    model = pipeline.fit(train_df)
    predictions = model.transform(test_df)

    f1 = evaluator_f1.evaluate(predictions)
    accuracy = evaluator_accuracy.evaluate(predictions)
    auc = evaluator_auc.evaluate(predictions)
    training_time = time.time() - start_time

    print(f"  F1 Score: {f1:.4f}")
    print(f"   Accuracy: {accuracy:.4f}")
    print(f"   AUC: {auc:.4f}")
    print(f"   Време: {training_time:.2f}s")

    results.append({
        'Model': f'LogisticRegression_{i}',
        'Config': str(config),
        'F1': f1,
        'Accuracy': accuracy,
        'AUC': auc,
        'Time': training_time,
        'Pipeline': model
    })

rf_configs = [
    {"numTrees": 10, "maxDepth": 5, "maxBins": 32},
    {"numTrees": 20, "maxDepth": 10, "maxBins": 32},
    {"numTrees": 50, "maxDepth": 15, "maxBins": 64}
]

for i, config in enumerate(rf_configs, 1):
    print(f"\nРФ Конфигурација {i}: {config}")
    start_time = time.time()

    rf = RandomForestClassifier(
        featuresCol="features",
        labelCol="Diabetes_binary",
        **config,
        seed=42
    )

    pipeline = Pipeline(stages=[assembler, scaler, rf])
    model = pipeline.fit(train_df)
    predictions = model.transform(test_df)

    f1 = evaluator_f1.evaluate(predictions)
    accuracy = evaluator_accuracy.evaluate(predictions)
    auc = evaluator_auc.evaluate(predictions)
    training_time = time.time() - start_time

    print(f"   F1 Score: {f1:.4f}")
    print(f"   Accuracy: {accuracy:.4f}")
    print(f"   AUC: {auc:.4f}")
    print(f"   Време: {training_time:.2f}s")

    results.append({
        'Model': f'RandomForest_{i}',
        'Config': str(config),
        'F1': f1,
        'Accuracy': accuracy,
        'AUC': auc,
        'Time': training_time,
        'Pipeline': model
    })

gbt_configs = [
    {"maxIter": 10, "maxDepth": 3, "stepSize": 0.1},
    {"maxIter": 20, "maxDepth": 5, "stepSize": 0.1},
    {"maxIter": 30, "maxDepth": 7, "stepSize": 0.05}
]

for i, config in enumerate(gbt_configs, 1):
    print(f"\nГБТ Конфигурација {i}: {config}")
    start_time = time.time()

    gbt = GBTClassifier(
        featuresCol="features",
        labelCol="Diabetes_binary",
        **config,
        seed=42
    )

    pipeline = Pipeline(stages=[assembler, scaler, gbt])
    model = pipeline.fit(train_df)
    predictions = model.transform(test_df)

    f1 = evaluator_f1.evaluate(predictions)
    accuracy = evaluator_accuracy.evaluate(predictions)
    auc = evaluator_auc.evaluate(predictions)
    training_time = time.time() - start_time

    print(f"  F1 Score: {f1:.4f}")
    print(f"   Accuracy: {accuracy:.4f}")
    print(f"   AUC: {auc:.4f}")
    print(f"   Време: {training_time:.2f}s")

    results.append({
        'Model': f'GBT_{i}',
        'Config': str(config),
        'F1': f1,
        'Accuracy': accuracy,
        'AUC': auc,
        'Time': training_time,
        'Pipeline': model
    })
results_df = pd.DataFrame([{k: v for k, v in r.items() if k != 'Pipeline'} for r in results])
results_df = results_df.sort_values('F1', ascending=False)
print(results_df.to_string(index=False))

best_result = max(results, key=lambda x: x['F1'])
print(f"  Најдобар Модел: {best_result['Model']}")
print(f"  Конфигурација: {best_result['Config']}")
print(f"  F1 Score: {best_result['F1']:.4f}")
print(f"  Accuracy: {best_result['Accuracy']:.4f}")
print(f"  AUC: {best_result['AUC']:.4f}")

os.makedirs('models', exist_ok=True)

model_path = 'models/best_diabetes_model'
best_result['Pipeline'].write().overwrite().save(model_path)
results_df.to_csv('models/model_comparison.csv', index=False)

feature_info = {
    'feature_columns': feature_cols,
    'label_column': 'Diabetes_binary',
    'best_model': best_result['Model'],
    'best_f1': best_result['F1']
}

with open('models/feature_info.json', 'w') as f:
    json.dump(feature_info, f, indent=2)
spark.stop()