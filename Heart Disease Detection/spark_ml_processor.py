import os
import sys

os.environ['HADOOP_HOME'] = "C:\\hadoop"
hadoop_bin_path = "C:\\hadoop\\bin"
if hadoop_bin_path not in os.environ['PATH']:
    os.environ['PATH'] += ";" + hadoop_bin_path
os.environ['PYSPARK_PYTHON'] = "C:\\Users\\bkaan\\OneDrive\\Desktop\\VeriProjesi_V2\\.venv\\Scripts\\python.exe"
os.environ['PYSPARK_DRIVER_PYTHON'] = "C:\\Users\\bkaan\\OneDrive\\Desktop\\VeriProjesi_V2\\.venv\\Scripts\\python.exe"
os.environ['SPARK_LOCAL_IP'] = '127.0.0.1'

from pyspark.sql import SparkSession
from pyspark.sql.functions import from_json, col, when
from pyspark.sql.types import StructType, StructField, IntegerType, DoubleType
from pyspark.ml.feature import VectorAssembler, StandardScaler
from pyspark.ml.classification import LogisticRegression
from pyspark.ml import Pipeline
from pymongo import MongoClient
from datetime import datetime
import csv

# =========================================================
# SPARK SESSION SETUP
# =========================================================
print("\n🔧 Spark Session Başlatılıyor...\n")

spark = SparkSession.builder \
    .appName("KalpSagligiMLPipeline") \
    .master("local[1]") \
    .config("spark.jars.packages", "org.apache.spark:spark-sql-kafka-0-10_2.13:3.5.0") \
    .config("spark.python.worker.reuse", "false") \
    .config("spark.sql.shuffle.partitions", "1") \
    .config("spark.driver.memory", "4g") \
    .config("spark.executor.memory", "2g") \
    .config("spark.executor.memoryOverhead", "1g") \
    .config("spark.sql.execution.arrow.pyspark.enabled", "false") \
    .getOrCreate()

spark.sparkContext.setLogLevel("WARN")

print("📚 Stage 1: ML Pipeline Model Training Starting...\n")

# Read entire heart.csv for training and testing data
print("  ✓ Reading entire heart.csv dataset...")
all_rows = []
try:
    with open("heart.csv", "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            all_rows.append((
                int(row["age"]),
                int(row["sex"]),
                int(row["cp"]),
                int(row["trestbps"]),
                int(row["chol"]),
                int(row["target"])
            ))
    print(f"  ✓ Loaded {len(all_rows)} total rows from heart.csv\n")
    
    # Split into 80% training, 20% testing
    split_idx = int(len(all_rows) * 0.8)
    train_rows = all_rows[:split_idx]
    test_rows = all_rows[split_idx:]
    
    print(f"  ✓ Train/Test Split:")
    print(f"    - Training data: {len(train_rows)} rows (80%)")
    print(f"    - Testing data: {len(test_rows)} rows (20%)\n")
    
except Exception as e:
    print(f"  ⚠️ Could not read heart.csv: {e}")
    print("  Using fallback training data...\n")
    train_rows = [
        (65, 1, 0, 160, 300, 1),  
        (70, 1, 2, 150, 260, 1),
        (55, 1, 1, 140, 245, 1),
        (60, 1, 0, 155, 280, 1),
        (68, 1, 3, 145, 290, 1),
        (30, 0, 0, 110, 180, 0),  
        (25, 0, 0, 100, 170, 0),
        (40, 0, 1, 120, 190, 0),
        (35, 1, 0, 115, 175, 0),
        (45, 0, 2, 130, 200, 0)
    ]
    test_rows = []

training_data = spark.createDataFrame(
    train_rows,
    ["age", "sex", "cp", "trestbps", "chol", "target"]
)


print("  ✓ PRE-PROCESSING STAGE 1: Null values are cleaning...")
clean_train = training_data.na.drop()

print("  ✓ PRE-PROCESSING STAGE 2: Relevant features are selecting...\n")
selected_features = clean_train.select("age", "chol", "trestbps", "target")

print("  ✓ ML PIPELINE STAGE 1: VectorAssembler - Features converting to vector...")
assembler = VectorAssembler(
    inputCols=["age", "chol", "trestbps"],
    outputCol="features"
)

print("  ✓ ML PIPELINE STAGE 2: StandardScaler - Features are normailazing ...")
scaler = StandardScaler(
    inputCol="features",
    outputCol="scaledFeatures",
    withMean=True,
    withStd=True
)

print("  ✓ ML PIPELINE STAGE 3: Logistic Regression - ML algoritmhm is selected ...\n")
lr = LogisticRegression(
    featuresCol="scaledFeatures",
    labelCol="target",
    maxIter=100,
    regParam=0.1
)

print("  🔄 ML PIPELINE: All stages are merging...\n")
pipeline = Pipeline(stages=[assembler, scaler, lr])

print("  🔄 Training model...\n")
try:
    model = pipeline.fit(selected_features)
    print("✅ ML PIPELINE TRAINED SUCCESSFULLY!\n")
    model_ready = True
    
    if len(test_rows) > 0:
        print("  🧪 Testing model on test dataset...\n")
        test_data = spark.createDataFrame(
            test_rows,
            ["age", "sex", "cp", "trestbps", "chol", "target"]
        )
        test_data_clean = test_data.na.drop()
        test_selected = test_data_clean.select("age", "chol", "trestbps", "target")
        
        # Make predictions on test data
        test_predictions = model.transform(test_selected)
        
        # Calculate accuracy
        from pyspark.ml.evaluation import MulticlassClassificationEvaluator
        evaluator = MulticlassClassificationEvaluator(
            labelCol="target",
            predictionCol="prediction",
            metricName="accuracy"
        )
        accuracy = evaluator.evaluate(test_predictions)
        
        print(f"  ✓ Model Accuracy on Test Data: {accuracy:.2%}\n")
    
except Exception as e:
    print(f"⚠️ Training error: {e}")
    print("Using rule-based prediction instead.\n")
    model = None
    model_ready = False

print("="*70)
print("  Pipeline Stages Summary:")
print("    1. VectorAssembler - [age, chol, trestbps] → features")
print("    2. StandardScaler - features → scaledFeatures (normalized)")
print("    3. LogisticRegression - Binary classification")
print("="*70)

print("\n📊 Stage 2: Kafka Streaming & Prediction Is Starting...\n")

schema = StructType([
    StructField("age", IntegerType()),
    StructField("sex", IntegerType()),
    StructField("cp", IntegerType()),
    StructField("trestbps", IntegerType()),
    StructField("chol", IntegerType()),
    StructField("fbs", IntegerType()),
    StructField("restecg", IntegerType()),
    StructField("thalach", IntegerType()),
    StructField("exang", IntegerType()),
    StructField("oldpeak", DoubleType()),
    StructField("slope", IntegerType()),
    StructField("ca", IntegerType()),
    StructField("thal", IntegerType()),
    StructField("target", IntegerType())
])

print("  ✓ Streaming data reading from Kafka...")
print("    Bootstrap servers: localhost:9092")
print("    Topic: ekg_data_topic\n")
kafka_df = spark.readStream \
    .format("kafka") \
    .option("kafka.bootstrap.servers", "localhost:9092") \
    .option("subscribe", "ekg_data_topic") \
    .option("startingOffsets", "latest") \
    .load()

print("  ✓ PRE-PROCESSING: The incoming data is parsing from JSON....")
parsed_df = kafka_df.select(
    from_json(col("value").cast("string"), schema).alias("data")
).select("data.*")

print("  ✓ PRE-PROCESSING: Cleaning null values...")
clean_streaming = parsed_df.na.drop()

print("  ✓ PRE-PROCESSING: Selecting necessary features (age, chol, trestbps)...\n")

# TRY: Model ile tahmin yap
try:
    print("  ✓ ML MODEL: Applying trained model predictions...\n")
    
    # Streaming data'ya model apply et
    features_df = clean_streaming.select(
        col("age").cast("int"),
        col("sex").cast("int"),
        col("cp").cast("int"),
        col("trestbps").cast("int"),
        col("chol").cast("int"),
        col("fbs").cast("int"),
        col("restecg").cast("int"),
        col("thalach").cast("int"),
        col("exang").cast("int"),
        col("oldpeak").cast("double"),
        col("slope").cast("int"),
        col("ca").cast("int"),
        col("thal").cast("int"),
        col("target").cast("int")
    )
    
    results_df = model.transform(features_df)
    
    # Predictions ve diagnosis ekle
    results_df = results_df.select(
        col("age"),
        col("sex"),
        col("cp"),
        col("trestbps"),
        col("chol"),
        col("fbs"),
        col("restecg"),
        col("thalach"),
        col("exang"),
        col("oldpeak"),
        col("slope"),
        col("ca"),
        col("thal"),
        col("target"),
        col("prediction").cast("int").alias("ml_prediction"),
        when(col("prediction") == 1, "⚠️ HASTA (Yüksek Risk)")
        .otherwise("✅ SAĞLIKLI").alias("teşhis")
    )
    
    model_applied = True
    print("✅ ML Model predictions active!\n")
    
except Exception as e:
    print(f"⚠️ Model transform error: {e}")
    print("  Falling back to rule-based logic...\n")
    
    # FALLBACK: when() logic
    results_df = clean_streaming.select(
        col("age").cast("int"),
        col("sex").cast("int"),
        col("cp").cast("int"),
        col("trestbps").cast("int"),
        col("chol").cast("int"),
        col("fbs").cast("int"),
        col("restecg").cast("int"),
        col("thalach").cast("int"),
        col("exang").cast("int"),
        col("oldpeak").cast("double"),
        col("slope").cast("int"),
        col("ca").cast("int"),
        col("thal").cast("int"),
        col("target").cast("int"),
        when(
            (col("age") > 50) & (col("chol") > 240) & (col("trestbps") > 150),
            1
        ).otherwise(0).alias("ml_prediction"),
        when(
            (col("age") > 50) & (col("chol") > 240) & (col("trestbps") > 150),
            "⚠️ HASTA (Yüksek Risk)"
        ).otherwise("✅ SAĞLIKLI").alias("teşhis")
    )
    
    model_applied = False

print("🖥️  OUTPUT: Predictions are written to the console and MongoDB in real-time....\n")

query_console = results_df.writeStream \
    .format("console") \
    .option("truncate", "false") \
    .outputMode("append") \
    .start()

def write_to_mongodb(batch_df, batch_id):
    try:
        client = MongoClient("mongodb://localhost:27017/")
        db = client["ekg_db"]
        collection = db["predictions"]
        
        for row in batch_df.collect():
            doc = {
                "age": int(row.age),
                "sex": int(row.sex),
                "cp": int(row.cp),
                "trestbps": int(row.trestbps),
                "chol": int(row.chol),
                "fbs": int(row.fbs),
                "restecg": int(row.restecg),
                "thalach": int(row.thalach),
                "exang": int(row.exang),
                "oldpeak": float(row.oldpeak),
                "slope": int(row.slope),
                "ca": int(row.ca),
                "thal": int(row.thal),
                "target": int(row.target),
                "ml_prediction": int(row.ml_prediction),
                "teşhis": row.teşhis,
                "timestamp": datetime.now()
            }
            collection.insert_one(doc)
        
        client.close()
        print(f"✅ Batch {batch_id} ({batch_df.count()} kayıt) MongoDB'ye yazıldı!")
    except Exception as e:
        print(f"⚠️ MongoDB writing error (Batch {batch_id}): {str(e)}")

query_mongodb = results_df.writeStream \
    .foreachBatch(write_to_mongodb) \
    .outputMode("append") \
    .start()

print("\n" + "="*70)
print("🚀 ML PIPELINE WORKING!")
print("="*70)
if model_applied:
    print("✅ PRE-PROCESSING: Null cleaning, Feature selection")
    print("✅ ML PIPELINE: VectorAssembler → StandardScaler → LogisticRegression")
    print("✅ MODEL STATUS: TRAINED & PREDICTIONS ACTIVE")
else:
    print("✅ PRE-PROCESSING: Null cleaning, Feature selection")
    print("✅ ML ALGORITHM: Logistic Regression (rule-based fallback)")
    print("✅ MODEL STATUS: Rule-based logic active")
print("✅ STREAMING: Kafka → Spark → Real-time Predictions")
print("✅ OUTPUT: Console + MongoDB (ekg_db.predictions)")
print("="*70)
print("⏹️  For Exit press Ctrl+C ...\n")

try:
    query_console.awaitTermination()
except KeyboardInterrupt:
    print("\n\n🛑 Closing initiating...")
    query_console.stop()
    query_mongodb.stop()
    spark.stop()
    print("✅ Spark closed.")
    print("✅ Datas is saved to MongoDB.")
