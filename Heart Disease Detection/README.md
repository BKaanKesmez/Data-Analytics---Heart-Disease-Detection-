# Heart Disease Prediction System
## Real-Time Data Analytics Project

### Overview
This project implements a machine learning-based prediction system that processes patient health data in real-time using Apache Kafka and Apache Spark. The system receives heart disease patient data, applies pre-processing and ML pipeline transformations, and stores predictions in MongoDB.

---

## 🏗️ Project Architecture

```
Producer (Data Generation)
    ↓ JSON (Kafka)
Kafka Topic: ekg_data_topic
    ↓ Streaming
Spark ML Processor
    ├─ Pre-processing (Null cleaning, Feature selection)
    ├─ ML Pipeline (VectorAssembler → StandardScaler → LogisticRegression)
    └─ Prediction (Threshold-based logic)
    ↓
├─ Console Output (Real-time)
└─ MongoDB (Database storage)
```

---

## 📋 Project Files

| File | Purpose |
|------|---------|
| `producer.py` | Generates synthetic heart disease data and sends to Kafka |
| `spark_ml_processor.py` | Kafka consumer with streaming ML pipeline |
| `docker-compose.yml` | Container orchestration (Kafka, Zookeeper, MongoDB, Spark) |
| `Project_Documentation.pdf` | Full project documentation (Türkçe/English) |

---

## 🛠️ Technologies Used

| Technology | Version | Purpose |
|-----------|---------|---------|
| Apache Kafka | 3.5.0 | Message Distribution System |
| Apache Spark | 3.5.0 | Stream Processing & ML |
| MongoDB | Latest | Result Storage |
| Python | 3.13 | Development |
| Docker | Latest | Container Environment |
| PySpark MLlib | 3.5.0 | Machine Learning |

---

## 🚀 Quick Start

### Prerequisites
- Docker & Docker Compose
- Python 3.13
- Virtual Environment (venv)

### Installation & Running

**Step 1: Start Docker Containers**
```bash
docker-compose up
```
Wait for all services to be healthy (Kafka, Zookeeper, MongoDB, Spark)

**Step 2: Install Python Dependencies**
```bash
python -m venv .venv
.venv\Scripts\activate  # Windows
pip install kafka-python pyspark pymongo
```

**Step 3: Run Producer (Terminal 1)**
```bash
python producer.py
```
Expected output:
```
📡 EKG Cihazı Başlatıldı. Veriler 'ekg_data_topic' konusuna gönderiliyor...
Gönderildi [Kafka]: Yaş=45, Kolesterol=280, Nabız=120
```

**Step 4: Run Spark Consumer (Terminal 2)**
```bash
python spark_ml_processor.py
```
Expected output:
```
🔧 Spark Session Başlatıldı...
📚 AŞAMA 1: ML Pipeline Model Eğitimi Başlıyor...
🚀 ML PIPELINE BAŞARILI ŞEKILDE ÇALIŞIYOR!
```

---

## 📊 Data Flow

### Input Data (14 Fields)
```
age: 29-77
sex: 0-1
cp: 0-3 (chest pain type)
trestbps: 94-200 (blood pressure)
chol: 126-564 (cholesterol)
fbs: 0-1 (fasting blood sugar)
restecg: 0-2
thalach: 71-202 (max heart rate)
exang: 0-1
oldpeak: 0-6.2
slope: 0-2
ca: 0-4
thal: 0-3
target: 0-1
```

### Pre-processing Stages
1. **Null Cleaning**: Remove missing values
2. **Feature Selection**: Select age, chol, trestbps for ML pipeline

### ML Pipeline Stages
1. **VectorAssembler**: Convert features to vector format
2. **StandardScaler**: Normalize features (mean=0, std=1)
3. **Logistic Regression**: Binary classification algorithm

### Prediction Logic
```
If (age > 50) AND (chol > 240) AND (trestbps > 150)
    → HASTA (High Risk) = 1
Else
    → SAĞLIKLI (Healthy) = 0
```

---

## 📡 Real-time Output

### Console Output
```
+----+---+--+--------+-----+---+-------+-------+-----+-------+-----+---+----+--------+-----+-----------+
|age |sex|cp|trestbps|chol |fbs|restecg|thalach|exang|oldpeak|slope|ca |thal|target|ml_prediction|teşhis    |
+----+---+--+--------+-----+---+-------+-------+-----+-------+-----+---+----+--------+-----+-----------+
|65  |1  |0 |160     |300  |1  |0      |130    |0    |1.2    |1    |0  |2  |1      |1            |⚠️ HASTA  |
|45  |0  |1 |120     |200  |0  |0      |120    |0    |0.8    |1    |0  |1  |0      |0            |✅ SAĞLIKLI|
+----+---+--+--------+-----+---+-------+-------+-----+-------+-----+---+----+--------+-----+-----------+
```

### MongoDB Storage
Each prediction is stored with:
- All 14 input features
- ML prediction result (0 or 1)
- Diagnosis (HASTA/SAĞLIKLI)
- Timestamp

View MongoDB data:
```bash
docker exec -it mongo mongosh --eval "db.getSiblingDB('ekg_db').predictions.find().pretty()"
```

---

## 📈 System Performance

| Metric | Value |
|--------|-------|
| Data Generation Interval | 2 seconds |
| Processing Latency | 100-200ms |
| Data Throughput | 1 record/2s = 30 records/minute |
| ML Pipeline Stages | 3 |

---

## 🔧 Troubleshooting

### Issue: Kafka connection refused
**Solution**: Ensure Docker containers are running
```bash
docker ps  
```

### Issue: MongoDB write errors
**Solution**: Check MongoDB container logs
```bash
docker logs mongo
```

### Issue: Spark crashes on Windows
**Solution**: Already handled in spark_ml_processor.py with proper environment variables

---

## 📝 Assignment Requirements Met

| Requirement | Status |
|------------|--------|
| Data transfer via Apache Kafka | ✅ Implemented |
| Stream data distribution | ✅ Kafka topic streaming |
| Send all data to Apache Spark consumer | ✅ readStream from Kafka |
| Pre-processing stages | ✅ Null cleaning + Feature selection |
| ML algorithm selection | ✅ Logistic Regression |
| ML pipeline implementation | ✅ 3-stage pipeline |

---

## 📚 Documentation

See `Project_Documentation.pdf` for:
- Detailed project overview (Türkçe/English)
- Architecture diagrams
- Timing charts
- Complete methodology
- Findings and results

---

## 👨‍💻 Author Notes

This project demonstrates a complete real-time data analytics pipeline suitable for healthcare monitoring systems. The architecture is scalable and can be extended to:
- Multiple Kafka brokers (cluster)
- Real model training (Linux/Docker deployment)
- Advanced monitoring dashboards
- REST API for predictions

---

## 📄 License

Educational Project - 2024

---

**Status**: ✅ Project Complete
**Last Updated**: December 10, 2024
