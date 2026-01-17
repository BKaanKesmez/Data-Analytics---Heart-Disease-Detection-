import time
import json
import csv
from kafka import KafkaProducer

producer = KafkaProducer(
    bootstrap_servers=['localhost:9092'],
    value_serializer=lambda x: json.dumps(x).encode('utf-8')
)

TOPIC_NAME = 'ekg_data_topic'
CSV_FILE = 'heart.csv'

print(f"📡 ECG Machine Started. Data source: Kaggle Heart Disease Dataset (heart.csv)")
print(f"📤 Datas are sending to '{TOPIC_NAME}' topic...")
print("=" * 70)

try:
    data_rows = []
    with open(CSV_FILE, 'r', encoding='utf-8') as csvfile:
        reader = csv.DictReader(csvfile)
        fieldnames = reader.fieldnames
        for row in reader:
            record = {}
            for key, value in row.items():
                try:
                    if '.' in str(value):
                        record[key] = float(value)
                    else:
                        record[key] = int(value)
                except ValueError:
                    record[key] = value
            data_rows.append(record)
    
    print(f"✅ Dataset loaded: {len(data_rows)} records")
    print(f"✅ Features: {fieldnames}")
    print("=" * 70 + "\n")
except FileNotFoundError:
    print(f"❌ Error: {CSV_FILE} not found!")
    print("   Please ensure heart.csv is in the same directory as producer.py")
    exit(1)

data_index = 0

try:
    while True:
        record = data_rows[data_index % len(data_rows)]
        data_index += 1
        
        # Veriyi JSON formatına dönüştür
        ekg_verisi = {
            "age": int(record.get('age', 0)),
            "sex": int(record.get('sex', 0)),
            "cp": int(record.get('cp', 0)),
            "trestbps": int(record.get('trestbps', 0)),
            "chol": int(record.get('chol', 0)),
            "fbs": int(record.get('fbs', 0)),
            "restecg": int(record.get('restecg', 0)),
            "thalach": int(record.get('thalach', 0)),
            "exang": int(record.get('exang', 0)),
            "oldpeak": float(record.get('oldpeak', 0)),
            "slope": int(record.get('slope', 0)),
            "ca": int(record.get('ca', 0)),
            "thal": int(record.get('thal', 0)),
            "target": int(record.get('target', 0))
        }
        
        producer.send(TOPIC_NAME, value=ekg_verisi)
        
        print(f"Sent [Kafka #{data_index+1}]: Age={ekg_verisi['age']}, Cholesterol={ekg_verisi['chol']}, "
              f"Pulse={ekg_verisi['thalach']}, Target={ekg_verisi['target']}")
        
        data_index += 1
        
        time.sleep(2)

except KeyboardInterrupt:
    print("\n🛑 Data flow is stopped.")
    print(f"📊 Total records sent: {data_index}")
