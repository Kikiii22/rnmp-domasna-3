import pandas as pd
import json
import time
from kafka import KafkaProducer
from kafka.errors import KafkaError
import sys

KAFKA_BROKER = 'localhost:9092'
KAFKA_TOPIC = 'health_data'
DATA_FILE = 'data/online.csv'
DELAY_SECONDS = 0
try:
    producer = KafkaProducer(
        bootstrap_servers=[KAFKA_BROKER],
        value_serializer=lambda v: json.dumps(v).encode('utf-8'),
        acks='all',
        retries=3,
        max_in_flight_requests_per_connection=1
    )
except Exception as e:
    print(f"Грешка при поврзување: {e}")
    sys.exit(1)

try:
    df = pd.read_csv(DATA_FILE)
except Exception as e:
    sys.exit(1)

sent_count = 0
error_count = 0

try:
    for index, row in df.iterrows():
        record = row.drop('Diabetes_binary').to_dict()
        message = {
            'record_id': index,
            'timestamp': time.time(),
            'data': record
        }

        try:
            future = producer.send(KAFKA_TOPIC, value=message)
            result = future.get(timeout=10)
            sent_count += 1

            if sent_count % 100 == 0:
                print(f"Пратени: {sent_count}/{len(df)} записи ({sent_count / len(df) * 100:.1f}%)")
            time.sleep(DELAY_SECONDS)

        except KafkaError as e:
            error_count += 1
            print(f"Грешка при праќање на запис {index}: {e}")
finally:
    producer.flush()
    producer.close()
