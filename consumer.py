from kafka import KafkaConsumer
import json
import sys

KAFKA_BROKER = 'localhost:9092'
KAFKA_TOPIC = 'health_data_predicted'

try:
    consumer = KafkaConsumer(
        KAFKA_TOPIC,
        bootstrap_servers=[KAFKA_BROKER],
        value_deserializer=lambda m: json.loads(m.decode('utf-8')),
        auto_offset_reset='earliest',
        enable_auto_commit=True,
        group_id='diabetes-consumer-group'
    )
    print("✓ Поврзан! Чека на пораки...\n")
    count = 0
    diabetes_count = 0
    no_diabetes_count = 0

    for message in consumer:
        count += 1
        data = message.value

        prediction = data.get('predicted_diabetes', -1)
        record_id = data.get('record_id', 'N/A')

        if prediction == 1:
            diabetes_count += 1
            status = " ДИЈАБЕТЕС"
        elif prediction == 0:
            no_diabetes_count += 1
            status = "ЗДРАВО"
        else:
            status = " НЕПОЗНАТО"

        print(f"#{count} | Record ID: {record_id:5} | Предикција: {status}")

        if count % 50 == 0:
            print("\n" + "-" * 60)
            print(f" Статистика досега:")
            print(f"   Вкупно: {count}")
            print(f"    Дијабетес: {diabetes_count} ({diabetes_count / count * 100:.1f}%)")
            print(f"   Здраво: {no_diabetes_count} ({no_diabetes_count / count * 100:.1f}%)")
            print("-" * 60 + "\n")

except KeyboardInterrupt:
    print("\n\n  Прекинато од корисникот!")
    print(f"  Вкупно прочитани пораки: {count:,}")
    print(f"   Дијабетес: {diabetes_count:,} ({diabetes_count / count * 100:.1f}%)")
    print(f"   Здраво: {no_diabetes_count:,} ({no_diabetes_count / count * 100:.1f}%)")

except Exception as e:
    print(f"\n Грешка: {e}")
    sys.exit(1)