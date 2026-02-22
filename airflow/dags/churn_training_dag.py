from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.python import PythonOperator

from src.simulate_new_data import simulate_month
import subprocess

default_args = {
    "retries": 1,
    "retry_delay": timedelta(minutes=5),
}

with DAG(
    dag_id="churn_training_pipeline",
    start_date=datetime(2026, 1, 1),
    schedule="@monthly",
    catchup=False,
    default_args=default_args,
) as dag:

    simulate_data = PythonOperator(
        task_id="simulate_month",
        python_callable=simulate_month,
        op_kwargs={"execution_date": "{{ ds }}"},
    )

    train_model = PythonOperator(
        task_id="train_model",
        python_callable=lambda: subprocess.check_call(
            ["python", "-m", "src.training.train_model"]
        ),
    )

    simulate_data >> train_model