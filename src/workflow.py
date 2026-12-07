
from prefect import flow, task
import subprocess
import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent


@task(name="Solar Power Model Training")
def train_model():

    print("Starting Solar Power Classification Pipeline...")

    result = subprocess.run(
        [sys.executable, "-m", "src.ci_validation"],
        cwd=PROJECT_DIR,
        capture_output=True,
        text=True
    )

    print(result.stdout)

    if result.returncode != 0:
        print(result.stderr)
        raise RuntimeError("Model training failed")

    print("Model training completed successfully!")

    return "Training completed"


@flow(name="Solar Power Classification MLOps Pipeline")
def solar_power_pipeline():

    print("Starting Prefect Workflow")

    result = train_model()

    print(result)
    print("Prefect Workflow Completed Successfully!")

    return result


if __name__ == "__main__":
    solar_power_pipeline()
