# Solar Power Output Classification (MLOps)

Classifies solar power output as **low**, **medium** or **high** from weather and panel readings.

**Tools:** scikit-learn, MLflow, Prefect, FastAPI, Docker, GitHub Actions

## Input features

`solar_irradiance_wm2`, `temperature_c`, `cloud_cover_pct`, `humidity_pct`, `wind_speed_kmh`, `panel_tilt_degrees`

## Results

| Model | Accuracy | Macro precision | Macro recall | Macro F1 |
|---|---|---|---|---|
| Logistic Regression | 0.800 | 0.724 | 0.629 | 0.662 |
| Random Forest | 0.785 | 0.725 | 0.587 | 0.614 |

Logistic Regression was selected (highest macro F1) and saved as `best_model.pkl`. The classes are imbalanced, and the **high** class is the hardest to predict.

## 1. Data and model evaluation

![Class distribution](output_files/a/1.png)
![Evaluation metrics](output_files/a/2.png)
![Confusion matrices](output_files/a/3.png)
![Model comparison](output_files/a/4.png)

## 2. MLflow experiment tracking

![Experiments](output_files/b/1.png)
![Training runs](output_files/b/2.png)
![Random Forest metrics](output_files/b/3.png)
![Logistic Regression metrics](output_files/b/4.png)

## 3. Prefect pipeline

![Flow run](output_files/c/1.png)
![Task run](output_files/c/2.png)

## 4. GitHub repository and CI/CD

![Repository](output_files/d/1.png)
![CI and CD runs](output_files/d/2.png)

## 5. FastAPI and Docker deployment

![API running](output_files/e/3.png)
![Prediction request](output_files/e/1.png)
![Prediction response](output_files/e/2.png)
![Docker images](output_files/e/5.png)
![Running container](output_files/e/4.png)

## How to run

```bash
docker build -t solar-power-classification .
docker run -d -p 8000:8000 --name solar-api solar-power-classification
```

Open http://127.0.0.1:8000/docs and send this to `/predict`:

```json
{
  "solar_irradiance_wm2": 645.1,
  "temperature_c": 55.0,
  "cloud_cover_pct": 26.9,
  "humidity_pct": 57.6,
  "wind_speed_kmh": 24.8,
  "panel_tilt_degrees": 14.7
}
```
