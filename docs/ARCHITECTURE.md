# System Architecture

## Data and Models

The pipeline downloads NYC TLC records, cleans invalid observations, and builds
two tables with different grains. Fare keeps one trip per row; demand creates
one pickup-zone/hour row including zero-count hours. Demand history is shifted
before lag and rolling features are calculated. Both branches use chronological
80/10/10 row splits by default.

Training compares XGBoost and LightGBM using validation RMSE. Each estimator
logs parameters, validation/test scores and its model in MLflow. The selected
winner receives SHAP plots and a model card. The training command registers
winners by default; `--no-register` skips registration while retaining tracked
runs and artifacts. SQLite holds metadata; `mlruns/` holds artifact files.

## Serving

The API loads three registered models (demand, fare and booking-time fare) and
the dense demand history into a shared service. Typed requests call reusable
inference functions. The dashboard uses HTTP rather than implementing a second
prediction system.

Fares are answered by the booking-time model when the request has no trip
duration, and by the fare model when it does. Demand is routed by horizon: the
model forecasts the first two hours after the stored history, feeding each
forecast back in as the next hour's lag, and later hours use the count at the
same hour one week earlier. Batch forecasting follows the same routing and
appends its results to SQLite.

```mermaid
flowchart LR
    TLC[NYC TLC data] --> Pipeline[Clean and create features]
    Pipeline --> Training[Train and evaluate]
    Training --> Registry[MLflow models and artifacts]
    Registry --> API[FastAPI]
    Pipeline --> History[Hourly demand history]
    History --> API
    Dashboard[Streamlit] --> API
    Registry --> Analysis[SHAP and subgroup reports]
    Analysis --> Dashboard
    API --> Capture[Prediction capture]
    Capture --> Drift[Compare available feature distributions]
```

## Evidence and Automation

The API emits prediction capture events; managed monitoring can transport and
analyze them when cloud infrastructure is explicitly configured. The local
drift generator uses controlled samples instead. Numeric features are flagged
on PSI, with the KS test reported for context. Category features, hour and day
of week are flagged only when PSI and a chi-square test agree. Input drift alone
is not accuracy loss, and performance measurement requires correctly matched
actual outcomes.

The optional retraining pipeline coordinates training, evaluation, quality gates
and an explicitly authorized release. Scheduled runs pass deployment permission
as false. There is no direct drift-alarm-to-retraining trigger in the template.

For AWS, ECR stores images and ECS Fargate runs the API and the dashboard.
CloudFront serves both over HTTPS and forwards requests to their load balancers.
CodeBuild can lint/test, build, push and request an ECS update. Build success
alone does not prove stability; use separate runtime checks. Local operation
does not require any of these cloud services.