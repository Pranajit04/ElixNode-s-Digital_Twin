# ElixNode's Digital_Twin for Industrial Predictive Maintenance

An example predictive-maintenance agent for ElixNode's Digital_Twin.

## Project Structure

```text
ai-digital-twin-agent/
├── data/
│   ├── scada_data.csv
│   └── simulator.py
├── agent/
│   ├── __init__.py
│   ├── models.py
│   └── core_agent.py
├── api/
│   ├── __init__.py
│   └── main.py
├── models/
├── dashboard/
├── requirements.txt
├── generate_data_and_train.py
├── test_agent.py
├── run_api.py
└── README.md
```

## Features

- Simulated sensor data generation
- Anomaly detection with Isolation Forest
- Digital fingerprint reconstruction error using a compact autoencoder model
- Bearing-risk estimation
- Safety scoring and prescriptive recommendations
- FastAPI endpoint for real-time prediction

## How to Run

1. Install dependencies:

```bash
pip install -r requirements.txt
```

2. Generate data and train models:

```bash
python generate_data_and_train.py
```

3. Run a quick local test:

```bash
python test_agent.py
```

4. Start the API:

```bash
python run_api.py
```

The prediction endpoint will be available at `http://localhost:8000/predict`.

## Example Request

```json
{
  "vibration": 0.6,
  "bearing_temp": 68,
  "load": 72,
  "current": 118,
  "acoustic": 46
}
```

## Notes

- Run training once before using `test_agent.py` or the API.
- If models are missing, the API returns a helpful startup error message.
