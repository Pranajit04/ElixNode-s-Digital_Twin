import os

from agent.models import AIModels
from data.simulator import generate_scada_data


if __name__ == "__main__":
    os.makedirs("models", exist_ok=True)
    os.makedirs("data", exist_ok=True)

    print("Generating simulated SCADA data...")
    generate_scada_data(12000)

    print("Training all AI models...")
    models = AIModels()
    models.train_all()

    print("\nSetup complete! You can now run `python test_agent.py` or the API.")
