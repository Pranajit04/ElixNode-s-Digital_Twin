from agent.core_agent import IndustrialAIAgent


if __name__ == "__main__":
    agent = IndustrialAIAgent()

    normal_data = {
        "vibration": 0.6,
        "bearing_temp": 68,
        "load": 72,
        "current": 118,
        "acoustic": 46,
    }

    risky_data = {
        "vibration": 1.9,
        "bearing_temp": 95,
        "load": 88,
        "current": 148,
        "acoustic": 72,
    }

    print("=== NORMAL TEST ===")
    print(agent.process_data(normal_data))

    print("\n=== RISKY TEST ===")
    print(agent.process_data(risky_data))
