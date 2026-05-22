def evaluate(prediction, expected):
    pred = prediction.lower()

    return {
        "diagnosis_accuracy": expected.lower() in pred,
        "mentions_risk": "risk" in pred or "life-threatening" in pred,
        "reasoning_present": "because" in pred or "due to" in pred,
        "multi_step": "step" in pred or "diagnosis" in pred
    }