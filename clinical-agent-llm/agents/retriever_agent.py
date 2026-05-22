import json

class RetrieverAgent:
    def __init__(self):
        with open("data/patient_cases.json") as f:
            self.data = json.load(f)

    def retrieve(self, patient_id):
        return self.data.get(patient_id, None)