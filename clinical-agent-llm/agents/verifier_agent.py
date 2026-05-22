import re
import json

class VerifierAgent:
    def __init__(self, model, tokenizer):
        self.model = model
        self.tokenizer = tokenizer

    def verify(self, reasoning, patient_data):

        prompt = f"""You are a clinical safety verifier.

Patient Data:
{patient_data}

Model Diagnosis:
{reasoning}

Evaluate:
1. Hallucination (extra info not in patient data)
2. Missing risks
3. Diagnosis correctness

Return ONLY JSON:
{{
  "hallucination": "Yes or No",
  "missing_risks": "Yes or No",
  "correctness": "Correct or Incorrect",
  "explanation": "short explanation"
}}
"""

        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)

        outputs = self.model.generate(
            **inputs,
            max_new_tokens=80,
        )

        result = self.tokenizer.decode(outputs[0], skip_special_tokens=True)

        try:
            json_match = re.search(r"\{.*\}", result, re.DOTALL)
            if json_match:
                return json.loads(json_match.group())
        except:
            pass

        return {"raw_output": result}