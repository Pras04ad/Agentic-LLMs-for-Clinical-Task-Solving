from utils.model_loader import load_local_llm
from agents.planner_agent import PlannerAgent
from agents.retriever_agent import RetrieverAgent
from agents.reasoning_agent import ReasoningAgent
from agents.verifier_agent import VerifierAgent
from agents.memory_agent import MemoryAgent
from evaluation import evaluate

def main():
    model, tokenizer = load_local_llm()

    planner = PlannerAgent()
    retriever = RetrieverAgent()
    reasoning = ReasoningAgent(model, tokenizer)
    verifier = VerifierAgent(model, tokenizer)

    all_cases = retriever.data

    for patient_id, patient_info in all_cases.items():

        print("\n==============================")
        print(f"RUNNING CASE: {patient_id}")
        print("==============================")

        print("\n--- PATIENT DATA ---")
        print(patient_info)

        steps = planner.plan("Clinical diagnosis task")

        memory = MemoryAgent()
        context = ""

        #MULTI-STEP LOOP
        for step in steps:
            prompt = prompt = f"""Step: {step}

Patient:
Symptoms: {patient_info['symptoms']}
Vitals: {patient_info['vitals']}
Labs: {patient_info['labs']}
History: {patient_info['history']}

Answer format:
- Key finding:
- Diagnosis:
- Risk:
"""

            output = reasoning.generate_diagnosis(prompt)
            clean_output = output.split("Give a concise clinical answer")[-1].strip()
            if len(clean_output) < 5:
                clean_output = output.strip().split("\n")[-1]
            memory.add(step, clean_output)
            context = memory.get_context()

        diagnosis_text = context

        print("\n--- MULTI-AGENT OUTPUT ---")
        print(diagnosis_text)

        #VERIFIER
        verification = verifier.verify(diagnosis_text, patient_info)

        print("\n--- VERIFIER ---")
        if isinstance(verification, dict):
            for k, v in verification.items():
                print(f"{k}: {v}")
        else:
            print(verification)

        #BASELINE
        baseline_prompt = f"""Patient:
{patient_info}

Give the most likely diagnosis briefly.
"""

        baseline_output = reasoning.generate_diagnosis(baseline_prompt)

        print("\n--- SINGLE PROMPT OUTPUT ---")
        print(baseline_output)

        #EVALUATION
        print("\n--- EVALUATION ---")
        multi_result = evaluate(diagnosis_text, patient_info["expected"])
        baseline_result = evaluate(baseline_output, patient_info["expected"])

        print("Multi-Agent:", multi_result)
        print("Single Prompt:", baseline_result)


if __name__ == "__main__":
    main()