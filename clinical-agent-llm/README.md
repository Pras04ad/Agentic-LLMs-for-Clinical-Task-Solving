# Agentic LLM for Clinical Task Solving

## Overview

This project implements a multi-agent Large Language Model (LLM) system for clinical reasoning. The goal is to improve diagnosis accuracy, reasoning quality, and safety by decomposing clinical tasks into multiple steps instead of using a single prompt.

The system is inspired by agent-based architectures such as LangChain and uses a modular pipeline of specialized agents.

---

## System Architecture

The system consists of five agents:

* **Planner Agent** – Generates reasoning steps
* **Retriever Agent** – Extracts patient data
* **Reasoning Agent** – Produces diagnosis using LLM
* **Memory Agent** – Stores intermediate context
* **Verifier Agent** – Validates output (hallucination, risks, correctness)

Pipeline:

Planner → Retriever → Reasoning → Memory → Verifier

---

## Model Used

* Mistral-7B-Instruct (Hugging Face)
* Loaded locally using the Transformers library
* GPU acceleration supported (optional)

Note: The model is **not included in this submission**. It will be automatically downloaded from Hugging Face.

---

## Installation

### 1. Create virtual environment

```bash
python -m venv venv
venv\Scripts\activate   # Windows
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

---

## Requirements

```text
torch
transformers
accelerate
```
---

## How to Run

Run the main pipeline:

```bash
python main.py
```

---

## Reproducing Results

The system runs on a predefined dataset of patient cases.

Each run performs:

1. Multi-agent reasoning pipeline
2. Single-prompt baseline
3. Verifier safety check
4. Evaluation comparison

Example outputs include:

* Structured diagnosis (multi-agent)
* Baseline diagnosis (single prompt)
* Verifier JSON output
* Evaluation metrics

---

## Dataset

We use a structured synthetic dataset inspired by MedAgentBench.

Each patient case includes:

* Symptoms
* Vital signs
* Lab results
* Medical history
* Expected diagnosis

Test cases include:

* Myocardial Infarction
* Pneumonia
* Stroke
* Asthma
* Anemia

---

## Evaluation

We compare:

* Multi-agent system
* Single-prompt baseline

Metrics:

* Diagnosis Accuracy
* Reasoning Quality
* Risk Awareness
* Hallucination Detection
* Multi-step Reasoning

---

## Example Output

**Multi-Agent Output:**

* Diagnosis: Asthma exacerbation
* Risk: High
* Management: Bronchodilator therapy

**Verifier Output:**

```json
{
  "hallucination": "No",
  "missing_risks": "No",
  "correctness": "Incorrect"
}
```

---

## Notes

* LLM model weights are NOT included in submission
* Model downloads automatically from Hugging Face
* GPU is recommended but not required

---

## Authors

* Sathraboina Abhilash
* Sikharam Prudhvi Prasad
* Kothakapu Sampath Reddy

---
