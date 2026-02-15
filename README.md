# Gemini Model Fine-Tuning

> Supervised fine-tuning of Google Gemini models using the GenAI Python SDK -- from dataset preparation through training to inference with the tuned model.

## Overview

### What is this?

This workflow automates the process of fine-tuning a Google Gemini model so it performs better on your specific task. It handles every step: preparing your training data, configuring the tuning job, launching it on Google Cloud, monitoring progress, and running inference with the resulting customized model.

### Why use this?

Prompt engineering and few-shot examples can only go so far. When you need a model that consistently follows your domain's style, terminology, or classification rules, fine-tuning adapts the model's weights to your data. Without this workflow, you would need to manually orchestrate multiple SDK calls, handle job polling, and wire up inference -- this project packages that into a single configurable pipeline.

### When to use this?

Use this workflow when:

- Your task requires consistent domain-specific behavior that prompting alone cannot achieve
- You have a dataset of input-output examples (at least ~100 for meaningful results)
- You need a model specialized for classification, extraction, style transfer, or domain Q&A

**Example use cases:**

- Training a sentiment classifier tuned to your product review taxonomy
- Building a domain-specific Q&A model for internal documentation
- Creating a content generator that matches your organization's writing style
- Fine-tuning an extraction model for structured data from your document formats

---

## Quick Start

### Prerequisites

- Python 3.10+
- A Google Cloud project with the Vertex AI API enabled
- Training data in JSONL format uploaded to Google Cloud Storage
- Authentication configured (Application Default Credentials or service account)

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-googleapis-python-genai-model-fine-tuning.git
cd workflow-googleapis-python-genai-model-fine-tuning
pip install -r requirements.txt
```

### Basic Usage

1. Copy and edit the default config:

```bash
cp config/default.yaml config/my_experiment.yaml
# Edit config/my_experiment.yaml with your project, dataset, and parameters
```

2. Run the full workflow:

```bash
python scripts/tune.py --config config/my_experiment.yaml
```

---

## Project Structure

```
workflow-googleapis-python-genai-model-fine-tuning/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   └── default.yaml              # Default tuning configuration
├── src/
│   ├── __init__.py
│   ├── client/
│   │   ├── __init__.py
│   │   └── factory.py            # GenAI client initialization
│   ├── data/
│   │   ├── __init__.py
│   │   └── dataset.py            # Training dataset preparation
│   ├── tuning/
│   │   ├── __init__.py
│   │   ├── config.py             # Tuning hyperparameter configuration
│   │   ├── launcher.py           # Tuning job submission
│   │   └── monitor.py            # Job status polling
│   ├── inference/
│   │   ├── __init__.py
│   │   └── predictor.py          # Tuned model inference
│   └── utils/
│       ├── __init__.py
│       └── config_loader.py      # YAML config loader
├── scripts/
│   ├── tune.py                   # End-to-end fine-tuning entry point
│   ├── check_status.py           # Check status of an existing job
│   └── inference.py              # Run inference on a tuned model
├── tests/
│   ├── __init__.py
│   ├── test_dataset.py
│   ├── test_config.py
│   └── test_config_loader.py
└── examples/
    └── sample_training_data.jsonl # Example training data
```

**Why this structure?** Fine-tuning is a multi-stage ML workflow with distinct phases (data prep, training, monitoring, inference). Each phase maps to a module under `src/`, with `scripts/` providing CLI entry points. This separation keeps each concern testable and reusable independently.

---

## Configuration

All parameters are set in a YAML file under `config/`. See `config/default.yaml` for the full template.

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `client.vertexai` | Use Vertex AI endpoints (required for tuning) | `true` |
| `client.project` | GCP project ID | `null` (from env) |
| `client.location` | GCP region | `us-central1` |
| `base_model` | Model to fine-tune | `gemini-2.0-flash-001` |
| `dataset.gcs_uri` | GCS path to training JSONL | `null` |
| `tuning.epoch_count` | Training epochs | `3` |
| `tuning.learning_rate_multiplier` | Learning rate multiplier | `1.0` |
| `tuning.adapter_size` | LoRA adapter size | `null` |
| `tuning.tuned_model_display_name` | Name for the tuned model | `null` |
| `monitoring.poll_interval` | Seconds between status checks | `30` |

### Environment Variables

These environment variables are used as fallbacks when config values are `null`:

| Variable | Purpose |
|----------|---------|
| `GOOGLE_GENAI_USE_VERTEXAI` | Set to `true` for Vertex AI |
| `GOOGLE_CLOUD_PROJECT` | GCP project ID |
| `GOOGLE_CLOUD_LOCATION` | GCP region |
| `GOOGLE_API_KEY` | Gemini Developer API key |

---

## Detailed Usage

### Step-by-Step Guide

#### 1. Prepare Training Data

Create a JSONL file where each line is a training example. For supervised fine-tuning, use the Gemini tuning data schema:

```json
{"text_input": "Classify: Great product!", "output": "positive"}
{"text_input": "Classify: Terrible quality.", "output": "negative"}
```

Upload to GCS:

```bash
gsutil cp training_data.jsonl gs://your-bucket/training_data.jsonl
```

#### 2. Configure the Job

Edit your config file:

```yaml
client:
  vertexai: true
  project: my-gcp-project
  location: us-central1

base_model: gemini-2.0-flash-001

dataset:
  gcs_uri: gs://your-bucket/training_data.jsonl

tuning:
  tuned_model_display_name: sentiment-classifier-v1
  epoch_count: 5
  learning_rate_multiplier: 1.0
```

#### 3. Launch Fine-Tuning

```bash
python scripts/tune.py --config config/my_experiment.yaml
```

To only launch and monitor (skip inference test):

```bash
python scripts/tune.py --config config/my_experiment.yaml --skip-inference
```

#### 4. Check Job Status

If you need to check on a job later:

```bash
python scripts/check_status.py \
  --job-name "projects/my-project/locations/us-central1/tuningJobs/123"
```

Wait for completion:

```bash
python scripts/check_status.py \
  --job-name "projects/my-project/locations/us-central1/tuningJobs/123" \
  --wait --poll-interval 60
```

#### 5. Run Inference

Use the tuned model endpoint for inference:

```bash
python scripts/inference.py \
  --endpoint "projects/my-project/locations/us-central1/endpoints/456" \
  --prompt "Classify: This is wonderful!"
```

With streaming:

```bash
python scripts/inference.py \
  --endpoint "projects/my-project/locations/us-central1/endpoints/456" \
  --prompt "Classify: This is wonderful!" \
  --stream
```

### Advanced Options

All scripts support `--help` for full argument documentation:

```bash
python scripts/tune.py --help
python scripts/check_status.py --help
python scripts/inference.py --help
```

Verbose logging:

```bash
python scripts/tune.py --config config/my_experiment.yaml --verbose
```

---

## Development

### Running Tests

```bash
pip install -r requirements.txt
pytest tests/ -v
```

### Code Style

The codebase uses type hints throughout and follows standard Python conventions. All modules include docstrings.

---

## References

- [Google GenAI Python SDK](https://github.com/googleapis/python-genai)
- [Vertex AI Model Tuning Documentation](https://cloud.google.com/vertex-ai/generative-ai/docs/models/tune-models)
- [Gemini API Tuning Guide](https://ai.google.dev/gemini-api/docs/model-tuning)
- [Supported Models for Tuning](https://cloud.google.com/vertex-ai/generative-ai/docs/model-reference/tuning#supported_models)

---

## License

Apache 2.0
