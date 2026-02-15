"""Tests for dataset preparation."""

import json
import tempfile
from pathlib import Path

import pytest

from src.data.dataset import TuningDatasetBuilder


@pytest.fixture
def builder():
    return TuningDatasetBuilder()


class TestFromGcs:
    def test_valid_gcs_uri(self, builder):
        dataset, validation = builder.from_gcs("gs://my-bucket/train.jsonl")
        assert dataset.gcs_uri == "gs://my-bucket/train.jsonl"
        assert validation is None

    def test_with_validation(self, builder):
        dataset, validation = builder.from_gcs(
            "gs://my-bucket/train.jsonl",
            validation_gcs_uri="gs://my-bucket/val.jsonl",
        )
        assert dataset.gcs_uri == "gs://my-bucket/train.jsonl"
        assert validation is not None
        assert validation.gcs_uri == "gs://my-bucket/val.jsonl"

    def test_invalid_gcs_uri(self, builder):
        with pytest.raises(ValueError, match="Invalid GCS URI"):
            builder.from_gcs("s3://wrong-scheme/data.jsonl")

    def test_invalid_validation_uri(self, builder):
        with pytest.raises(ValueError, match="Invalid validation GCS URI"):
            builder.from_gcs(
                "gs://my-bucket/train.jsonl",
                validation_gcs_uri="/local/path/val.jsonl",
            )


class TestFromExamples:
    def test_valid_examples(self, builder):
        examples = [
            {"text_input": "Hello", "output": "Bonjour"},
            {"text_input": "Goodbye", "output": "Au revoir"},
        ]
        dataset, validation = builder.from_examples(examples)
        assert dataset.examples is not None
        assert len(dataset.examples) == 2
        assert validation is None

    def test_empty_examples(self, builder):
        with pytest.raises(ValueError, match="must not be empty"):
            builder.from_examples([])

    def test_missing_output_key(self, builder):
        with pytest.raises(ValueError, match="missing required 'output' key"):
            builder.from_examples([{"text_input": "Hello"}])


class TestFromJsonlFile:
    def test_valid_file(self, builder):
        data = [
            {"text_input": "Hello", "output": "Bonjour"},
            {"text_input": "World", "output": "Monde"},
        ]
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".jsonl", delete=False
        ) as f:
            for item in data:
                f.write(json.dumps(item) + "\n")
            f.flush()
            examples = builder.from_jsonl_file(f.name)

        assert len(examples) == 2
        assert examples[0]["text_input"] == "Hello"

    def test_file_not_found(self, builder):
        with pytest.raises(FileNotFoundError):
            builder.from_jsonl_file("/nonexistent/path.jsonl")

    def test_invalid_json(self, builder):
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".jsonl", delete=False
        ) as f:
            f.write("not valid json\n")
            f.flush()
            with pytest.raises(ValueError, match="Invalid JSON"):
                builder.from_jsonl_file(f.name)

    def test_empty_file(self, builder):
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".jsonl", delete=False
        ) as f:
            f.write("\n\n")
            f.flush()
            with pytest.raises(ValueError, match="No examples found"):
                builder.from_jsonl_file(f.name)


class TestFromVertexDataset:
    def test_valid_resource(self, builder):
        resource = "projects/my-project/locations/us-central1/datasets/123"
        dataset, validation = builder.from_vertex_dataset(resource)
        assert dataset.vertex_dataset_resource == resource
        assert validation is None
