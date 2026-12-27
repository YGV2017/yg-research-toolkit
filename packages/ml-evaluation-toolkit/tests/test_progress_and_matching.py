from ml_evaluation_toolkit.exact_matching import canonical, digest, summarize
from ml_evaluation_toolkit.experiment_progress import Stage4DatasetProgress, dataset_fingerprint


def test_canonical_identity():
    assert canonical({"b": 2, "a": 1}) == '{"a":1,"b":2}'
    assert digest({"b": 2, "a": 1}) == digest({"a": 1, "b": 2})


def test_progress_receipt(tmp_path):
    config = [{"run_id": "a"}]
    fingerprint = dataset_fingerprint(config, {"epochs": 10})
    progress = Stage4DatasetProgress(tmp_path / "progress.json")
    assert not progress.is_complete(1, fingerprint)
    summary = {"runs_requested": 1, "runs_failed": 0, "results": [{"status": "completed"}]}
    assert progress.record_completion(1, fingerprint, summary)
    assert Stage4DatasetProgress(tmp_path / "progress.json").is_complete(1, fingerprint)
    assert not progress.is_complete(1, dataset_fingerprint(config, {"epochs": 20}))
