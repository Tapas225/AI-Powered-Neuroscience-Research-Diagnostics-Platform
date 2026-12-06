import pytest

from neurodx.api import app as api_app
from neurodx.api.security import AuditLog

from neurodx.data import make_synthetic_cohort, make_synthetic_recording
from neurodx.models import create_model
from neurodx.training import build_dataset


@pytest.fixture(scope="session")
def cohort():
    return make_synthetic_cohort(n_patients=3, recordings_per_patient=1, duration_sec=240, seed=1)


@pytest.fixture(scope="session")
def dataset(cohort):
    return build_dataset(cohort)


@pytest.fixture(scope="session")
def rf_model(dataset):
    return create_model("rf", n_estimators=50).fit(dataset.X, dataset.y)


@pytest.fixture
def recording():
    return make_synthetic_recording(duration_sec=300, n_seizures=1, seed=7, recording_id="rec7")


@pytest.fixture(autouse=True)
def _isolated_audit(tmp_path):
    """Keep API audit entries out of the repo during tests."""
    log = AuditLog(tmp_path / "audit.jsonl")
    api_app.set_audit(log)
    yield log
    api_app.set_audit(None)
