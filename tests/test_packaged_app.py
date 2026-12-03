"""Startup and packaged resource checks; never depend on a sample inventory."""
import json
from importlib.resources import files

from nmr_app.model_config import load_model_config
from nmr_app.ui import create_app


def test_model_configuration_is_present_in_the_installed_package():
    model_files = [resource for resource in files("nmr_app").joinpath("models").iterdir()
                   if resource.name.endswith(".json")]
    assert model_files
    assert all(isinstance(json.loads(resource.read_text()), dict) for resource in model_files)
    assert load_model_config()


def test_empty_project_starts_without_laboratory_data(tmp_path):
    app = create_app(tmp_path)
    client = app.server.test_client()
    for route in ("/", "/_dash-layout", "/_dash-dependencies"):
        response = client.get(route)
        assert response.status_code == 200
        assert response.data
    assert client.get("/reports/not-a-report").status_code == 404
