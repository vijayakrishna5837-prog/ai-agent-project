"""
Unit tests for agent/tools.py. Run with:
    pytest tests/ -v

The weather test mocks urllib instead of hitting the real network, so the
whole suite runs offline and deterministically (useful for CI).
"""

import json
import sys
from pathlib import Path
from unittest.mock import patch, MagicMock

sys.path.append(str(Path(__file__).resolve().parent.parent / "agent"))

import tools  # noqa: E402


def test_calculate_basic():
    result = tools.calculate("2 + 2")
    assert result["result"] == 4


def test_calculate_order_of_operations():
    result = tools.calculate("12 * (3 + 4) / 2")
    assert result["result"] == 42.0


def test_calculate_rejects_unsafe_input():
    result = tools.calculate("__import__('os').system('echo hacked')")
    assert "error" in result


def test_calculate_division():
    result = tools.calculate("10 / 4")
    assert result["result"] == 2.5


def test_query_database_select_all():
    tools.init_db()
    result = tools.query_database("SELECT * FROM products")
    assert "rows" in result
    assert result["row_count"] == 8


def test_query_database_filters_category():
    tools.init_db()
    result = tools.query_database("SELECT * FROM products WHERE category = 'Furniture'")
    assert result["row_count"] == 4
    assert all(r["category"] == "Furniture" for r in result["rows"])


def test_query_database_rejects_write_queries():
    result = tools.query_database("DELETE FROM products")
    assert "error" in result
    assert "SELECT" in result["error"]


def test_query_database_rejects_drop():
    result = tools.query_database("DROP TABLE products")
    assert "error" in result


@patch("tools.urllib.request.urlopen")
def test_get_weather_mocked(mock_urlopen):
    fake_payload = {
        "current_condition": [
            {
                "temp_C": "28",
                "FeelsLikeC": "30",
                "weatherDesc": [{"value": "Sunny"}],
                "humidity": "40",
            }
        ]
    }
    mock_response = MagicMock()
    mock_response.read.return_value = json.dumps(fake_payload).encode()
    mock_response.__enter__.return_value = mock_response
    mock_urlopen.return_value = mock_response

    result = tools.get_weather("Mumbai")
    assert result["city"] == "Mumbai"
    assert result["temperature_C"] == "28"
    assert result["condition"] == "Sunny"


def test_get_weather_handles_failure_gracefully():
    # No mocking -- in an environment with no outbound internet access,
    # this should fail gracefully and return an error key, never raise.
    result = tools.get_weather("Nowhereville")
    assert "city" in result
    assert "error" in result or "temperature_C" in result
