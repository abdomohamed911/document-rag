from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_home_page_has_the_question_box():
    response = client.get("/")
    assert response.status_code == 200
    assert 'name="q"' in response.text


def test_search_page_shows_answer_and_scores():
    response = client.get("/search", params={"q": "Which snake kills Julia Stoner?", "k": 3})
    assert response.status_code == 200
    assert "Answer copied from the passage" in response.text
    assert response.text.count('class="card passage"') == 3


def test_health_reports_the_index():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["passages"] >= 500
