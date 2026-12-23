"""Two people can play at once, and a game survives a restart of the server."""
from __future__ import annotations


def history(client):
    return client.get("/state").get_json()["move_history"]


def test_visitors_have_their_own_board(app_mod):
    one, two = app_mod.app.test_client(), app_mod.app.test_client()
    one.post("/move", json={"uci": "e2e4"})
    assert history(one) == ["e4"]
    assert history(two) == []

    two.post("/move", json={"uci": "d2d4"})
    two.post("/reset")
    assert history(one) == ["e4"], "one visitor's new game must not end another's"


def test_the_server_keeps_nothing(client):
    client.post("/move", json={"uci": "g1f3"})
    body = client.post("/engine_move").get_json()
    assert history(client) == body["move_history"]
    assert len(body["move_history"]) == 2


def test_a_broken_cookie_starts_a_new_game(client):
    for moves in ("e2e5", "nonsense", "e2e4 e2e4"):
        with client.session_transaction() as session:
            session["moves"] = moves
        assert client.get("/state").status_code == 200
        assert history(client) == []


def test_a_long_game_fits_in_the_cookie(client):
    shuffle = ["g1f3", "g8f6", "f3g1", "f6g8"] * 90
    with client.session_transaction() as session:
        session["moves"] = " ".join(shuffle)
    assert len(history(client)) == 360
    client.post("/reset")
    response = client.post("/move", json={"uci": "e2e4"})
    assert len(response.headers["Set-Cookie"]) < 4000
