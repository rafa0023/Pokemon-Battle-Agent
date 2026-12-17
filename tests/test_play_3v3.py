from agent.play_3v3 import PLAYERS, main, make_player, play_battle
from agent.team_train import make_net
from environment.team_env import TeamBattleEnv


def test_play_battle_prints_every_turn_and_returns_result():
    lines = []
    env = TeamBattleEnv(split="test", seed=0)
    result = play_battle(env, make_player("smart", ""), out=lines.append)
    assert result in ("won", "lost", "draw")
    assert lines[0].startswith("Battle: ") and lines[1].startswith("turn 0")
    assert lines[-1] == f"Result: {result} after {env.turn} turns"
    assert sum(line.startswith("  you ") for line in lines) >= env.turn


def test_every_player_runs_including_a_saved_network(tmp_path, capsys):
    model = tmp_path / "net.npz"
    make_net("scorer").save(model)
    for player in PLAYERS:
        assert main(["--player", player, "--model", str(model), "--seed", "1"]) == 0
        assert "Result: " in capsys.readouterr().out


def test_same_seed_same_battle(capsys):
    main(["--player", "strongest", "--seed", "4"])
    first = capsys.readouterr().out
    main(["--player", "strongest", "--seed", "4"])
    assert capsys.readouterr().out == first


def test_missing_model_gives_a_clear_message(tmp_path, capsys):
    assert main(["--model", str(tmp_path / "nope.npz")]) == 1
    assert "agent.team_train" in capsys.readouterr().err
