from monopoly_nlp.domain import GameState, Player


def make_state(mode="natural", player_count=2, seed=5, max_rounds=4):
    players = [
        Player(f"A{index + 1}", f"Agent {index + 1}", f"#{index:06x}")
        for index in range(player_count)
    ]
    return GameState(
        run_id=f"test-run-{seed}",
        seed=seed,
        communication_mode=mode,
        max_rounds=max_rounds,
        players=players,
    )
