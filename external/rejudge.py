"""Re-score the saved choices in unmodified native games, without a model."""

import argparse
from pathlib import Path

import yaml

from mt.format import canonical, digest, load, save

from .evaluate import Game, Interface


def verify_file(path, folder, cfg, manifest, limit=None):
    rec = load(path)
    if rec["input_sha"] != manifest["input_sha"] or [r["id"] for r in rec["episodes"]] != sorted(
        manifest["successes"]
    ):
        raise ValueError("benchmark changed")
    count = 0
    for row in rec["episodes"][:limit]:
        file = folder / (row["id"] + ".episode")
        if digest(file.read_bytes()) != manifest["successes"][row["id"]]:
            raise ValueError(file)
        game = Game(load(file), cfg)
        player = Interface(game.env.task_spec())
        for i, (probe, actions) in enumerate(zip(row["probes"], row["actions"], strict=True)):
            values = player.candidates(i)[probe]
            reply = game.execute("probe_batch", {"probes": [{"values": values}]})
            game.execute(
                "submit_action_batch", player.submit(reply["pending_action_batch"], actions)
            )
        observed = game.finish()
        if canonical(observed) != canonical(row["metrics"]):
            raise ValueError(f"{path} {file}: saved metrics disagree")
        count += 1
    return count


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("work/independent"))
    p.add_argument("--config", type=Path, default=Path("work/ada/configs/runtime/default.yaml"))
    p.add_argument("--limit", type=int)
    p.add_argument("--receipts", type=Path, default=Path("work/rejudged.json"))
    a = p.parse_args()
    cfg = yaml.safe_load(a.config.read_text())
    pin = load("evidence/external.json")
    verified = load(a.receipts) if a.receipts.exists() else {}
    for name in ("native", "native_reinvest"):
        for path in sorted(Path("evidence", name).glob("*.json")):
            signature = digest(path.read_bytes())
            if verified.get(str(path)) == {"sha256": signature, "count": len(pin["successes"])}:
                continue
            n = verify_file(path, a.data, cfg, pin, a.limit)
            verified[str(path)] = {"sha256": signature, "count": n}
            save(a.receipts, verified)
            print("native replay", path, n, flush=True)


if __name__ == "__main__":
    main()
