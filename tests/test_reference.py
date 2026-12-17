from donor import reference, search
from donor.source import trial
from mt.format import load, rng
from mt.procedure import RAW


class Distinguishable:
    # Only the test uses mock logits. The scientific runs call search.Engine.
    header = search.HEADER

    def __call__(self, prompt, uniforms):
        self.prompts.append(prompt)
        return {
            "prompt": prompt,
            "logits": [[1] * 6] * 4,
            "output": "2134",
            "input": 200,
            "padded": 448,
            "draws": uniforms,
            "elapsed": 1.0,
        }

    def __init__(self):
        self.prompts = []


def test_reference_feedback_is_independent_of_proposal(tmp_path):
    assert reference.fixed("5622", 3, "search", 1) == trial(RAW, 3, "search", 1)
    assert reference.fixed("1111", 3, "search", 1) == reference.fixed("6543", 3, "search", 1)
    playback = Distinguishable()
    reference.run(playback, tmp_path / "discovery", 0)
    assert search.trial is trial
    x = load(tmp_path / "discovery" / "00-transfer.json")
    assert x["calls"][0]["prompt"] == search.prompt(0, "transfer", 0, [], None)
    assert x["trials"] == [trial(RAW, 0, "search", i) for i in range(5)]
    assert x["program"] == search.decode("2134", search.keybook(0))
    assert all(
        c["draws"] == rng("donor draws", 0, j).random(4).tolist() for j, c in enumerate(x["calls"])
    )
    assert "2134 : " in playback.prompts[-1]
