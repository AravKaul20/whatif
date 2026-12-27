import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
from film import film  # noqa: E402

from whatif.planner import journey, keeps_walking, knows_everything  # noqa: E402
from whatif.street import make_street  # noqa: E402


def test_filming_changes_nothing():
    for who in (keeps_walking, knows_everything()):
        plain = journey(make_street(5, 4, 3), who, 5)
        reel, watched, thoughts = film(5, 4, 3, who)
        for a, b in zip(plain, watched):
            np.testing.assert_array_equal(a, b)
        assert len(reel) >= round(plain[1].max() / 0.1)


def test_each_thought_belongs_to_its_own_street():
    reel, (_, took, _), thoughts = film(5, 4, 3, keeps_walking)
    for frame, which, imagined in thoughts:
        now = reel[frame][0][which] if frame < len(reel) else None
        if now is not None:  # half a second ahead nobody can be further than a quick walk away
            assert np.linalg.norm(imagined[:, 0, 0] - now, axis=-1).max() < 1.5
    assert len(thoughts[0][1]) == 4 and len(thoughts[-1][1]) < 4
