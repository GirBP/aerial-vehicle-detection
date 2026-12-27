"""The public viewer must compare the same scenes at the frozen operating points."""
import json

import cv2
import pytest

from avd.common import EVAL_CLIPS, FRAMES, RESULTS, ROOT, load_json, sha256

PROTOCOL = load_json(RESULTS / "protocol.json")
SITE = ROOT / "site"


def test_site_overlays_share_a_reference():
    script = (SITE / "evidence.js").read_text(encoding="utf-8")
    data = json.loads(script.removeprefix("const evidence = ").removesuffix(";\n"))
    assert data["models"] == PROTOCOL["candidates"]
    assert set(data["frames"]) == set(EVAL_CLIPS)
    for clip, stills in data["frames"].items():
        names = load_json(RESULTS / "final/demo" / f"{clip}_stills.json")["frames"]
        assert [f["path"] for f in stills] == [f"{clip}_{name}" for name in names]
        for still in stills:
            assert still["models"].keys() == data["models"].keys()
            for layer in still["models"].values():
                assert len(layer["hit"]) + layer["missed"] == len(still["gt"])


@pytest.mark.parametrize("clip", EVAL_CLIPS)
def test_site_demos_are_distinct_and_synchronized(clip):
    fps = load_json(FRAMES / clip / "meta.json")["native_fps"]
    files = set()
    sizes = set()
    for model in PROTOCOL["candidates"]:
        path = RESULTS / "final/demo" / f"{clip}.mp4" if model == PROTOCOL["primary"] else SITE / "demo" / f"{model}_{clip}.mp4"
        files.add(sha256(path))
        video = cv2.VideoCapture(str(path))
        try:
            assert video.isOpened(), path
            assert video.get(cv2.CAP_PROP_FPS) == pytest.approx(fps, abs=0.001)
            assert video.get(cv2.CAP_PROP_FRAME_COUNT) == round(12 * fps)
            ok, frame = video.read()
            assert ok, path
            sizes.add(frame.shape)
        finally:
            video.release()
    assert len(files) == len(PROTOCOL["candidates"])
    assert len(sizes) == 1
