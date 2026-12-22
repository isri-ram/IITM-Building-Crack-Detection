from pathlib import Path

import cv2
import numpy as np

from crack_detector.__main__ import main

SAMPLES = Path(__file__).resolve().parent.parent / "samples"


def test_image(tmp_path, capsys):
    output = tmp_path / "out" / "annotated.png"
    assert main([str(SAMPLES / "cracked_1.png"), "--output", str(output), "--device", "cpu"]) == 0
    assert "Cracked (1 of 1" in capsys.readouterr().out
    assert cv2.imread(str(output)).shape == (224, 224, 3)


def test_video_turns_from_intact_to_cracked(tmp_path, capsys):
    source, output = tmp_path / "clip.mp4", tmp_path / "annotated.mp4"
    writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"mp4v"), 10, (448, 224))
    for name in ("intact_2", "cracked_1"):
        frame = np.hstack([cv2.imread(str(SAMPLES / f"{name}.png"))] * 2)
        for _ in range(10):
            writer.write(frame)
    writer.release()

    assert main([str(source), "--output", str(output), "--device", "cpu"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert "Not cracked" in lines[0]
    assert "Cracked (2 of 2" in lines[1]
    assert "1 of 2 analysed frames" in lines[2]
    assert int(cv2.VideoCapture(str(output)).get(cv2.CAP_PROP_FRAME_COUNT)) == 20


def test_unreadable_input_is_reported(tmp_path, capsys):
    assert main([str(tmp_path / "missing.jpg")]) == 1
    broken = tmp_path / "broken.jpg"
    broken.write_text("not an image")
    assert main([str(broken), "--device", "cpu"]) == 1
    assert "Could not read an image" in capsys.readouterr().err
