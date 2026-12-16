

def test_ledger_arguments_shorten_paths_after_a_key():
    from perceptnet.evaluation.protocol import _short_arg

    assert _short_arg("--seqs") == "--seqs"
    assert _short_arg("/data/runs/F1/fusion_head.pth") == "F1/fusion_head.pth"
    assert _short_arg("Pedestrian=/data/runs/whatif/camera_off") == "Pedestrian=whatif/camera_off"
    assert _short_arg("a=b") == "a=b"
