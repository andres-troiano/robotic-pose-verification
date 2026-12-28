from pose_verification.cli.benchmark_spatial_pair import _parser, main


def test_spatial_pair_parser_binds_device_and_fresh_output(tmp_path):
    parser = _parser()
    timed = parser.parse_args(
        [
            "time-pair",
            "--cohort-dir",
            str(tmp_path / "cohort"),
            "--cache-dir",
            str(tmp_path / "cache"),
            "--camera-policy",
            "gram",
            "--device",
            "cpu",
            "--output-dir",
            str(tmp_path / "cpu-a"),
        ]
    )
    assert timed.device == "cpu"
    assert timed.output_dir == tmp_path / "cpu-a"
    spec = parser.parse_args(
        [
            "write-spec",
            "--output",
            str(tmp_path / "spec.json"),
            "--source-root",
            str(tmp_path),
            "--locked-config",
            str(tmp_path / "locked_config.json"),
            "--cache-dir",
            str(tmp_path / "cache"),
            "--reference-dir",
            str(tmp_path / "reference"),
        ]
    )
    assert spec.output == tmp_path / "spec.json"


def test_check_mps_refuses_to_overwrite(tmp_path, capsys):
    output = tmp_path / "mps.json"
    output.write_text("{}\n", encoding="utf-8")
    assert main(["check-mps", "--output", str(output)]) == 1
    assert "overwrite" in capsys.readouterr().err
