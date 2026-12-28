from pose_verification.cli.benchmark_cache_training import _parser, main


def test_cache_training_parser_binds_reader_and_concurrency(tmp_path):
    parser = _parser()
    access = parser.parse_args(
        [
            "time-access",
            "--cohort-dir",
            str(tmp_path / "cohort"),
            "--cache-dir",
            str(tmp_path / "cache"),
            "--camera-policy",
            "gram",
            "--reader",
            "bounded",
            "--output",
            str(tmp_path / "access.json"),
        ]
    )
    jobs = parser.parse_args(
        [
            "run-jobs",
            "--cohort-dir",
            str(tmp_path / "cohort"),
            "--cache-dir",
            str(tmp_path / "cache"),
            "--camera-policy",
            "gram",
            "--receipt",
            str(tmp_path / "receipt.json"),
            "--output-dir",
            str(tmp_path / "jobs"),
            "--concurrency",
            "2",
        ]
    )
    assert access.reader == "bounded"
    assert jobs.concurrency == 2


def test_verify_cache_refuses_to_overwrite(tmp_path, capsys):
    output = tmp_path / "receipt.json"
    output.write_text("{}\n", encoding="utf-8")
    assert (
        main(
            [
                "verify-cache",
                "--cohort-dir",
                str(tmp_path / "cohort"),
                "--cache-dir",
                str(tmp_path / "cache"),
                "--camera-policy",
                "gram",
                "--output",
                str(output),
            ]
        )
        == 1
    )
    assert "overwrite" in capsys.readouterr().err
