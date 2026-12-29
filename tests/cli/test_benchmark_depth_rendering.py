from pose_verification.cli.benchmark_depth_rendering import main


def test_benchmark_parser_requires_a_command() -> None:
    try:
        main([])
    except SystemExit as exc:
        assert exc.code != 0
    else:
        raise AssertionError("missing command should fail")
