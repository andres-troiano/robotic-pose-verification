def test_installed_package_imports() -> None:
    import pose_verification

    assert pose_verification.__name__ == "pose_verification"
