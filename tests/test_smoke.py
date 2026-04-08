def test_package_importable():
    import benchmark

    assert benchmark.__all__ == []
