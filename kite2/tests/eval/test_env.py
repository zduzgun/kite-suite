def test_eval_versions():
    import platform

    import gemmi
    import numpy
    import pandas
    import posebusters
    import rdkit
    import scipy
    import yaml

    assert platform.python_version() == "3.13.15"
    assert (numpy.__version__, scipy.__version__, rdkit.__version__) == ("2.3.5", "1.17.0", "2025.09.4")
    assert (gemmi.__version__, yaml.__version__) == ("0.7.5", "6.0.3")
    assert (posebusters.__version__, pandas.__version__) == ("0.6.5", "2.2.3")
