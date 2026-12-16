def pytest_configure(config):
    config.addinivalue_line("markers", "gpu: CUDA GPU gerektirir; başka GPU koşusu varken -m 'not gpu' ile atlanır")
