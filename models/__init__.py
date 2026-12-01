"""Import only the selected model's optional CUDA dependencies."""
from importlib import import_module

__all__ = ['ema', 'dnaconv', 'dnaddit', 'dimamba']


def __getattr__(name):
    if name in __all__:
        module = import_module(f'.{name}', __name__)
        globals()[name] = module
        return module
    raise AttributeError(name)
