"""Feature extractor registry — lazy-import model analyzers by name."""

import importlib

MODELS = {
    'vggish': 'audiodb.features.vggish',
    'mel': 'audiodb.features.mel',
}

# Models that require GPU and should be serialized through the GPU semaphore
GPU_MODELS = {'vggish'}


def get_analyzer(model_name: str):
    """Lazy-import and return the analyze_file function for a model.

    Returns a callable: analyze_file(audio_path, **kwargs) -> dict
    """
    if model_name not in MODELS:
        raise ValueError(
            f"Unknown model '{model_name}'. Available: {list(MODELS.keys())}"
        )
    module = importlib.import_module(MODELS[model_name])
    return module.analyze_file


def get_array_analyzer(model_name: str):
    """Lazy-import and return analyze_from_array for a model.

    Returns a callable: analyze_from_array(y, sr, **kwargs) -> dict
    """
    if model_name not in MODELS:
        raise ValueError(
            f"Unknown model '{model_name}'. Available: {list(MODELS.keys())}"
        )
    module = importlib.import_module(MODELS[model_name])
    return module.analyze_from_array
