"""nayan -- see every number inside a language model.

Open a model, run one prompt, and read what actually happened: the tokens it
received, the attention it paid, what each layer wanted to say next, the
probabilities it weighed, the token it chose, and the bytes it spent doing it.

Three lenses, honestly labelled:

* ``transformers`` -- real weights, every layer visible
* ``ollama``       -- local server, exact tokenizer + measured timings
* ``cloud``        -- any OpenAI-compatible endpoint, probabilities only
"""

__version__ = "1.2.4"
__all__ = ["__version__"]

# Keep the process small on laptops that run models: glibc otherwise reserves a
# 64 MB arena per thread, which torch turns into tens of threads.
import os as _os

_os.environ.setdefault("MALLOC_ARENA_MAX", "2")
_os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
