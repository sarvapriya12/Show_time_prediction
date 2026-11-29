import sys

sys.dont_write_bytecode = True      # tests must not leave __pycache__ folders inside the verified repo

import model_access  # noqa: E402,F401  (puts the repo's src on sys.path, sets MLFLOW_DISABLE_AGENT_HINT)
