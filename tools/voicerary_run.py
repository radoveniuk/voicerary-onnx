"""Run the current processing-api Voicerary (standalone_app_handler.py, the
code the VAT plugin is built from) straight from its source tree.

    <voicerary>/.venv/Scripts/python.exe tools/voicerary_run.py --voicerary <voicerary> --input_json job.json --model_folder <models>

Same arguments and outputs as voicerary_offline_processing.exe.
"""
import os
import runpy
import sys
import warnings

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from voicerary_stages import allow_new_annotations  # noqa: E402


def main():
    i = sys.argv.index("--voicerary")
    root = os.path.abspath(sys.argv[i + 1])
    del sys.argv[i:i + 2]
    for k in ("--input_json", "--model_folder"):
        j = sys.argv.index(k)
        sys.argv[j + 1] = os.path.abspath(sys.argv[j + 1])
    os.environ.setdefault("RMVPE_ROOT", os.path.join(root, "assets", "rmvpe"))
    os.environ.setdefault("HUBERT_ROOT", os.path.join(root, "assets", "hubert"))
    os.environ.setdefault("APP_ENV", "production")
    sys.path.insert(0, root)
    os.chdir(root)
    allow_new_annotations(root)
    runpy.run_path(os.path.join(root, "standalone_app_handler.py"), run_name="__main__")


if __name__ == "__main__":
    main()
