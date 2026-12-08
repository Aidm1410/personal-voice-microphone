import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from voice_isolation.effect_access import VERIFIER_NAME, create_code


def main():
    parser = argparse.ArgumentParser(description="Generate an effect activation code and a release verifier.")
    parser.add_argument("directory", type=Path, help="New private directory outside the project")
    args = parser.parse_args()
    directory = args.directory.resolve()
    project = Path(__file__).resolve().parents[1]
    if directory == project or directory.is_relative_to(project):
        parser.error("Choose a directory outside the project.")
    directory.mkdir(parents=True, exist_ok=False)
    code, verifier = create_code()
    (directory / "effects-code.txt").write_text(code, encoding="ascii")
    (directory / VERIFIER_NAME).write_text(verifier + "\n", encoding="ascii")


if __name__ == "__main__":
    main()
