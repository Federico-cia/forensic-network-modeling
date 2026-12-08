"""Compile the editable paper with Tectonic."""
from argparse import ArgumentParser
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--tectonic", default="tectonic")
    parser.add_argument("--cached", action="store_true", help="Use the local typesetting bundle")
    parser.add_argument("--logs", type=Path, help="Copy compilation log and AUX data for validation")
    args = parser.parse_args()
    paper = Path(__file__).resolve().parent / "paper"
    with TemporaryDirectory() as output:
        options = ["--only-cached"] if args.cached else []
        if args.logs:
            options.extend(["--keep-logs", "--keep-intermediates"])
        subprocess.run([args.tectonic, "-X", "compile", *options, "--outdir", output, "main.tex"],
                       cwd=paper, check=True)
        shutil.copyfile(Path(output) / "main.pdf", paper / "paper.pdf")
        if args.logs:
            args.logs.mkdir(parents=True, exist_ok=True)
            for name in ("main.log", "main.aux", "main.blg"):
                artifact = Path(output) / name
                if artifact.exists():
                    shutil.copyfile(artifact, args.logs / name)
    print(paper / "paper.pdf")


if __name__ == "__main__":
    main()

