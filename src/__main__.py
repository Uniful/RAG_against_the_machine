# main.py

import fire
from src.cli import CLI


def main() -> None:
    """
    Entry point for the RAG application.
    Fire examines our CLI class
    and makes its public methods accessible from terminal.
    """
    fire.Fire(CLI)


if __name__ == "__main__":
    main()
