# main.py

"""Provide the command-line entry point for the RAG application."""


import fire
from src.cli import CLI


def main() -> None:
    """
    Entry point for the RAG application.
    Expose the public CLI methods through Python Fire,
    examines our CLI class
    and makes its public methods accessible from terminal.
    """
    fire.Fire(CLI)


if __name__ == "__main__":
    main()
