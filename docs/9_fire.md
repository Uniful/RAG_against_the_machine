# fire.Fire(CLI)

Fire examines our CLI class and makes its public methods accessible from the terminal.  
We do not need to register individual commands or define arguments using argparse.  
When Python sees "python -m src" it looks for "src/__main__.py  

src/__main__.py
```bash
"""Entry point for an application."""
import fire
from src.cli import CLI

def main() -> None:
    """Launch the command-line interface."""
    fire.Fire(CLI)

if __name__ == "__main__":
    main()
```

class CLI is in cli.py 
cli.py -> 	Definition of available terminal commands

```bash
class CLI:
    def hello(self, name: str) -> None:
        print(f"Hello, {name}!")
```
terminal:
```bash
uv run python -m src hello Jana
```
output:
```bash
Hello Jana!
```

Here all three terminal commands are valid:  
uv run python -m src search "What is LoRA?"  
uv run python -m src search "What is LoRA?" --k 10  
uv run python -m src search --query "What is LoRA?" --k=10  

### --help
uv run python -m src index --help
Fire uses our method names, signatures and docstrings to generate documentation. 
Docstrings are not just useful for developers reading the code; they also become part of our application's help interface.  

