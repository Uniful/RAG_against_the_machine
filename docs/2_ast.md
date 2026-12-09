# AST = Abstract Syntax Tree
--------------------------

built-in Python tool for analysing the structure of Python code  
import ast

Reading somebody else's Python file we can immediately recognise
functions, classes, variables, loops and conditions.
But when your program reads that file using f.read(), 
it sees only a string.

AST allows your program to recognise those structures too.
It allows Python to analyse the structure 
of Python source code without executing it.  
ast.parse()  
ast.walk()  
ast.FunctionDef  
ast.ClassDef  
lineno  
end_lineno  

experiment_ast.py  
-----------------
ast.parse(text)  
ast.dump(tree, indent=4)  

```bash
import ast

text = "x = 5"

tree = ast.parse(text)

print(ast.dump(tree, indent=4))
```
--
run it:
python3 experiment_ast.py
--
output:

```bash
Module(
    body=[
        Assign(
            targets=[
                Name(id='x', ctx=Store())],
            value=Constant(value=5))],
    type_ignores=[]) 
```
--
what python has discovered:
```bash
Module                      # the entire python module
  │
  └── Assign                # an assignment
       ├── Name: x          # an identifier (e.g. variable name)
       └── Constant: 5      # a constant value
```
each element of the tree is called a node.


player.py
---------
```bash
speed = 5

def move_left():
    print("Moving left")

def move_right():
    print("Moving right")

class Player:
    def __init__(self):
        self.score = 0

    def eat_pellet(self):
        self.score += 10
```
--
```bash
player.py
│
├── Variable: speed
│
├── Function: move_left
│
├── Function: move_right
│
└── Class: Player
    │
    ├── Method: __init__
    └── Method: eat_pellet
```
experiment_ast.py
-----------------
```bash
import ast

with open("player.py", "r") as f:   # reading player.py
    text = f.read()                 # get is as a string

tree = ast.parse(text)              # ast parsed that string/code

for node in tree.body:              # see types of nodes
    print(type(node).__name__)
```
--
output:
```bash
Assign
FunctionDef
FunctionDef
ClassDef
```
def or class: Python has identified them
iterate through it like any other Python list.



### Finding function and class names
--------------------------------------------
node.name, ast.FunctionDef, ast.ClassDef

```bash
import ast

with open("player.py", "r") as f:
    text = f.read()

tree = ast.parse(text)

for node in tree.body:
    if isinstance(node, ast.FunctionDef):
        print("Function:", node.name)

    elif isinstance(node, ast.ClassDef):
        print("Class:", node.name)
```
--
```bash
output:
Function: move_left
Function: move_right
Class: Player
```
AST nodes are simply Python objects with attributes
For example, a FunctionDef object has these useful attributes:
| Attribute | Meaning |
|---|---|
| `node.name` | Function name |
| `node.lineno` | Starting line number |
| `node.end_lineno` | Ending line number |
| `node.body` | Statements inside the function |
| `node.args` | Function arguments |

### Finding where functions begin and end
node.lineno, node.end_lineno

```bash
for node in tree.body:
    if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
        print(
            node.name,
            node.lineno,
            node.end_lineno
        )
```
--
output:
```bash
move_left 3 4
move_right 6 7
Player 9 14
```
Python tells us exactly where each function or class is located.

### Extracting the actual source code
ast.get_source_segment()
```bash
import ast

with open("player.py", "r") as f:
    text = f.read()

tree = ast.parse(text)

for node in tree.body:
    if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
        chunk = ast.get_source_segment(text, node)

        print("CHUNK:", node.name)
        print(chunk)
        print("-" * 30)
```
--
output:
```bash
CHUNK: move_left
def move_left():
    print("Moving left")
------------------------------
CHUNK: move_right
def move_right():
    print("Moving right")
------------------------------
CHUNK: Player
class Player:
    def __init__(self):
        self.score = 0

    def eat_pellet(self):
        self.score += 10
------------------------------
```
We have just implemented a basic structure-based Python chunker!

### What about functions inside classes?
ast.walk()  # traverses entire tree, including nested structures:
instead of:
```bash
for node in tree.body:
```
use:
```bash
for node in ast.walk(tree):
```
--

see the next thing:
```bash
for node in ast.walk(tree):
    if isinstance(node, ast.FunctionDef):
        print(node.name)
```
--
output:
```basg
move_left
move_right
__init__
eat_pellet
```

| `tree.body` | `ast.walk(tree)` |
|---|---|
| Top-level statements | All nodes in the tree |
| Finds top-level functions | Also finds methods inside classes |
| Simpler structure | More detailed analysis |

#### How does this connect to our RAG project?
Imagine that somebody asks:
How does Pac-Man increase its score?
Our search engine will compare the question against our chunks. Ideally, it will retrieve:
```bash
def eat_pellet(self):
    self.score += 10
```
We will then give this small piece of code to Qwen, which can generate an answer based on it.

That is why preserving meaningful code structures matters.

| Python operation | Purpose |
|---|---|
| `ast.parse(text)` | Analyse Python code |
| `tree.body` | Access top-level statements |
| `ast.walk(tree)` | Visit all nodes |
| `isinstance(node, ast.FunctionDef)` | Recognise a function |
| `ast.get_source_segment(text, node)` | Extract its original code |

