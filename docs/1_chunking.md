# CHUNKING:
---------

| Feature | First version | Possible improvement |
|---|---|---|
| Python functions | AST boundaries | Already implemented |
| Python classes | Whole class, then size splitting | Split large classes by methods |
| Decorators | Preserved | Already implemented |
| Markdown headings | ATX headings (`#`) | Support additional heading styles |
| Markdown code fences | Basic detection | Full Markdown parsing |
| Overlap | Up to 10% | Experiment with different values |
| Oversized sections | Character-based splitting | Prefer line or paragraph boundaries |
| Unreadable files | Silently skipped | Logging and ingestion statistics |




- fixed size:

Original: ABCDEFGHIJKLMNOPQRST  
Chunk size: 5  
ABCDE  
FGHIJ  
KLMNO  
PQRST  


- overlapping:  

Original: ABCDEFGHIJKLMNOPQRST  
Chunk size: 5  
Overlap:    2  
Step:       3  
ABCDE  
   DEFGH  
      GHIJK  
         JKLMN  
            MNOPQ  
               PQRST  


- Structure-based chunking:  

meaningful chunks, difficult to implement  
need to preserve the original character positions  
and ensure that no retrieved chunk exceeds 2,000 characters.  
    
    For Python:  
    separate chunks for the imports and each  function  
    tool is Structure-based: ast = Abstract Syntax Tree 
    
    import math  
    def calculate_area(radius):    
        return math.pi * radius ** 2
    def calculate_perimeter(radius):    
        return 2 * math.pi * radius

    For Markdown:  
    create a separate chunk for each section.  
    tool is Heading-based: re  
    # Installation  
    Installation instructions...  
    # Configuration  
    Configuration instructions...  
    # Troubleshooting  
    Common problems...  

    For Oversized chunks  
    Overlapping chunking	String slicing  


Converting line numbers into character positions.  
Dividing Markdown files according to their headings.  

### Character positions

pydantic model required by rag subject:
```bash
class MinimalSource(BaseModel):
    file_path: str
    first_character_index: int
    last_character_index: int
```
Our moulinette does not compare the text of our chunks directly. It compares their locations in the original files.

Therefore, for every chunk we create, we must remember exactly where it begins and ends.

### Line numbers vs. character positions
The moulinette wants character positions, not line numbers.
```bash
x = 5

def hello():
    print("Hello")

def goodbye():
    print("Goodbye")
```
AST:
| Function | Starting line | Ending line |
|---|---:|---:|
| `hello` | 3 | 4 |
| `goodbye` | 6 | 7 |


splitlines()
------------
```bash
text = "Hello\nWorld\nPython"
lines = text.splitlines(keepends=True)  # to remember newline characters
print(lines)
```
--
output
```bash
['Hello', 'World', 'Python']        # without keepends=True - newline characters lost
['Hello\n', 'World\n', 'Python']    # with keepends=True
```
### Calculate the starting position of each line

```bash
text = "Hello\nWorld\nPython"
lines = text.splitlines(keepends=True)
position = 0
for line in lines:
    print(position, repr(line))
    position += len(line)
```
--
output
```bash
0 'Hello\n'
6 'World\n'
12 'Python'
```
visually:

Character position:
```bash
0     6     12
↓     ↓     ↓
Hello\nWorld\nPython
```
### Store the ends of lines positions in a list
```bash
text = "Hello\nWorld\nPython"
lines = text.splitlines(keepends=True)
offsets = [0]
for line in lines:
    offsets.append(offsets[-1] + len(line)) # last number + lenght of line
print(offsets)
print(text[offsets[1]:offsets[2]])  # extract second line "World\n"

```
--
output
```bash
[0, 6, 12, 18]  # positions of the end of lines from the beginning
World
```
| Line | Start offset | End offset |
|---|---:|---:|
| Hello | 0 | 6 |
| World | 6 | 12 |
| Python | 12 | 18 |

### Combining offsets with AST
player.py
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
experiment_offsets.py
```bash
import ast

with open("player.py", "r", encoding="utf-8") as f:
    text = f.read()

lines = text.splitlines(keepends=True)

offsets = [0]

for line in lines:
    offsets.append(offsets[-1] + len(line))

tree = ast.parse(text)

for node in tree.body:
    if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
        start = offsets[node.lineno - 1]    # use line number to get
        end = offsets[node.end_lineno]      # character possition of its start/end

        chunk = text[start:end]             # fetch that part from the string text

        print("Name:", node.name)
        print("Start:", start)
        print("End:", end)
        print("Length:", end - start)
        print(chunk)
        print("-" * 30)
```
Why node.lineno - 1?  
Because AST counts lines starting from 1, while Python lists start from 0.  
Why offsets[node.end_lineno]?  
Because we want the position immediately after the last complete line of the function.  

### how to represent a Chuck class (model)
```bash
from pydantic import BaseModel


class Chunk(BaseModel):
    file_path: str
    first_character_index: int
    last_character_index: int
    text: str
```

Inside our previous loop, we could create a chunk object:
```bash
chunk = Chunk(
    file_path="player.py",
    first_character_index=start,
    last_character_index=end,
    text=text[start:end]
)
```
and store all these objects in a list.
This is already approaching the actual architecture of our RAG project.


## Markdown chunking
-------------------------------------------------
easier than Python because we do not need AST

### recognising headings
game.md         # goal: 4 chunds, one for each section
```bash
# Pac-Man

Pac-Man is an arcade game.

## Controls

Use arrow keys to move.

## Scoring

Each pellet gives 10 points.

## Ghosts

Ghosts chase the player.
```
python recognises headings:
```bash
line = "## Controls"

if line.startswith("#"):
    print("This is a heading")
```

### Finding character position of every heading
```bash
with open("game.md", "r", encoding="utf-8") as f:
    text = f.read()

lines = text.splitlines(keepends=True)

position = 0

for line in lines:
    if line.startswith("#"):
        print(position, line.strip())

    position += len(line)
```

### Creating chunks between headings: Markdown chunker!
```bash
with open("game.md", "r", encoding="utf-8") as f:
    text = f.read()

lines = text.splitlines(keepends=True)

positions = [0]
position = 0

for line in lines:
    if line.startswith("#") and position != 0:
        positions.append(position)

    position += len(line)

positions.append(len(text))

for i in range(len(positions) - 1):
    start = positions[i]
    end = positions[i + 1]

    print("Start:", start)
    print("End:", end)
    print(text[start:end])
    print("-" * 30)
```
not quite complete ready to use, cos .md can contain code blocks, headings of different levels and other structures. THis is just a fundamental principle. 


## Combining chunking strategies
------------------------------------------
What happens if AST identifies a function containing 6,000 characters?  
We want chunks no larger than 2,000 characters.  
We can combine the strategies we have learned.  
```bash
Original file
      │
      ▼
Structure-based chunking
      │
      ├── Chunk A:  500 characters → Keep
      ├── Chunk B: 1200 characters → Keep
      ├── Chunk C: 6000 characters → Split further
      └── Chunk D:  800 characters → Keep
                          │
                          ▼
                  Overlapping chunking
```

for oversized chunks, we use overlapping chunking algorithm:
```bash
def split_large_chunk(
    text: str,
    max_size: int = 2000,
    overlap: int = 200       # The overlap of 200 characters
) -> list[str]:

    chunks = []
    step = max_size - overlap

    for i in range(0, len(text), step):
        chunks.append(text[i:i + max_size])

        if i + max_size >= len(text):
            break

    return chunks
```
In our final implementation, we will also preserve the original offsets when splitting these oversized chunks and validate the input parameters.

For every chunk we produce, the following must always be true:  
preserve this relationship throughout our project, and thus avoid many problems with the moulinette.
```bash
chunk.text == original_text[
    chunk.first_character_index:
    chunk.last_character_index
]
```
the most important invariant in our chunker is:
```bash
chunk.text == original_text[
    chunk.first_character_index:chunk.last_character_index
]
```
An invariant is a condition that must always remain true throughout an operation.  