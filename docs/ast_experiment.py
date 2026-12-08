import ast

def main():
    with open("player.py", "r", encoding="utf-8") as f:
        text = f.read()

    lines = text.splitlines(keepends=True)

    offsets = [0]

    for line in lines:
        offsets.append(offsets[-1] + len(line))

    tree = ast.parse(text)

    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            start = offsets[node.lineno - 1]
            end = offsets[node.end_lineno]

            chunk = text[start:end]

            print("Name:", node.name)
            print("Start:", start)
            print("End:", end)
            print("Length:", end - start)
            print(chunk)
            print("-" * 30)

if __name__ == "__main__":
    main()