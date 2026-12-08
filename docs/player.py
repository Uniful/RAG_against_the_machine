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