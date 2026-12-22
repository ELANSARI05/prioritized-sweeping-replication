from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

MOVES = (
    (-1, 0),  # Up
    (1, 0),   # Down
    (0, -1),  # Left
    (0, 1)    # Right
)


class Maze:

    def __init__(self, label):

        path = ROOT / "mazes" / f"{label}.txt"
        self.rows = path.read_text().splitlines()

        # Identify accessible cells
        self.cells = []

        for r, row in enumerate(self.rows):
            for c, cell in enumerate(row):
                if cell != "#":
                    self.cells.append((r, c))

        # Assign an integer ID to each state
        ids = {
            cell: i for i, cell in enumerate(self.cells)
        }

        # Identify start and goal states
        for (r, c), state in ids.items():
            if self.rows[r][c] == "S":
                self.start = state

            if self.rows[r][c] == "G":
                self.goal = state

        # Construct the transition table
        self.next = []

        for state, (r, c) in enumerate(self.cells):

            successors = []

            for dr, dc in MOVES:
                destination = (r + dr, c + dc)
                next_state = ids.get(destination, state)

                successors.append(next_state)

            self.next.append(successors)

        self.visits = 0

    def step(self, state, action):

        dest = self.next[state][action]

        reward = 100 if dest == self.goal else 0

        if dest == self.goal:
            self.visits += 1

        reset = self.visits == 10

        if reset:
            self.visits = 0

        return dest, reward, reset