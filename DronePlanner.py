import heapq
import math

class DronePathPlanner:

    def __init__(self, grid, start, goal):
        self.grid = grid
        self.start = start
        self.goal = goal

        self.rows = len(grid)
        self.cols = len(grid[0])

        self.directions = [
            (-1, 0), (1, 0), (0, -1), (0, 1),
            (-1, -1), (-1, 1), (1, -1), (1, 1)
        ]

        self.cost = math.sqrt(2)

    def is_valid(self, x, y):
        return (0 <= x < self.rows and
                0 <= y < self.cols and
                self.grid[x][y] == 1)

    def ucs(self):

        priority_queue = [(0, self.start)]

        visited = set()
        parent = {self.start: None}

        while priority_queue:

            cost, (x, y) = heapq.heappop(priority_queue)

            if (x, y) in visited:
                continue

            visited.add((x, y))

            if (x, y) == self.goal:
                return self.reconstruct_path(parent)

            for dx, dy in self.directions:

                new_x = x + dx
                new_y = y + dy

                if (self.is_valid(new_x, new_y) and
                    (new_x, new_y) not in visited):

                    heapq.heappush(
                        priority_queue,
                        (cost + self.cost, (new_x, new_y))
                    )

                    parent[(new_x, new_y)] = (x, y)

        return None

    def reconstruct_path(self, parent):

        path = []
        node = self.goal

        while node is not None:
            path.append(node)
            node = parent[node]

        return path[::-1]


grid = [
    [1, 1, 1, 1, 1],
    [1, 0, 1, 0, 1],
    [1, 1, 1, 1, 1],
    [1, 0, 1, 0, 1],
    [1, 1, 1, 1, 1]
]

start = (0, 0)
goal = (4, 4)

drone = DronePathPlanner(grid, start, goal)

shortest_path = drone.ucs()

if shortest_path:
    print("Shortest Path:", shortest_path)
else:
    print("No valid path found")