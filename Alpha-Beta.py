
import math

class Node:
    def __init__(self, value=None):
        self.value = value
        self.children = []


def alpha_beta(node, depth, alpha, beta, maximizing_player):

    if depth == 0 or len(node.children) == 0:
        return node.value

    if maximizing_player:

        best_value = -math.inf

        for child in node.children:

            value = alpha_beta(
                child, depth - 1,
                alpha, beta, False
            )

            best_value = max(best_value, value)

            alpha = max(alpha, best_value)

            if beta <= alpha:
                print("Pruned:", child.value)
                break

        return best_value

    else:

        best_value = math.inf

        for child in node.children:

            value = alpha_beta(
                child, depth - 1,
                alpha, beta, True
            )

            best_value = min(best_value, value)

            beta = min(beta, best_value)

            if beta <= alpha:
                print("Pruned:", child.value)
                break

        return best_value


# TREE CREATION

root = Node("A")

B = Node("B")
C = Node("C")

root.children = [B, C]

D = Node("D")
E = Node("E")
F = Node("F")
G = Node("G")

B.children = [D, E]
C.children = [F, G]

D.children = [Node(2), Node(3)]
E.children = [Node(5), Node(9)]
F.children = [Node(0), Node(1)]
G.children = [Node(7), Node(5)]


# RUN ALGORITHM

depth = 3

answer = alpha_beta(
    root,
    depth,
    -math.inf,
    math.inf,
    True
)

print("Optimal Value:", answer)
