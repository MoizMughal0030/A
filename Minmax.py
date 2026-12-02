
import math

class Node:
    def __init__(self, value=None):
        self.value = value
        self.children = []
        self.minmax_value = None


def minimax(node, depth, maximizing_player):

    if depth == 0 or len(node.children) == 0:
        return node.value

    if maximizing_player:

        best_value = -math.inf

        for child in node.children:
            value = minimax(child, depth - 1, False)
            best_value = max(best_value, value)

        node.minmax_value = best_value
        return best_value

    else:

        best_value = math.inf

        for child in node.children:
            value = minimax(child, depth - 1, True)
            best_value = min(best_value, value)

        node.minmax_value = best_value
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

answer = minimax(root, depth, True) #True means its starting from Max and False means its starting from min

print("Minimax Value:", answer)
print("Root Value:", root.minmax_value)
print("B Value:", B.minmax_value)
print("C Value:", C.minmax_value)
