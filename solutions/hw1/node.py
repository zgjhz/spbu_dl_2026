"""Reverse-mode differentiation for real scalars, without torch or autograd."""


class Node:
    def __init__(self, data, parents=()):
        self.data = float(data)
        self.grad = 0.0
        # An edge holds (parent, local derivative). Keep both edges of x*x.
        self.parents = parents

    def __repr__(self):
        return f"Node(data={self.data:g}, grad={self.grad:g})"

    @staticmethod
    def _wrap(x):
        return x if isinstance(x, Node) else Node(x)

    def __add__(self, other):
        other = self._wrap(other)
        return Node(self.data + other.data, ((self, 1.), (other, 1.)))

    __radd__ = __add__

    def __mul__(self, other):
        other = self._wrap(other)
        return Node(self.data * other.data, ((self, other.data), (other, self.data)))

    __rmul__ = __mul__

    def relu(self):
        return Node(max(0., self.data), ((self, float(self.data > 0)),))

    def backward(self, grad=1.):
        """One fresh backward pass. Compute postorder iteratively for long graphs."""
        visited, order = set(), []
        stack = [(self, False)]
        while stack:
            node, expanded = stack.pop()
            if expanded:
                order.append(node)
            elif node not in visited:
                visited.add(node)
                node.grad = 0.
                stack.append((node, True))
                stack.extend((parent, False) for parent, _ in node.parents)

        self.grad = float(grad)
        for node in reversed(order):
            for parent, local in node.parents:
                parent.grad += node.grad * local


if __name__ == "__main__":
    a, b, c = Node(2), Node(-3), Node(10)
    d = a + b * c
    e = d.relu()
    e.backward()
    print(a, b, c, d, e)
