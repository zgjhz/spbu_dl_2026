import unittest

from node import Node


class TestNode(unittest.TestCase):
    def test_example_negative_relu(self):
        a, b, c = Node(2), Node(-3), Node(10)
        d = a + b * c
        e = d.relu()
        e.backward()
        self.assertEqual((d.data, e.data), (-28, 0))
        self.assertEqual([x.grad for x in (a, b, c, d, e)], [0, 0, 0, 0, 1])
        d.backward()
        self.assertEqual([x.grad for x in (a, b, c, d)], [1, 10, -3, 1])

    def test_shared_subgraph(self):
        x = Node(-2)
        y = x * x
        z = (y + 3 * y) * y + x
        z.backward()
        self.assertEqual(z.data, 62)
        self.assertEqual(y.grad, 32)
        self.assertEqual(x.grad, -127)

    def test_relu_zero(self):
        x = Node(0)
        x.relu().backward()
        self.assertEqual(x.grad, 0)

    def test_constants_and_repeated_passes(self):
        x = Node(3)
        f = (1 + 4 * x).relu() + x * 2
        f.backward()
        self.assertEqual(x.grad, 6)
        f.backward(grad=0.5)
        self.assertEqual(x.grad, 3)

    def test_finite_difference(self):
        def fn(x):
            return ((x * x + 2 * x).relu() + 1) * x
        def value(t):
            return (max(0., t*t + 2*t) + 1) * t
        for t in [-3.1, -0.5, 0.7]:
            x = Node(t)
            fn(x).backward()
            h = 1e-5
            self.assertAlmostEqual(x.grad, (value(t+h) - value(t-h)) / (2*h), places=6)

    def test_deep_graph(self):
        x = f = Node(1)
        for _ in range(5000):
            f = f + 1
        f.backward()
        self.assertEqual((f.data, x.grad), (5001, 1))
