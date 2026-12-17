import copy
import unittest

import torch

from optimizers import Adagrad, AdamW, Momentum, RMSProp

CASES = (
    (Momentum, torch.optim.SGD, dict(momentum=0.85)),
    (Adagrad, torch.optim.Adagrad, dict(eps=1e-9)),
    (RMSProp, torch.optim.RMSprop, dict(alpha=0.92, eps=1e-7)),
    (AdamW, torch.optim.AdamW, dict(betas=(0.8, 0.97), weight_decay=0.08, eps=1e-8)),
)


def groups(tensors):
    return [{"params": [p], "lr": lr} for p, lr in zip(tensors, (0.03, 0.007))]


class TestOptimizers(unittest.TestCase):
    def test_against_torch(self):
        for custom, reference, kwargs in CASES:
            with self.subTest(optimizer=custom.__name__):
                rng = torch.Generator().manual_seed(7)
                xs = [torch.randn((3, 5), dtype=torch.double, generator=rng) for _ in range(2)]
                ys = [p.clone() for p in xs]
                opt, ref = custom(groups(xs), **kwargs), reference(groups(ys), **kwargs)
                for t in range(20):
                    for j, (x, y) in enumerate(zip(xs, ys)):
                        grad = torch.randn(x.shape, dtype=x.dtype, generator=rng)
                        if t % 6 == 0:
                            grad.zero_()
                        if j == 1 and t % 3 == 0:
                            grad = None
                        x.grad = grad
                        y.grad = None if grad is None else grad.clone()
                    opt.step()
                    ref.step()
                    for x, y in zip(xs, ys):
                        torch.testing.assert_close(x, y, atol=1e-12, rtol=1e-12)

    def test_resume(self):
        for custom, _, _ in CASES:
            with self.subTest(optimizer=custom.__name__):
                x = torch.tensor([1., -2.])
                a = custom([x])
                x.grad = torch.tensor([2., 3.])
                a.step()
                y = x.clone()
                b = custom([y])
                b.load_state_dict(copy.deepcopy(a.state_dict()))
                x.grad = y.grad = torch.tensor([-1., 1.])
                a.step()
                b.step()
                torch.testing.assert_close(x, y, atol=0, rtol=0)

    def test_minimize_quadratic(self):
        for custom, _, _ in CASES:
            with self.subTest(optimizer=custom.__name__):
                x = torch.tensor([1., -1.], requires_grad=True)
                opt = custom([x], lr=0.08)

                def closure():
                    opt.zero_grad()
                    value = x.square().sum()
                    value.backward()
                    return value

                for _ in range(200):
                    self.assertTrue(torch.isfinite(opt.step(closure)))
                self.assertLess(x.square().sum().item(), 0.01)

    def test_decay_only_when_gradient_present(self):
        x, y = torch.tensor(2.), torch.tensor(2.)
        opt = AdamW([x, y], lr=0.1, weight_decay=0.5)
        x.grad = torch.tensor(0.)
        opt.step()
        self.assertAlmostEqual(x.item(), 1.9)
        self.assertEqual(y.item(), 2.)
        self.assertNotIn(y, opt.state)

    def test_invalid_parameters(self):
        for custom, _, _ in CASES:
            with self.assertRaises(ValueError):
                custom([torch.tensor(0.)], lr=-1.)
        with self.assertRaises(ValueError):
            AdamW([torch.tensor(0.)], betas=(1., 0.99))
