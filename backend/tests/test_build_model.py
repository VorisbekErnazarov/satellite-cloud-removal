"""Run from backend/:  python -m tests.test_build_model   (no weights needed)"""
import torch

from models.unet import TemporalUNet, UNetAttention, build_model


def main():
    x = torch.rand(1, 15, 64, 64)
    for transposed in (True, False):
        net = UNetAttention(transposed=transposed).eval()
        state = net.state_dict()
        with torch.no_grad():
            assert torch.allclose(build_model(state).eval()(x), net(x))
        if not transposed:      # checkpoints of the older training code
            old = {k.replace('.1.', '.up.1.') if k.startswith('up') else k: v for k, v in state.items()}
            with torch.no_grad():
                assert torch.allclose(build_model(old).eval()(x), net(x))
        state.pop('up4.weight' if transposed else 'up4.1.weight')
        try:
            build_model(state)
        except RuntimeError:
            pass
        else:
            raise AssertionError('a partly matching checkpoint must not load')
    assert isinstance(build_model(TemporalUNet().state_dict()), TemporalUNet)
    print('ok')


if __name__ == '__main__':
    main()
