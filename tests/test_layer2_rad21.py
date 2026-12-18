"""CPU regression checks for genomic positions and RAD21 supervision."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from cshark.data.chromosome_dataset import ChromosomeDataset, aligned_hic
from cshark.inference.utils.hierarchical_utils import load_hierarchical_rad21_predictor
from cshark.model.blocks import AttnModule, PositionalEncoding, load_for_finetuning
from cshark.training import train_hierarchical_with_enformer as training


def test_positions_are_genomic_and_batch_invariant():
    pe = PositionalEncoding(9).eval()
    y = pe(torch.zeros(2, 777, 9))
    torch.testing.assert_close(y[0], y[1])
    assert not torch.equal(y[0, 0], y[0, 511])
    torch.testing.assert_close(y[:, :512], pe(torch.zeros(2, 512, 9)))
    attention = AttnModule(hidden=16, layers=1).eval()
    x = torch.randn(3, 17, 16)
    order = [2, 0, 1]
    torch.testing.assert_close(attention(x)[order], attention(x[order]))
    torch.testing.assert_close(attention(x)[2:], attention.inference(x[2:]))


def test_legacy_positions_load_for_reproduction_but_do_not_warm_start():
    pe = PositionalEncoding(8).eval()
    state = {'pe': pe.pe[:, :256].transpose(0, 1)}
    x = torch.zeros(2, 512, 8)
    with pytest.warns(UserWarning, match='legacy batch-row positions'):
        pe.load_state_dict(state, strict=True)
    torch.testing.assert_close(pe(x), x + state['pe'][:2])
    copy = PositionalEncoding(8).eval()
    with pytest.warns(UserWarning, match='legacy batch-row positions'):
        copy.load_state_dict(pe.state_dict())
    torch.testing.assert_close(copy(x), pe(x))
    fresh = PositionalEncoding(8).eval()
    load_for_finetuning(fresh, state)
    assert fresh.pe.shape == (1, 512, 8)
    assert state['pe'].shape == (256, 1, 8)
    copy.load_state_dict(fresh.state_dict())
    torch.testing.assert_close(copy(x)[0], copy(x)[1])


def make_args(tmp_path, *extra):
    parser = training.init_parser(return_parser=True)
    args = parser.parse_args([
        '--data-root', str(tmp_path), '--celltypes', 'treated', 'untagged_untreated',
        '--input-features', 'ctcf', 'rad21', '--target-features', 'ctcf', 'rad21',
        '--matrix-size', '512', '--target-feature-size', '512', '--latent-dim', '16',
        '--conditions', '0.5,1', '1,1', '--target-loss', 'poisson',
        '--layer2-no-seq', '--layer3-no-seq', *extra])
    args = training.finalize_args(args)
    args.condition_table = dict(zip(args.dataset_celltypes, args.conditioning_vec))
    return args


def make_batch(module, chroms=('chr1', 'chr1')):
    n = 16384
    seq = torch.rand(2, n, module.sequence_channels)
    tracks = [torch.rand(2, n) for _ in range(2)]
    fields = [seq, tracks]
    if module.hparams.predict_hic:
        fields.append(torch.rand(2, 4, 4))
    if module.predict_1d:
        fields.append([module.pool_track_targets(t, 4) for t in tracks])
    fields.extend([torch.zeros(2), torch.full((2,), n), chroms, torch.zeros(2),
                   torch.tensor([[0.5, 1.0], [1.0, 1.0]])])
    if module.emit_celltype_index:
        fields.append(torch.arange(2))
    if module.batch_has_availability:
        fields.append(torch.ones(2, module.availability_width))
    return fields


def test_clean_labels_and_linear_bin_means(tmp_path):
    module = training.Layer2OnlyModule(make_args(tmp_path, '--layer2-only', '--assembly2', 'other'))
    batch = make_batch(module)
    x, mat, tgt, cv, _ = module.proc_batch(batch)
    assert module.sequence_channels == 10 and mat is None and tgt is None and cv.shape == (2, 2)
    raw, target = module._rad21_step(batch)
    torch.testing.assert_close(target, module.pool_track_targets(x[:, :, 11], raw.shape[1]))
    values = np.log1p(np.array([0., 8., 0., 0., 0., 0., 0., 0.], dtype=np.float32))
    ds = object.__new__(ChromosomeDataset)
    track = SimpleNamespace(path='rad21', norm='log', track_present=True, get=lambda *args: values)
    ds.__dict__.update(hierarchical_targets=True, predict_1d=True, predict_hic=False,
                       use_aug=True, seq=SimpleNamespace(get=lambda *args: np.zeros((8, 5))),
                       seq2=None, intervals=[(0, 9)], bins=8, res=1, chr_name='chrX',
                       genomic_features=[track], target_tracks=[track], target_1d_len=2,
                       noise_free_idx={0}, feature_strand_pairs={}, target_track_strand_pairs={})
    ds.gaussian_noise = lambda item, _: item + 1
    _, inputs, _, targets, *_ = ds[0]
    np.testing.assert_allclose(sorted(targets[0]), [0., np.log1p(2.)], rtol=1e-6)
    pooled = module.pool_track_targets(torch.from_numpy(inputs[0])[None, :, None], 2)
    np.testing.assert_allclose(pooled[0, :, 0], targets[0], atol=1e-6)
    with pytest.raises(ValueError):
        module.pool_track_targets(x, 3)


def test_hic_partial_bin_and_origin():
    def get(start, window, res):
        assert (start, window, res) == (10, 40, 10)
        return np.diag([0., 0., 0., 1.])

    # The last output center at bp 42 is 70% of the way from 35 to 45.
    mat = aligned_hic(SimpleNamespace(get=get), 14, 46, 10, 4)
    assert mat[-1, -1] == pytest.approx(0.7 ** 2)
    assert not mat[:-1].any()


def test_diploid_full_chain_gradient_with_small_enformer(tmp_path, monkeypatch):
    class TinyEnformer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.scale = torch.nn.Parameter(torch.tensor(1.0))

        def forward(self, seq, **kwargs):
            assert seq.shape[2] == 4
            return seq[:, :, :1].unflatten(1, (-1, 128)).mean(2) * self.scale

    monkeypatch.setattr(training.TrainModule, 'get_hESC_wrapper', lambda *a, **kw: TinyEnformer())
    monkeypatch.setattr(training, 'ENFORMER_TRIM', 0)
    monkeypatch.setattr(training, 'ENFORMER_CONTEXT_LENGTH', 16384)
    monkeypatch.setattr(training, 'ENFORMER_TARGET_LEN', 16384)
    args = make_args(tmp_path, '--assembly2', 'second', '--enformer-mix-mode', 'full')
    module = training.TrainModule(args)
    monkeypatch.setattr(module, 'log', lambda *a, **kw: None)
    monkeypatch.setattr(module, 'current_mix_prob', lambda: 1.)
    module.enformer_tile_starts = [0]
    batch = make_batch(module)
    batch[0][:, :, 0] = 0.
    batch[0][:, :, 5] = 1.
    x, *_ = module.proc_batch(batch)
    assert module.enformer_gt_channels == [10]
    tile = module._enformer_forward_tile(x, 0, use_grad=False)
    torch.testing.assert_close(tile, torch.full_like(tile, .5))
    batch[0][:, :, 5] = torch.rand_like(batch[0][:, :, 5])
    module.hparams.training_loss_weight_enformer = 0.
    module.hparams.training_loss_weight_rad21 = 0.
    module.hparams.training_loss_weight_1d = 0.
    loss = module.training_step(batch, 0)
    loss.backward()
    assert torch.isfinite(loss)
    for grad in (module.enformer.scale.grad, module.input_pred_model.encoder.conv_end.weight.grad):
        assert grad is not None and torch.isfinite(grad).all() and grad.abs().sum() > 0


@pytest.mark.parametrize('loss', ['poisson', 'mse_log1p'])
def test_rad21_checkpoint_retains_units_and_excludes_target(tmp_path, loss):
    from cshark.inference.utils.hierarchical_utils import predict_rad21

    args = make_args(tmp_path, '--layer2-only', '--target-loss', loss)
    args.conditioning_vec = args.condition_table = None
    module = training.Layer2OnlyModule(args).eval()
    batch = make_batch(module)[:-1]  # no conditioning vector
    x = module.proc_batch(batch)[0]
    with torch.no_grad():
        raw, target = module._rad21_step(batch)
        expected = (torch.exp(raw) if loss == 'poisson' else torch.expm1(raw).clamp_min(0))
        if loss == 'poisson':
            expected_loss = raw.exp() - raw * target.expm1()
        else:
            expected_loss = (raw - target).square()
        torch.testing.assert_close(module.loss_1d(raw, target), expected_loss)

    path = tmp_path / 'layer2.ckpt'
    torch.save(dict(hyper_parameters=vars(args), state_dict=module.state_dict()), path)
    model, tracks, idx, _ = load_hierarchical_rad21_predictor(path, device='cpu')
    assert tracks[idx] == 'rad21' and model.target_loss == loss
    x[:, :, :module.sequence_channels] = 0
    x[:, :, module.sequence_channels + idx] = 100
    np.testing.assert_allclose(predict_rad21(model, x, idx), expected.numpy(), atol=1e-6)


def test_cross_species_heldout_validation(tmp_path, monkeypatch):
    parser = training.init_parser(return_parser=True)
    cli = ['--data-root', str(tmp_path), '--layer2-only', '--assembly', 'hg38',
           '--celltypes', 'H1', '--heldout-celltypes', 'mESC', '--celltype-assemblies', 'mESC=mm10',
           '--input-features', 'ctcf', 'rad21', '--num-workers', '0', '--num-gpu', '1',
           '--latent-dim', '16', '--target-feature-size', '512', '--matrix-size', '512']
    args = training.finalize_args(parser.parse_args(cli))
    assert args.layer2_no_seq and not args.predict_hic
    assert training.celltype_assembly(args, 'H1') == 'hg38'
    assert training.celltype_assembly(args, 'mESC') == 'mm10'
    module = training.Layer2OnlyModule(args)
    monkeypatch.setattr(module, 'get_dataset', lambda args, mode, cell: [(mode, cell)])
    assert module.get_dataloader(args, 'train').dataset[0] == ('train', 'H1')
    val = module.get_dataloader(args, 'val')
    assert [loader.dataset[0] for loader in val] == [('val', 'H1'), ('val', 'mESC')]
    assert all(loader.num_workers == 0 for loader in val)
    args.checkpoint_metric = 'heldout_mESC_corr_rad21'
    with pytest.raises(ValueError, match='held-out evaluation metric'):
        training.selection_callbacks(args)
    with pytest.raises(ValueError, match='must not also be in'):
        training.finalize_args(parser.parse_args(cli + ['--heldout-celltypes', 'H1']))
