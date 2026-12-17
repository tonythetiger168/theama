# SPDX-License-Identifier: Apache-2.0
"""Boundary pins for theama.avatar.audio_drive.AudioDrive (M6a skeleton).

Base coverage (tests/test_m6_avatar_skeletons.py) pins the happy path:
forward shape, token count following the video grid, window attribute
storage, frame_queries expand+dtype, and eval-mode determinism.  This
suite pins the module-layer boundary semantics that the skeletons leave
open: exact signatures, attention wiring, parameter layout, expand-view
storage quirks, uniform-query behaviour, degenerate-input edges, and
verbatim error messages.  All values were probed against the real module
before writing (pure CPU, no GPU / network / weights).
"""

import inspect
import re

import pytest
import torch
import torch.nn as nn

from theama.avatar.audio_drive import AudioDrive


# ---------------------------------------------------------------------------
# signatures & defaults
# ---------------------------------------------------------------------------

class TestSignatures:
    def test_init_signature_defaults(self):
        sig = inspect.signature(AudioDrive.__init__)
        params = list(sig.parameters.values())
        assert [p.name for p in params] == ["self", "audio_dim", "motion_dim", "window"]
        assert params[1].default == 1024
        assert params[2].default == 512
        assert params[3].default == 16

    def test_forward_signature_no_defaults(self):
        sig = inspect.signature(AudioDrive.forward)
        params = list(sig.parameters.values())
        assert [p.name for p in params] == ["self", "audio_tokens", "n_video_frames"]
        assert params[1].default is inspect.Parameter.empty
        assert params[2].default is inspect.Parameter.empty

    def test_frame_queries_signature(self):
        sig = inspect.signature(AudioDrive.frame_queries)
        assert list(sig.parameters) == ["self", "batch", "n", "device", "dtype"]

    def test_window_default_stored(self):
        assert AudioDrive().window == 16

    def test_module_identity(self):
        assert AudioDrive.__module__ == "theama.avatar.audio_drive"
        assert issubclass(AudioDrive, nn.Module)


# ---------------------------------------------------------------------------
# constructor / attention wiring
# ---------------------------------------------------------------------------

class TestAttentionWiring:
    def test_attn_pool_core_attrs(self):
        ap = AudioDrive().attn_pool
        assert ap.embed_dim == 512
        assert ap.num_heads == 8
        assert ap.head_dim == 64
        assert ap.batch_first is True
        assert ap.dropout == 0.0

    def test_attn_pool_kdim_vdim_follow_audio_dim(self):
        ap = AudioDrive(audio_dim=32, motion_dim=16).attn_pool
        assert ap.kdim == 32
        assert ap.vdim == 32
        assert ap.embed_dim == 16
        assert ap.head_dim == 2

    def test_separate_projection_shapes(self):
        ap = AudioDrive().attn_pool
        assert tuple(ap.q_proj_weight.shape) == (512, 512)
        assert tuple(ap.k_proj_weight.shape) == (512, 1024)
        assert tuple(ap.v_proj_weight.shape) == (512, 1024)

    def test_in_proj_weight_is_none_quirk(self):
        """Differing kdim/vdim/embed_dim force separate q/k/v projections."""
        assert AudioDrive().attn_pool.in_proj_weight is None

    def test_in_proj_bias_shape(self):
        assert tuple(AudioDrive().attn_pool.in_proj_bias.shape) == (1536,)

    def test_named_parameters_exact_set_and_order(self):
        names = [n for n, _ in AudioDrive().named_parameters()]
        assert names == [
            "frame_query",
            "attn_pool.q_proj_weight",
            "attn_pool.k_proj_weight",
            "attn_pool.v_proj_weight",
            "attn_pool.in_proj_bias",
            "attn_pool.out_proj.weight",
            "attn_pool.out_proj.bias",
        ]

    def test_frame_query_parameter_traits(self):
        q = AudioDrive(motion_dim=16).frame_query
        assert isinstance(q, nn.Parameter)
        assert tuple(q.shape) == (1, 1, 16)
        assert q.requires_grad is True
        assert q.is_leaf is True


# ---------------------------------------------------------------------------
# frame_queries expand-view semantics
# ---------------------------------------------------------------------------

class TestFrameQueriesView:
    def test_expand_stride_and_contiguity(self):
        d = AudioDrive(motion_dim=16)
        q = d.frame_queries(2, 3, torch.device("cpu"), torch.float32)
        assert q.stride() == (0, 0, 1)
        assert not q.is_contiguous()

    def test_same_dtype_shares_storage(self):
        """.to() with unchanged device/dtype is a no-op: the expand view
        keeps sharing storage with the learned base vector."""
        d = AudioDrive(motion_dim=16)
        q = d.frame_queries(2, 3, torch.device("cpu"), torch.float32)
        assert q.untyped_storage().data_ptr() == d.frame_query.untyped_storage().data_ptr()

    def test_dtype_promotion_breaks_storage_sharing(self):
        d = AudioDrive(motion_dim=16)
        q = d.frame_queries(1, 1, torch.device("cpu"), torch.float64)
        assert q.dtype == torch.float64
        assert q.untyped_storage().data_ptr() != d.frame_query.untyped_storage().data_ptr()

    def test_expand_view_is_not_leaf(self):
        d = AudioDrive(motion_dim=16)
        q = d.frame_queries(2, 3, torch.device("cpu"), torch.float32)
        assert q.is_leaf is False
        assert type(q.grad_fn).__name__ == "ExpandBackward0"

    def test_batch_zero(self):
        d = AudioDrive(motion_dim=16)
        q = d.frame_queries(0, 3, torch.device("cpu"), torch.float32)
        assert tuple(q.shape) == (0, 3, 16)

    def test_negative_n_verbatim(self):
        d = AudioDrive(motion_dim=16)
        with pytest.raises(RuntimeError, match=re.escape("numel: integer multiplication overflow")):
            d.frame_queries(1, -3, torch.device("cpu"), torch.float32)


# ---------------------------------------------------------------------------
# forward semantics
# ---------------------------------------------------------------------------

class TestForwardSemantics:
    def test_returns_plain_tensor_not_tuple(self):
        """Attention weights are discarded; the result is a bare Tensor."""
        d = AudioDrive(audio_dim=8, motion_dim=16)
        out = d(torch.randn(1, 4, 8), n_video_frames=2)
        assert type(out) is torch.Tensor

    def test_uniform_query_frames_identical(self):
        """Every frame query is the same base vector, so all per-frame
        outputs are bit-identical across the video grid."""
        torch.manual_seed(1)
        d = AudioDrive(audio_dim=8, motion_dim=16).eval()
        with torch.no_grad():
            out = d(torch.randn(2, 6, 8), n_video_frames=5)
        assert torch.equal(out[:, 0], out[:, 1])
        assert torch.equal(out[:, 0], out[:, 4])

    def test_grad_flows_to_frame_query(self):
        d = AudioDrive(audio_dim=8, motion_dim=16)
        out = d(torch.randn(1, 4, 8), n_video_frames=3)
        out.sum().backward()
        assert d.frame_query.grad is not None
        assert float(d.frame_query.grad.abs().sum()) > 0

    def test_empty_audio_gives_zeros(self):
        """Softmax over zero keys yields an all-zero conditioning block,
        with the requested (B, Tv, Dm) shape preserved."""
        d = AudioDrive(audio_dim=8, motion_dim=16).eval()
        with torch.no_grad():
            out = d(torch.randn(1, 0, 8), n_video_frames=3)
        assert tuple(out.shape) == (1, 3, 16)
        assert bool(torch.all(out == 0))

    def test_single_audio_token_rows_equal_and_nonzero(self):
        d = AudioDrive(audio_dim=8, motion_dim=16).eval()
        with torch.no_grad():
            out = d(torch.randn(1, 1, 8), n_video_frames=3)
        assert torch.allclose(out[0, 0], out[0, 2])
        assert not bool(torch.all(out == 0))

    def test_zero_video_frames(self):
        d = AudioDrive()
        out = d(torch.randn(1, 4, 1024), n_video_frames=0)
        assert tuple(out.shape) == (1, 0, 512)

    def test_negative_video_frames_verbatim(self):
        d = AudioDrive()
        with pytest.raises(RuntimeError, match=re.escape("numel: integer multiplication overflow")):
            d(torch.randn(1, 4, 1024), n_video_frames=-2)

    def test_batch_zero_forward(self):
        d = AudioDrive()
        out = d(torch.randn(0, 4, 1024), n_video_frames=2)
        assert tuple(out.shape) == (0, 2, 512)

    def test_no_grad_output_detached(self):
        d = AudioDrive(audio_dim=8, motion_dim=16).eval()
        with torch.no_grad():
            out = d(torch.randn(1, 5, 8), n_video_frames=2)
        assert out.requires_grad is False

    def test_train_mode_deterministic_dropout_zero(self):
        """dropout=0.0 makes even train-mode forward deterministic."""
        d = AudioDrive(audio_dim=8, motion_dim=16)  # train mode
        x = torch.randn(1, 5, 8)
        assert torch.equal(d(x, 3), d(x, 3))


# ---------------------------------------------------------------------------
# error paths (verbatim messages)
# ---------------------------------------------------------------------------

class TestErrorPaths:
    def test_2d_audio_verbatim(self):
        d = AudioDrive()
        with pytest.raises(
            AssertionError,
            match=re.escape(
                "For batched (3-D) `query`, expected `key` and `value` to be "
                "3-D but found 2-D and 2-D tensors respectively"
            ),
        ):
            d(torch.randn(4, 1024), n_video_frames=2)

    def test_wrong_audio_dim_verbatim(self):
        d = AudioDrive()
        with pytest.raises(
            AssertionError,
            match=re.escape(
                "expecting key weights shape of (512, 999), but got torch.Size([512, 1024])"
            ),
        ):
            d(torch.randn(1, 4, 999), n_video_frames=2)

    def test_dtype_mismatch_verbatim(self):
        d = AudioDrive()
        with pytest.raises(
            RuntimeError,
            match=re.escape("mat1 and mat2 must have the same dtype, but got Double and Float"),
        ):
            d(torch.randn(1, 4, 1024, dtype=torch.float64), n_video_frames=2)

    @pytest.mark.parametrize("bad_dim", [1, 7, 10])
    def test_motion_dim_not_divisible_by_heads_verbatim(self, bad_dim):
        with pytest.raises(AssertionError, match=re.escape("embed_dim must be divisible by num_heads")):
            AudioDrive(audio_dim=8, motion_dim=bad_dim)

    def test_motion_dim_zero_verbatim(self):
        with pytest.raises(
            ValueError,
            match=re.escape(
                "embed_dim and num_heads must be greater than 0, got embed_dim=0 and num_heads=8 instead"
            ),
        ):
            AudioDrive(audio_dim=8, motion_dim=0)

    def test_missing_n_video_frames_verbatim(self):
        d = AudioDrive()
        with pytest.raises(
            TypeError,
            match=re.escape("AudioDrive.forward() missing 1 required positional argument: 'n_video_frames'"),
        ):
            d(torch.randn(1, 4, 1024))


# ---------------------------------------------------------------------------
# window quirks (stored but unused by the skeleton forward)
# ---------------------------------------------------------------------------

class TestWindowQuirks:
    def test_window_unused_in_forward(self):
        torch.manual_seed(7)
        a = AudioDrive(audio_dim=8, motion_dim=16, window=1)
        torch.manual_seed(7)
        b = AudioDrive(audio_dim=8, motion_dim=16, window=999)
        a.eval(); b.eval()
        x = torch.randn(1, 6, 8)
        with torch.no_grad():
            assert torch.equal(a(x, 2), b(x, 2))

    def test_negative_window_accepted_silently(self):
        d = AudioDrive(audio_dim=8, motion_dim=16, window=-5)
        assert d.window == -5
        assert tuple(d(torch.randn(1, 3, 8), 2).shape) == (1, 2, 16)

    def test_zero_window_accepted_silently(self):
        assert AudioDrive(audio_dim=8, motion_dim=16, window=0).window == 0

    def test_float_window_stored_as_is(self):
        w = AudioDrive(audio_dim=8, motion_dim=16, window=2.5).window
        assert w == 2.5
        assert type(w) is float

    def test_audio_dim_zero_init_ok_and_forward_works(self):
        """kdim/vdim=0 is accepted by MultiheadAttention; forward over
        zero-width audio tokens still emits (B, Tv, Dm)."""
        d = AudioDrive(audio_dim=0, motion_dim=16)
        assert tuple(d(torch.randn(1, 4, 0), 2).shape) == (1, 2, 16)
