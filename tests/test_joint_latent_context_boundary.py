import hashlib, io, json
from dataclasses import replace
import pytest
import torch
from theama.data.joint_latent_loader import JointLatentDataset
from theama.data.joint_training_rights import JointRightsContext, joint_cache_manifest
from theama.data.training_rights import TrainingRightsError

class FakeContext:
    def load(self, record):
        pytest.fail('untrusted context was called')

class DerivedContext(JointRightsContext):
    def load(self, record):
        pytest.fail('untrusted subclass was called')

@pytest.fixture
def sample(tmp_path):
    def sha(b): return hashlib.sha256(b).hexdigest()
    shapes = {'video_latent':(1,2,3,4,5), 'audio_latent':(1,2,3), 'text_latent':(2,3), 'audio_text_latent':(3,3)}
    record = dict(index=0, caption='synthetic', source='test-only', seq_len=1, audio_text='audio', audio_seq_len=2)
    payloads = {}
    for role, shape in shapes.items():
        p = tmp_path / (role + '.pt')
        torch.save(torch.ones(shape),p)
        record[role] = str(p)
        payloads[role] = p.read_bytes()
    encoders = {role: role+'@test' for role in payloads}
    original = b'synthetic original only'
    raw = json.dumps({'version':'training-rights-v1','grants':[dict(source_sha256=sha(original),cache_sha256=sha(joint_cache_manifest(record,encoders,payloads)),license='owned-explicit-training-grant',origin='reviewed-original',scope='joint_av',evidence_id='test-only',evaluation_only=False)]}).encode()
    return record, JointRightsContext(raw,sha(raw),tuple(encoders.items()),lambda i:original,lambda i,role:payloads[role])

@pytest.mark.parametrize('validate',[True,False])
def test_duck_type(sample,validate):
    record, _ = sample
    with pytest.raises(TrainingRightsError,match='trusted JointRightsContext'):
        JointLatentDataset([record],validate=validate,rights_context=FakeContext())

def test_subclass(sample):
    record,ctx=sample
    derived=DerivedContext(ctx.registry_bytes,ctx.trusted_registry_sha256,ctx.encoder_ids,ctx.read_original,ctx.read_cache)
    with pytest.raises(TrainingRightsError,match='trusted JointRightsContext'):
        JointLatentDataset([record],rights_context=derived)

def test_replacement(sample):
    record,ctx=sample
    ds=JointLatentDataset([record],rights_context=ctx,validate=False)
    ds.rights_context=FakeContext()
    with pytest.raises(TrainingRightsError,match='trusted JointRightsContext'):
        ds[0]

def test_verified(sample):
    record,ctx=sample
    item=JointLatentDataset([record],rights_context=ctx)[0]
    assert item['training_evidence_id']=='test-only'
    assert len(item['training_manifest_sha256'])==64
    assert item['audio_text_latent'].shape==(3,3)

def test_wrong_pin(sample):
    record,ctx=sample
    with pytest.raises(TrainingRightsError,match='untrusted registry'):
        JointLatentDataset([record],rights_context=replace(ctx,trusted_registry_sha256='0'*64))[0]

def test_unverified(sample):
    record,_=sample
    item=JointLatentDataset([record],validate=False)[0]
    assert 'training_evidence_id' not in item
    assert 'training_manifest_sha256' not in item
    assert item['audio_text_latent'].shape==(3,3)


@pytest.mark.parametrize('validate', [True, False])
@pytest.mark.parametrize('replacement', ['none', 'different'])
def test_bound_context_cannot_change(sample, validate, replacement, monkeypatch):
    record, ctx = sample
    ds = JointLatentDataset([record], rights_context=ctx, validate=validate)
    assert ds[0]['training_evidence_id'] == 'test-only'
    ds.rights_context = None if replacement == 'none' else replace(ctx)
    monkeypatch.setattr('theama.data.joint_latent_loader._load_finite',
                        lambda *a, **k: pytest.fail('unverified cache read'))
    monkeypatch.setattr(JointRightsContext, 'load',
                        lambda *a, **k: pytest.fail('replacement context used'))
    with pytest.raises(TrainingRightsError, match='context changed after construction'):
        ds[0]


@pytest.mark.parametrize('validate', [True, False])
def test_unverified_mode_cannot_change(sample, validate):
    record, ctx = sample
    ds = JointLatentDataset([record], validate=validate)
    assert 'training_evidence_id' not in ds[0]
    ds.rights_context = ctx
    with pytest.raises(TrainingRightsError, match='context changed after construction'):
        ds[0]
