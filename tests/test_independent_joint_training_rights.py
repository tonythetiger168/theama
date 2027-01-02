import io, json, hashlib
from dataclasses import replace
import torch, pytest
from theama.data.joint_training_rights import JointRightsContext
from theama.data.training_rights import TrainingRightsError

def sha(b): return hashlib.sha256(b).hexdigest()
def tensor_bytes(t):
    b=io.BytesIO(); torch.save(t,b); return b.getvalue()

def fixture(optional=False, bad_tensor=None, *, record_changes=None):
    record={'index':0,'caption':'synthetic','source':'independent-cpu','seq_len':2,'weight':0.5,
            'video_latent':'unused','audio_latent':'unused','text_latent':'unused'}
    tensors={'video_latent':torch.arange(4.).reshape(1,1,1,2,2),'audio_latent':torch.ones(1,2,3),'text_latent':torch.zeros(2,3)}
    if optional:
        record.update(audio_text='synthetic audio',audio_seq_len=1,audio_text_latent='unused')
        tensors['audio_text_latent']=torch.full((2,3),2.)
    if bad_tensor is not None: tensors['audio_latent']=bad_tensor
    if record_changes: record.update(record_changes)
    payloads={k:tensor_bytes(t) for k,t in tensors.items()}
    encoders={k:k+'@independent-test' for k in tensors}
    original=b'independent synthetic data only; not production media'
    # Independent oracle: no use of production manifest builder for issuing grants.
    meta={k:v for k,v in record.items() if not k.endswith('_latent')}
    manifest=json.dumps({'version':'joint-av-cache-v1','metadata':meta,'roles':{k:{'encoder':encoders[k],'size':len(b),'sha256':sha(b)} for k,b in payloads.items()}},sort_keys=True,separators=(',',':'),ensure_ascii=True,allow_nan=False).encode('ascii')
    grant={'source_sha256':sha(original),'cache_sha256':sha(manifest),'license':'owned-explicit-training-grant','origin':'reviewed-original','scope':'joint_av','evidence_id':'independent-synthetic-grant','evaluation_only':False}
    registry=json.dumps({'version':'training-rights-v1','grants':[grant]}).encode()
    ctx=JointRightsContext(registry,sha(registry),tuple(encoders.items()),lambda i:original,lambda i,r:payloads[r])
    return record,tensors,payloads,ctx,sha(manifest),grant

@pytest.mark.parametrize('optional',[False,True])
def test_positive(optional):
    record,tensors,payloads,ctx,digest,_=fixture(optional)
    actual,evidence,receipt=ctx.load(record)
    assert receipt==digest and evidence=='independent-synthetic-grant' and actual.keys()==tensors.keys()
    for k,t in tensors.items(): assert actual[k].device.type=='cpu' and torch.equal(actual[k],t)

@pytest.mark.parametrize('kind',['pin','original','caption','encoder','swap','scope','eval_only','duplicate'])
def test_deny_before_deserialization(kind,monkeypatch):
    r,_,p,c,_,grant=fixture(True)
    if kind=='pin': c=replace(c,trusted_registry_sha256='0'*64)
    elif kind=='original': c=replace(c,read_original=lambda i:b'wrong')
    elif kind=='caption': r['audio_text']='different'
    elif kind=='encoder': c=replace(c,encoder_ids=tuple((k,v+'changed') for k,v in c.encoder_ids))
    elif kind=='swap': p['audio_latent'],p['text_latent']=p['text_latent'],p['audio_latent']
    else:
        if kind=='scope': grant['scope']='dpo'
        if kind=='eval_only': grant['evaluation_only']=True
        rows=[grant,grant] if kind=='duplicate' else [grant]
        raw=json.dumps({'version':'training-rights-v1','grants':rows}).encode()
        c=replace(c,registry_bytes=raw,trusted_registry_sha256=sha(raw))
    def forbidden(*args,**kwargs): pytest.fail('deserialized before grant')
    monkeypatch.setattr(torch,'load',forbidden)
    with pytest.raises(TrainingRightsError): c.load(r)

@pytest.mark.parametrize('value',[float('nan'),float('inf')])
def test_granted_nonfinite_rejected(value):
    r,_,_,c,_,_=fixture(bad_tensor=torch.tensor([value]))
    with pytest.raises(TrainingRightsError,match='unreadable verified audio_latent'): c.load(r)

@pytest.mark.parametrize('bad_tensor',[torch.empty(1,0,3),torch.ones(1,2,3,dtype=torch.int64),torch.ones(1,2,3,dtype=torch.bool),torch.ones(1,2,3,dtype=torch.complex64)])
def test_granted_invalid_latent_rejected(bad_tensor):
    r,_,_,c,_,_=fixture(bad_tensor=bad_tensor)
    with pytest.raises(TrainingRightsError,match='unreadable verified audio_latent'): c.load(r)

@pytest.mark.parametrize('field,role',[('seq_len','text_latent'),('audio_seq_len','audio_text_latent')])
def test_granted_out_of_bounds_conditioning_rejected(field,role):
    r,_,_,c,_,_=fixture(True,record_changes={field:3})
    with pytest.raises(TrainingRightsError,match=f'unreadable verified {role}'): c.load(r)
