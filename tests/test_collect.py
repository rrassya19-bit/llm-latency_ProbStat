"""MOCKS ONLY: no network calls, credentials, or project data."""
import csv
from collect import normalize_model_id, model_ids_match, is_truncated, scrub, session_guard, should_stop
CFG={'valid_target_per_session':2,'max_attempts_per_service':4,'session_failure_fraction_stop':0.30}
Z={'gemini':0,'groq':0}
def test_stop_after_cap():
    """MOCK stop state."""
    assert should_stop({'gemini':2,'groq':0},{'gemini':2,'groq':4},{'gemini':0,'groq':1},Z,CFG).startswith('target reached')
def test_stop_failure_rate_pooled():
    """MOCK pooled failure state."""
    assert 'failure rate' in should_stop(Z,{'gemini':5,'groq':5},{'gemini':2,'groq':2},Z,CFG)
def test_stop_failure_rate_single_service():
    """MOCK: one service failing >30% after 10 attempts must stop the session even if the other is fine."""
    assert 'groq' in should_stop(Z,{'gemini':10,'groq':10},{'gemini':0,'groq':4},Z,CFG)
def test_no_stop_when_failure_rate_ok():
    """MOCK: 3 of 10 failures is exactly 30% and must not stop."""
    cfg=dict(CFG,max_attempts_per_service=40,valid_target_per_session=25)
    assert should_stop(Z,{'gemini':10,'groq':10},{'gemini':3,'groq':3},Z,cfg)==''
def test_stop_three_429():
    """MOCK consecutive 429 state."""
    assert 'three consecutive' in should_stop(Z,{'gemini':1,'groq':1},{'gemini':0,'groq':1},{'gemini':0,'groq':3},CFG)
def test_normalize_model_id():
    """MOCK model IDs."""
    assert normalize_model_id('models/gemini-3.5-flash-lite')=='gemini-3.5-flash-lite' and normalize_model_id('')==''
def test_model_ids_match():
    """MOCK: exact, prefixed and versioned IDs match; a different model does not."""
    assert model_ids_match('models/gemini-3.5-flash-lite','gemini-3.5-flash-lite')
    assert model_ids_match('gemini-3.5-flash-lite-002','gemini-3.5-flash-lite')
    assert not model_ids_match('gemini-4-hydrogen','gemini-3.5-flash-lite')
    assert not model_ids_match('gemini-3.5-flash-liteX','gemini-3.5-flash-lite')
def test_is_truncated():
    """MOCK finish reasons."""
    assert is_truncated('FinishReason.MAX_TOKENS') and is_truncated('length')
    assert not is_truncated('FinishReason.STOP') and not is_truncated('stop') and not is_truncated(None)
def test_session_guard_duplicate_csv(tmp_path):
    """MOCK CSV duplicate session."""
    p=tmp_path/'measurements.csv'
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['session_id']); w.writeheader(); w.writerow({'session_id':3})
    try: session_guard(3,p,tmp_path/'meta.json'); assert False
    except FileExistsError: pass
def test_session_guard_existing_metadata(tmp_path):
    """MOCK metadata no-overwrite."""
    m=tmp_path/'meta.json'; m.write_text('{}')
    try: session_guard(4,tmp_path/'measurements.csv',m); assert False
    except FileExistsError: pass
def test_session_guard_rejects_non_real_ids(tmp_path):
    """MOCK: smoke (-1) and pilot (0) IDs are never valid real sessions."""
    for sid in (-1,0):
        try: session_guard(sid,tmp_path/'m.csv',tmp_path/'x.json'); assert False
        except ValueError: pass

def test_scrub_hides_keys(monkeypatch):
    """MOCK: fake key values only; scrub must never leave a key in printed text."""
    monkeypatch.setenv('GROQ_API_KEY','fake-groq-123'); monkeypatch.setenv('GEMINI_API_KEY','fake-gem-456')
    out=scrub('bad fake-groq-123 and fake-gem-456 here')
    assert 'fake-groq-123' not in out and 'fake-gem-456' not in out and out.count('***')==2