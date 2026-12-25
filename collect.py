"""Local real-API latency collector. Tests use mocks; this module is not run in sandbox."""
from __future__ import annotations
import argparse, csv, importlib.metadata, json, os, platform, random, sys, time
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo
import yaml
from dotenv import load_dotenv
from google import genai
from google.genai import types
from groq import Groq

for _stream in (sys.stdout, sys.stderr):
    try: _stream.reconfigure(encoding='utf-8', errors='replace')
    except Exception: pass

ROOT=Path(__file__).resolve().parent
RAW=ROOT/'data'/'raw'
CSV_PATH=RAW/'measurements.csv'
FIELDS=['timestamp_utc','timestamp_local_wib','session_id','trial_idx','order_in_pair','service','model_id_requested','model_id_returned','thinking_mode','temperature','max_output_tokens','streaming','prompt_id','ttft_s','total_s','output_tokens','output_chars','thinking_tokens','reasoning_tokens','finish_reason','http_status','success','error_type','is_warmup']
SERVICES=('gemini','groq')

def normalize_model_id(value):
    return (value or '').removeprefix('models/')

def model_ids_match(returned, requested):
    """True if the returned ID equals the requested one or is a dated/versioned variant of it (e.g. requested + '-002'). Exact returned IDs are always stored in the CSV."""
    r=normalize_model_id(returned); q=normalize_model_id(requested)
    return r==q or r.startswith(q+'-')

def scrub(text):
    for name in ('GEMINI_API_KEY','GROQ_API_KEY'):
        v=os.environ.get(name)
        if v: text=text.replace(v,'***')
    return text

def is_truncated(finish_reason):
    f=str(finish_reason or '').upper()
    return 'MAX_TOKENS' in f or f=='LENGTH'

def status_code(exc):
    response=getattr(exc,'response',None)
    value=getattr(exc,'code',None) or getattr(exc,'status_code',None) or getattr(response,'status_code',None)
    if value is None: return ''
    return str(getattr(value,'value',value))

def session_guard(session_id, csv_path=CSV_PATH, metadata_path=None):
    if session_id < 1: raise ValueError('Real session ID must be >= 1.')
    if metadata_path is None: metadata_path=RAW/f'session_{session_id}_metadata.json'
    if Path(metadata_path).exists(): raise FileExistsError(f'Metadata file already exists for session {session_id}.')
    if Path(csv_path).exists():
        with Path(csv_path).open('r',newline='',encoding='utf-8-sig') as f:
            if any(str(row.get('session_id',''))==str(session_id) for row in csv.DictReader(f)):
                raise FileExistsError(f'Session {session_id} already exists in measurements.csv.')

def should_stop(valid, attempts, failed, consecutive_429, cfg):
    if any(consecutive_429[s]>=3 for s in SERVICES): return 'three consecutive HTTP 429 responses'
    for s in SERVICES:
        if attempts[s]>=10 and failed[s]/attempts[s]>cfg['session_failure_fraction_stop']:
            return f'failure rate exceeded 30% for {s} after at least 10 non-warm-up attempts'
    total=sum(attempts.values()); failures=sum(failed.values())
    if total>=10 and failures/total>cfg['session_failure_fraction_stop']:
        return 'failure rate exceeded 30% after at least 10 non-warm-up attempts'
    if all(valid[s]>=cfg['valid_target_per_session'] or attempts[s]>=cfg['max_attempts_per_service'] for s in SERVICES):
        return 'target reached or maximum non-warm-up attempts reached for both services'
    return ''

def new_row(cfg,session,trial,order,service,warmup):
    now=datetime.now(timezone.utc)
    return {'timestamp_utc':now.isoformat(),'timestamp_local_wib':now.astimezone(ZoneInfo(cfg['timezone'])).isoformat(),'session_id':session,'trial_idx':trial,'order_in_pair':order,'service':service,'model_id_requested':cfg['models'][service],'model_id_returned':'','thinking_mode':cfg['thinking_level'] if service=='gemini' else cfg['reasoning_effort'],'temperature':'','max_output_tokens':cfg['max_output_tokens'],'streaming':True,'prompt_id':cfg['prompt_id'],'ttft_s':'','total_s':'','output_tokens':'','output_chars':'','thinking_tokens':'','reasoning_tokens':'','finish_reason':'','http_status':'','success':0,'error_type':'','is_warmup':int(warmup)}

def gemini_call(client,cfg):
    start=time.perf_counter(); first=None; text=[]; usage=None; returned=''; finish=''
    stream=client.models.generate_content_stream(model=cfg['models']['gemini'],contents=cfg['prompt'],config=types.GenerateContentConfig(max_output_tokens=cfg['max_output_tokens'],thinking_config=types.ThinkingConfig(thinking_level=types.ThinkingLevel[cfg['thinking_level']])))
    for chunk in stream:
        returned=getattr(chunk,'model_version',None) or returned
        if getattr(chunk,'usage_metadata',None) is not None: usage=chunk.usage_metadata
        for cand in getattr(chunk,'candidates',[]) or []:
            finish=getattr(cand,'finish_reason',None) or finish
        part=getattr(chunk,'text',None) or ''
        if part:
            if first is None: first=time.perf_counter()
            text.append(part)
    end=time.perf_counter()
    return {'text':''.join(text),'ttft_s':'' if first is None else first-start,'total_s':end-start,'returned':returned,'output_tokens':getattr(usage,'candidates_token_count','') if usage else '','thinking_tokens':getattr(usage,'thoughts_token_count','') if usage else '','reasoning_tokens':'','finish_reason':str(finish) if finish else ''}

def groq_call(client,cfg):
    start=time.perf_counter(); first=None; text=[]; returned=''; finish=''; usage=None
    stream=client.chat.completions.create(model=cfg['models']['groq'],messages=[{'role':'user','content':cfg['prompt']}],max_completion_tokens=cfg['max_output_tokens'],reasoning_effort=cfg['reasoning_effort'],stream=True)
    for chunk in stream:
        returned=getattr(chunk,'model',None) or returned
        if getattr(chunk,'usage',None) is not None: usage=chunk.usage
        elif getattr(getattr(chunk,'x_groq',None),'usage',None) is not None: usage=chunk.x_groq.usage
        for choice in getattr(chunk,'choices',[]) or []:
            content=getattr(getattr(choice,'delta',None),'content',None) or ''
            if content:
                if first is None: first=time.perf_counter()
                text.append(content)
            finish=getattr(choice,'finish_reason',None) or finish
    end=time.perf_counter(); details=getattr(usage,'completion_tokens_details',None) if usage else None
    return {'text':''.join(text),'ttft_s':'' if first is None else first-start,'total_s':end-start,'returned':returned,'output_tokens':getattr(usage,'completion_tokens','') if usage else '','thinking_tokens':'','reasoning_tokens':getattr(details,'reasoning_tokens','') if details else '','finish_reason':finish or ''}

def append_row(row):
    RAW.mkdir(parents=True,exist_ok=True); exists=CSV_PATH.exists()
    with CSV_PATH.open('a',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=FIELDS)
        if not exists: w.writeheader()
        w.writerow(row); f.flush(); os.fsync(f.fileno())

def collect_one(service,clients,cfg,session,trial,order,warmup,responses,smoke):
    row=new_row(cfg,session,trial,order,service,warmup)
    try:
        result=gemini_call(clients[service],cfg) if service=='gemini' else groq_call(clients[service],cfg)
        row.update(model_id_returned=result['returned'],ttft_s=result['ttft_s'],total_s=result['total_s'],output_tokens=result['output_tokens'],output_chars=len(result['text']),thinking_tokens=result['thinking_tokens'],reasoning_tokens=result['reasoning_tokens'],finish_reason=result['finish_reason'])
        mismatch=bool(normalize_model_id(result['returned'])) and not model_ids_match(result['returned'],row['model_id_requested'])
        if mismatch:
            row['error_type']='ModelMismatchError'
            if not smoke: return_abort=True
            else: return_abort=False
        else:
            return_abort=False
            if is_truncated(result['finish_reason']): row['error_type']='TruncatedOutput'
            elif result['text']: row['success']=1
            else: row['error_type']='EmptyOutputError'
        responses.write(json.dumps({'session_id':session,'trial_idx':trial,'service':service,'response':result['text']},ensure_ascii=False)+'\n'); responses.flush()
    except Exception as exc:
        return_abort=False; row['http_status']=status_code(exc); row['error_type']=type(exc).__name__
        if smoke: print(f'SMOKE ERROR DETAIL {service}: {scrub(str(exc))[:300]}')
    append_row(row)
    if not normalize_model_id(row['model_id_returned']): print(f"WARNING returned model ID empty: service={service}")
    if smoke:
        print(f"SMOKE {service}: requested={row['model_id_requested']} returned={row['model_id_returned']} ttft_s={row['ttft_s']} total_s={row['total_s']} output_tokens={row['output_tokens']} thinking_tokens={row['thinking_tokens']} reasoning_tokens={row['reasoning_tokens']} finish_reason={row['finish_reason']} success={row['success']} error_type={row['error_type']} http_status={row['http_status']} response={result.get('text','')[:200] if 'result' in locals() else ''}")
    else: print(f"call service={service} trial={trial} success={row['success']} error_type={row['error_type']} http_status={row['http_status']}")
    return row,return_abort


def pkg_version(name):
    try: return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError: return 'not-installed'

def main():
    p=argparse.ArgumentParser(); g=p.add_mutually_exclusive_group(required=True)
    g.add_argument('--smoke-test',action='store_true'); g.add_argument('--pilot',action='store_true'); g.add_argument('--session',type=int)
    p.add_argument('--network-note',default=''); p.add_argument('--vpn',choices=['yes','no','unknown'],default='unknown'); a=p.parse_args()
    cfg=yaml.safe_load((ROOT/'config.yaml').read_text(encoding='utf-8'))
    session=-1 if a.smoke_test else 0 if a.pilot else a.session
    if a.session is not None and a.session<1: raise SystemExit('Real session IDs must be >= 1.')
    if not a.smoke_test:
        for k in ('sleep_min_s','sleep_max_s','valid_target_per_session','max_attempts_per_service'):
            if isinstance(cfg.get(k),bool) or not isinstance(cfg.get(k),(int,float)): raise SystemExit(f'Fill config.yaml {k} from account rate limits first.')
        if cfg['sleep_min_s']<0 or cfg['sleep_max_s']<cfg['sleep_min_s']: raise SystemExit('Invalid sleep range.')
    started=datetime.now(timezone.utc); stamp=started.strftime('%Y%m%dT%H%M%S%fZ')
    if session>=1:
        metadata=RAW/f'session_{session}_metadata.json'
        if metadata.exists(): raise SystemExit(f'Metadata already exists: {metadata.name}')
        try: session_guard(session)
        except (ValueError,FileExistsError) as exc: raise SystemExit(str(exc))
    else:
        metadata=RAW/f'session_{session}_metadata_{stamp}.json'   # smoke test / pilot may be repeated
    load_dotenv(ROOT/'.env')
    if not os.environ.get('GEMINI_API_KEY') or not os.environ.get('GROQ_API_KEY'): raise SystemExit('Both API keys must be available through local .env.')
    clients={'gemini':genai.Client(api_key=os.environ['GEMINI_API_KEY'],http_options=types.HttpOptions(timeout=cfg['timeout_s']*1000,retry_options=types.HttpRetryOptions(attempts=1))),'groq':Groq(api_key=os.environ['GROQ_API_KEY'],timeout=cfg['timeout_s'],max_retries=0)}
    rng=random.Random(cfg['seed']+session); valid={s:0 for s in SERVICES}; attempts={s:0 for s in SERVICES}; failed={s:0 for s in SERVICES}; streak={s:0 for s in SERVICES}
    reason='completed'; rows=[]; abort=False
    RAW.mkdir(parents=True,exist_ok=True)
    pause=lambda: time.sleep(rng.uniform(cfg['sleep_min_s'],cfg['sleep_max_s']))
    try:
        with (RAW/f'responses_session_{session}.jsonl').open('a',encoding='utf-8') as responses:
            if a.smoke_test:
                order=list(SERVICES); rng.shuffle(order)
                for pos,s in enumerate(order,1):
                    if pos>1: time.sleep(3)
                    row,_=collect_one(s,clients,cfg,session,1,pos,False,responses,True); rows.append(row)
                reason='smoke test completed'
            elif a.pilot:
                first_call=True
                for trial in range(1,cfg['pilot_trials_per_service']+1):
                    order=list(SERVICES); rng.shuffle(order)
                    for pos,s in enumerate(order,1):
                        if not first_call: pause()
                        first_call=False
                        is_warm=trial<=cfg['warmup_calls_per_service']
                        row,abort=collect_one(s,clients,cfg,session,trial,pos,is_warm,responses,False); rows.append(row)
                        if not is_warm:
                            if row['success']: valid[s]+=1
                            else: failed[s]+=1
                        if abort: reason='returned model ID mismatch'; break
                    if abort: break
                else: reason='pilot completed'
            else:
                warm_counts={s:0 for s in SERVICES}; trial=0; first_call=True
                while True:
                    stop=should_stop(valid,attempts,failed,streak,cfg)
                    if stop: reason=stop; break
                    trial+=1; order=list(SERVICES); rng.shuffle(order); called=0; ended=False
                    for pos,s in enumerate(order,1):
                        is_warm=warm_counts[s]<cfg['warmup_calls_per_service']
                        if not is_warm and (valid[s]>=cfg['valid_target_per_session'] or attempts[s]>=cfg['max_attempts_per_service']): continue
                        if not first_call: pause()
                        first_call=False
                        row,abort=collect_one(s,clients,cfg,session,trial,pos,is_warm,responses,False); rows.append(row); called+=1
                        if is_warm: warm_counts[s]+=1
                        else:
                            attempts[s]+=1
                            if row['success']: valid[s]+=1; streak[s]=0
                            else:
                                failed[s]+=1
                                streak[s]=streak[s]+1 if row['http_status']=='429' else 0
                        if abort: reason='returned model ID mismatch'; ended=True; break
                        stop=should_stop(valid,attempts,failed,streak,cfg)
                        if stop: reason=stop; ended=True; break
                    if ended: break
                    if called==0: reason='no service left to call'; break
    except KeyboardInterrupt: reason='interrupted by user (Ctrl+C)'
    except Exception as exc: reason=f'crashed: {type(exc).__name__}'
    meta={'session_id':session,'start_utc':started.isoformat(),'end_utc':datetime.now(timezone.utc).isoformat(),'python':sys.version,'platform':platform.platform(),'libraries':{n:pkg_version(n) for n in ('google-genai','groq','python-dotenv','numpy','pandas','scipy','matplotlib','PyYAML')},'model_ids':cfg['models'],'config':cfg,'timezone':cfg['timezone'],'execution_environment':'Local Windows PC (user-run)','vpn':a.vpn,'network_note':a.network_note,'valid_non_warmup':valid,'failed_non_warmup':failed,'attempts_non_warmup':attempts,'stop_reason':reason}
    with metadata.open('x',encoding='utf-8') as f: json.dump(meta,f,indent=2,ensure_ascii=False)
    print(f'STOP REASON: {reason}')
    for s in SERVICES: print(f'SUMMARY {s}: valid={valid[s]} failed={failed[s]} attempts={attempts[s]}')
    if reason.startswith('interrupted'): return 130
    if reason.startswith('crashed'): return 1
    return 2 if reason=='returned model ID mismatch' else 0

if __name__=='__main__': raise SystemExit(main())