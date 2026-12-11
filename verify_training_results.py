"""Verify this team's recorded 243-step training run and recompute all A/B scores.

Usage: python verify_training_results.py --training-zip PATH [--blocked-attempt PATH] [--output PATH]
No model inference or optimizer work is performed. Raw predictions stay in the supplied archive.
"""
import argparse
import collections, hashlib, json, math, struct, sys, zipfile
from pathlib import Path
import numpy as np
PROJECT=Path(__file__).resolve().parent
sys.path.insert(0,str(PROJECT))
from gateway.contextual import parse_mentions
from gateway.core import ValidationError
from gateway.extraction_eval import paired_cases

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--training-zip',type=Path,required=True)
parser.add_argument('--blocked-attempt',type=Path)
parser.add_argument('--output',type=Path)
args=parser.parse_args()
p=args.training_zip.resolve()
sha=lambda x:hashlib.sha256(x).hexdigest()
with zipfile.ZipFile(p) as z:
    J=lambda n:json.loads(z.read(n))
    report=J('training_report.json'); freeze=J('freeze_receipt.json'); runtime=J('runtime_probe.json')
    assert z.testzip() is None and len(z.namelist())==len(set(z.namelist()))
    assert report['status']=='TRAINED' and report['training_steps']==243 and report['train_metrics']['epoch']==report['validation_metrics']['epoch']==1.0
    assert report['dependency_install_strategy']=='pinned-before-fresh-worker' and report['runtime_probe']==runtime and runtime['status']=='PASSED' and runtime['nf4_forward_finite'] and runtime['nf4_input_gradient_finite']
    previous=json.loads((PROJECT/'verification/training_retry_note.json').read_text())
    assert previous['observed_status']=='BLOCKED' and previous['observed_optimizer_steps']==0
    assert previous['original_data_sha256']==report['data_hash']
    if args.blocked_attempt:
        with zipfile.ZipFile(args.blocked_attempt) as prior:
            old=json.loads(prior.read('training_report.json'))
        assert old['status']=='BLOCKED' and old['training_steps']==0
        assert old['data_hash']==report['data_hash'] and old['separation']==report['separation'] and old['corpus']==report['corpus']
    public_receipt=json.loads((PROJECT/'verification/freeze_receipt.json').read_text())
    assert freeze==report['freeze'] and freeze['commit']==public_receipt['commit']
    assert freeze['files_sha256']==public_receipt['files_sha256']
    for n,expected in freeze['files_sha256'].items():
        assert sha(z.read('frozen/'+n))==sha((PROJECT/n).read_bytes())==expected,n
    assert J('separation_report.json')==report['separation']
    gold=[json.loads(l) for l in z.read('frozen/benchmark/golden_draft.jsonl').splitlines() if l]
    assert len(gold)==100 and sum(len(c['turns']) for c in gold)==180
    assert len({c['case_id'] for c in gold})==100
    cfg=report['config'];assert cfg['rank']==16 and cfg['alpha']==32 and cfg['quantization']=='NF4' and cfg['base_model']=='Qwen/Qwen3-1.7B'
    assert math.ceil(report['encoded_views']['train']/(cfg['batch_size']*cfg['gradient_accumulation']))==report['training_steps']
    logs=[json.loads(l) for l in z.read('training_log.jsonl').splitlines()]
    assert all(math.isfinite(v) for item in logs for v in item.values() if isinstance(v,float))
    assert not any(isinstance(v,str) and v.lower() in ('inf','-inf','nan') for item in logs for v in item.values())
    assert logs[-1]['step']==243 and logs[-1]['train_loss']==report['train_metrics']['train_loss']
    assert logs[-2]['eval_loss']==report['validation_metrics']['eval_loss']
    # Safetensors is parsed without pickle/deserialization; check data layout, shapes and every float.
    data=z.read('adapter/adapter_model.safetensors');length=struct.unpack('<Q',data[:8])[0]
    header=json.loads(data[8:8+length]);buf=memoryview(data)[8+length:];entries={k:v for k,v in header.items() if k!='__metadata__'}
    assert len(entries)==392 and set(t['dtype'] for t in entries.values())=={'F32'}
    offset=0;count=0;nonzero_b=0;b_matrices=0
    for name,t in sorted(entries.items(),key=lambda item:item[1]['data_offsets'][0]):
        start,end=t['data_offsets'];sz=math.prod(t['shape']);assert start==offset and end-start==4*sz and end<=len(buf)
        assert len(t['shape'])==2 and ('.lora_A.' in name or '.lora_B.' in name)
        assert t['shape'][0 if '.lora_A.' in name else 1]==cfg['rank']
        array=np.frombuffer(buf[start:end],dtype='<f4');assert np.isfinite(array).all(),name
        if '.lora_B.' in name:
            b_matrices+=1;nonzero_b+=bool(np.any(array!=0))
        count+=sz;offset=end
    assert offset==len(buf) and count==cfg['trainable_parameters']==17432576
    assert b_matrices==nonzero_b==196
    adapter_config=J('adapter/adapter_config.json');assert adapter_config['r']==cfg['rank'] and adapter_config['lora_alpha']==cfg['alpha']
    assert cfg['base_revision'] in adapter_config['base_model_name_or_path']
    adapter_sha=sha(data)
    summary=J('extractor_comparison.json');assert {k:v for k,v in report['extraction_comparison'].items() if k!='status'}==summary
    # Independently recompute exact typed span sets using the immutable gold labels.
    def as_set(items):return {(x['start'],x['end'],x['label'],x['text']) for x in items}
    def metrics(c):
        tp,fp,fn=[c[x] for x in ('tp','fp','fn')]
        return {'tp':tp,'fp':fp,'fn':fn,'precision':tp/(tp+fp) if tp+fp else 0.,'recall':tp/(tp+fn) if tp+fn else 0.,'f1':2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None}
    def add(c,correct,extra,missed):
        for k,a in [('tp',correct),('fp',extra),('fn',missed)]:c[k]+=len(a)
    goldlabels=sorted({s['label'] for c in gold for t in c['turns'] for s in t['gold_spans']})
    audits={};trace_objects=[]
    for filename,condition in [('extractor_base_A.json','A_base'),('extractor_adapted_B.json','B_adapted')]:
        obj=J(filename);trace_objects.append(obj);traces=obj['traces'];assert len(traces)==100
        micro=collections.Counter();by_label={k:collections.Counter() for k in goldlabels};by_lang={k:collections.Counter() for k in ('ar','en','mixed')}
        valid_n=exact_n=strict_n=0; invalid_reasons=collections.Counter()
        for c,tr in zip(gold,traces):
            assert tr['case_id']==c['case_id'] and tr['language']==c['language'] and len(tr['turns'])==len(c['turns'])
            correct_case=True
            for g,t in zip(c['turns'],tr['turns']):
                assert g['turn_index']==t['turn_index'];expected=as_set(g['gold_spans']);pred=as_set(t['predictions']);text=g['text']
                assert len(pred)==len(t['predictions']) and all(text[a:b]==v for a,b,_,v in pred|expected)
                if t['valid']:
                    parsed=parse_mentions(text,t['raw'],normalize_digits=True)
                    assert {(s.start,s.end,s.label,s.text) for s in parsed}==pred
                else:
                    assert not pred and t['reason'];invalid_reasons[t['reason']]+=1
                    if t['raw'] is not None:
                        try:parse_mentions(text,t['raw'],normalize_digits=True)
                        except ValidationError:pass
                        else:raise AssertionError('Invalid output was actually valid')
                correct,extra,missed=pred&expected,pred-expected,expected-pred
                assert extra==as_set(t['false_positives']) and missed==as_set(t['false_negatives'])
                exact=t['valid'] and pred==expected;assert exact==t['exact']
                valid_n+=int(t['valid']);exact_n+=int(exact);correct_case &= exact
                add(micro,correct,extra,missed);add(by_lang[c['language']],correct,extra,missed)
                for label in goldlabels:add(by_label[label],*(set(s for s in k if s[2]==label) for k in (correct,extra,missed)))
            assert tr['strict_extraction_pass']==correct_case;strict_n+=int(correct_case)
        labels={k:metrics(v) for k,v in by_label.items()}
        rebuilt={'cases':100,'turns':180,'valid_outputs':valid_n,'exact_turns':exact_n,'strict_extraction_passes':strict_n,'micro':metrics(micro),'macro_f1':sum(x['f1'] for x in labels.values() if x['f1'] is not None)/sum(x['f1'] is not None for x in labels.values()),'by_label':labels,'by_language':{k:metrics(v) for k,v in by_lang.items()}}
        assert rebuilt=={k:v for k,v in obj.items() if k!='traces'}==summary[condition],condition
        audits[condition]={'recomputed':rebuilt,'invalid_reasons':dict(invalid_reasons)}
    paired=paired_cases(*trace_objects);assert paired==summary['paired']
    print('All 7 frozen files and corpus hash match the earlier attempt; 243 steps and finite training logs.')
    print('Safetensors:',len(entries),'FP32 tensors,',count,'finite parameters,',nonzero_b,'nonzero trained B matrices.')
    for key,d in audits.items():print(key,'exactly reproduced metrics:',d['recomputed']['micro'],'strict cases',d['recomputed']['strict_extraction_passes'])
    print('Paired comparison and case-bootstrap verified:',paired)
    audit={'status':'VERIFIED_TRAINING_AND_EXTRACTION','source_archive':p.name,'archive_sha256':sha(p.read_bytes()),'adapter_sha256':adapter_sha,'training_steps':report['training_steps'],'frozen_commit':freeze['commit'],'frozen_files_verified':len(freeze['files_sha256']),'corpus_sha256':report['data_hash'],'same_corpus_as_blocked_attempt':True,'trace_recomputation':'ALL 100 cases x both conditions; all 180 turns per condition','adapter_tensor_count':len(entries),'finite_adapter_parameters':count,'nonzero_lora_b_matrices':nonzero_b,'training_log_entries':len(logs),'all_logged_gradients_finite':True,'runtime_probe':runtime,'corpus':report['corpus'],'training_config':cfg,'train_metrics':report['train_metrics'],'validation_metrics':report['validation_metrics'],'peak_allocated_gib':report['peak_allocated_gib'],'training_wall_seconds':report['seconds'],'extraction_seconds':report['extraction_seconds'],'extraction_comparison':summary,'notes':['Only aggregate results; no original raw training samples, model outputs or reviewer identities included.','Extractor comparison is not complete gateway evaluation. No further tuning on frozen test labels.']}
    if args.output:
        args.output.write_text(json.dumps(audit,ensure_ascii=False,indent=2)+'\n')
